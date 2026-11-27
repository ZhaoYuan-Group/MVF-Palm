from contextlib import nullcontext
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .config import CFG


def _get_autocast(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=device.type, enabled=True)
    if device.type == "cuda" and hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "autocast"):
        return torch.cuda.amp.autocast(enabled=True)
    return nullcontext()


def normalize_site(site_value) -> str:
    try:
        return str(int(float(site_value)))
    except (TypeError, ValueError):
        return str(site_value).strip()


def normalize_chain(chain_value) -> Optional[str]:
    if chain_value is None:
        return None
    chain_str = str(chain_value).strip()
    if not chain_str or chain_str.lower() == "nan":
        return None
    return chain_str


def read_sequence_dataframe(pos_csv: str, neg_csv: str, seq_col: str, id_col: str, site_col: str, chain_col: str) -> pd.DataFrame:
    pos = pd.read_csv(pos_csv)
    neg = pd.read_csv(neg_csv)
    required_cols = {seq_col, id_col, site_col}
    for df_name, df in [("pos_csv", pos), ("neg_csv", neg)]:
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"{df_name} missing required columns: {missing}")

    pos = pos.copy()
    neg = neg.copy()
    pos["label"] = 1
    neg["label"] = 0
    df = pd.concat([pos, neg], ignore_index=True)
    df = df.dropna(subset=[seq_col, id_col, site_col]).reset_index(drop=True)
    df["protein_id"] = df[id_col].astype(str).str.strip()
    df["site_norm"] = df[site_col].map(normalize_site)
    df["chain_norm"] = df[chain_col].map(normalize_chain) if chain_col in df.columns else None
    df["sequence"] = df[seq_col].astype(str)
    return df


def load_esm2_model(model_name: str, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    return tokenizer, model


def pad_features(features: np.ndarray, max_len: int) -> np.ndarray:
    num_samples, seq_len, dim = features.shape
    if seq_len == max_len:
        return features
    out = np.zeros((num_samples, max_len, dim), dtype=features.dtype)
    copy_len = min(seq_len, max_len)
    out[:, :copy_len, :] = features[:, :copy_len, :]
    return out


def extract_esm2_features(sequences: List[str], tokenizer, model, max_len: int, batch_size: int, device: torch.device) -> np.ndarray:
    features = []
    amp_enabled = bool(CFG.use_amp and device.type == "cuda")
    for start in tqdm(range(0, len(sequences), batch_size), desc="Extract ESM2"):
        batch = sequences[start:start + batch_size]
        inputs = tokenizer(
            batch,
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=max_len + 2,
            return_tensors="pt",
        )
        inputs = {key: value.to(device, non_blocking=True) for key, value in inputs.items()}
        with torch.inference_mode():
            with _get_autocast(device, amp_enabled):
                outputs = model(**inputs)
                residue = outputs.last_hidden_state[:, 1:-1, :]
        features.append(residue.float().cpu().numpy())
    features_np = np.concatenate(features, axis=0)
    if features_np.shape[1] != max_len:
        features_np = pad_features(features_np, max_len=max_len)
    return np.nan_to_num(features_np, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class SequenceDataset(Dataset):
    def __init__(self, seq_features: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.seq_features = seq_features.astype(np.float32)
        self.labels = labels.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        seq_x = self.seq_features[idx].copy()
        if self.augment:
            length, dim = seq_x.shape
            pad_mask = np.all(np.isclose(seq_x, 0.0), axis=1)
            if CFG.gauss_std > 0:
                noise = np.random.normal(0, CFG.gauss_std, size=seq_x.shape).astype(np.float32)
                noise[pad_mask] = 0.0
                seq_x = seq_x + noise
            if 0.0 < CFG.drop_prob < 1.0:
                keep_mask = np.random.rand(length) >= CFG.drop_prob
                keep_mask = np.logical_or(keep_mask, pad_mask)
                seq_x = seq_x * keep_mask[:, None].astype(np.float32)
            if CFG.max_crop_frac > 0:
                max_crop = max(1, int(length * CFG.max_crop_frac))
                crop = np.random.randint(-max_crop, max_crop + 1)
                if crop > 0:
                    seq_x = np.vstack([seq_x[crop:], np.zeros((crop, dim), dtype=np.float32)])
                elif crop < 0:
                    crop = -crop
                    seq_x = np.vstack([np.zeros((crop, dim), dtype=np.float32), seq_x[:-crop]])
            scale = 1.0 + np.random.uniform(-0.03, 0.03)
            seq_x = np.nan_to_num(seq_x * scale, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.tensor(seq_x, dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.float32)
