import hashlib
import json
import os
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from sequence.sequence_baseline.config import CFG as SEQ_CFG
from structure.structure_only.data import read_sequence_dataframe


AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "MSE": "M",
}


def _safe_key(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:20]


def _sequence_hash(sequence: str) -> str:
    return hashlib.sha1(sequence.encode("utf-8")).hexdigest()


def read_site_samples(
    pos_csv: str,
    neg_csv: str,
    seq_col: str = "Fragment",
    id_col: str = "ID",
    site_col: str = "Site",
    chain_col: str = "Chain",
) -> pd.DataFrame:
    df = read_sequence_dataframe(pos_csv, neg_csv, seq_col, id_col, site_col, chain_col)
    return df.rename(columns={"sequence": "fragment"})


def _get_pdb_path(pdb_dir: str, protein_id: str) -> Optional[str]:
    candidates = [
        os.path.join(pdb_dir, f"{protein_id}.pdb"),
        os.path.join(pdb_dir, f"{protein_id}.PDB"),
        os.path.join(pdb_dir, f"{protein_id.split('-')[0]}.pdb"),
        os.path.join(pdb_dir, f"{protein_id.split('-')[0]}.PDB"),
    ]
    return next((path for path in candidates if os.path.isfile(path)), None)


def _extract_chain_from_pdb(
    parser: PDBParser,
    pdb_path: str,
    requested_chain: Optional[str],
) -> Tuple[str, np.ndarray, str]:
    structure = parser.get_structure(os.path.basename(pdb_path), pdb_path)
    model = next(structure.get_models())
    chains = list(model.get_chains())
    if not chains:
        raise ValueError("PDB contains no chains")

    requested = None if requested_chain is None else str(requested_chain).strip()
    selected = next((chain for chain in chains if str(chain.id).strip() == requested), None)
    if selected is None:
        if len(chains) != 1:
            available = [str(chain.id).strip() for chain in chains]
            raise ValueError(f"chain {requested!r} not found; available={available}")
        selected = chains[0]

    letters: List[str] = []
    residue_numbers: List[int] = []
    for residue in selected.get_residues():
        if not is_aa(residue, standard=False):
            continue
        if "CA" not in residue:
            continue
        residue_numbers.append(int(residue.id[1]))
        letters.append(AA3_TO_1.get(str(residue.resname).upper(), "X"))
    if not letters:
        raise ValueError("selected chain contains no amino-acid residues with CA atoms")
    return "".join(letters), np.asarray(residue_numbers, dtype=np.int64), str(selected.id).strip()


def prepare_full_sequence_samples(df: pd.DataFrame, pdb_dir: str) -> Tuple[pd.DataFrame, dict]:
    parser = PDBParser(QUIET=True)
    chain_records: Dict[str, Tuple[str, np.ndarray, str, str]] = {}
    failures = []
    rows = []
    fragment_compared = 0
    fragment_matches = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Map full sequences"):
        protein_id = str(row["protein_id"])
        requested_chain = row.get("chain_norm")
        requested_chain = None if pd.isna(requested_chain) else str(requested_chain)
        cache_key = f"{protein_id}|{requested_chain or ''}"
        try:
            if cache_key not in chain_records:
                pdb_path = _get_pdb_path(pdb_dir, protein_id)
                if pdb_path is None:
                    raise FileNotFoundError(f"PDB not found for {protein_id}")
                sequence, residue_numbers, actual_chain = _extract_chain_from_pdb(
                    parser, pdb_path, requested_chain
                )
                sequence_key = f"{protein_id}|{actual_chain}"
                chain_records[cache_key] = (sequence, residue_numbers, actual_chain, sequence_key)

            sequence, residue_numbers, actual_chain, sequence_key = chain_records[cache_key]
            site = int(float(row["site_norm"]))
            positions = np.where(residue_numbers == site)[0]
            if positions.size == 0:
                raise ValueError(f"site {site} is absent from chain {actual_chain}")
            target_index = int(positions[0])

            fragment = str(row.get("fragment", ""))
            if fragment:
                start = target_index - len(fragment) // 2
                for offset, residue in enumerate(fragment.upper()):
                    sequence_index = start + offset
                    if residue == "X" or sequence_index < 0 or sequence_index >= len(sequence):
                        continue
                    fragment_compared += 1
                    fragment_matches += int(residue == sequence[sequence_index])

            item = row.to_dict()
            item.update(
                {
                    "full_sequence": sequence,
                    "full_sequence_length": int(len(sequence)),
                    "target_index": target_index,
                    "actual_chain": actual_chain,
                    "sequence_key": sequence_key,
                }
            )
            rows.append(item)
        except Exception as exc:
            failures.append(
                {
                    "protein_id": protein_id,
                    "chain": requested_chain,
                    "site": str(row.get("site_norm")),
                    "error": str(exc),
                }
            )

    if failures:
        raise RuntimeError(
            f"Failed to map {len(failures)}/{len(df)} samples to full PDB-chain sequences. "
            f"Examples: {failures[:5]}"
        )

    samples = pd.DataFrame(rows).reset_index(drop=True)
    lengths = samples["full_sequence_length"].to_numpy(dtype=np.int64)
    report = {
        "num_samples": int(len(samples)),
        "num_unique_protein_chains": int(samples["sequence_key"].nunique()),
        "sequence_length": {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
            "median": float(np.median(lengths)),
            "p95": float(np.percentile(lengths, 95)),
        },
        "fragment_alignment": {
            "positions_compared": int(fragment_compared),
            "positions_matched": int(fragment_matches),
            "identity": float(fragment_matches / fragment_compared) if fragment_compared else None,
        },
        "failed_samples": 0,
    }
    return samples, report


def _autocast(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=device.type, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def _chunk_starts(length: int, chunk_size: int, overlap: int) -> List[int]:
    if length <= chunk_size:
        return [0]
    stride = chunk_size - overlap
    starts = list(range(0, max(length - chunk_size + 1, 1), stride))
    final_start = length - chunk_size
    if not starts or starts[-1] != final_start:
        starts.append(final_start)
    return starts


def ensure_full_esm_cache(
    samples: pd.DataFrame,
    cache_dir: str,
    model_name: str,
    device: torch.device,
    chunk_size: int = 1022,
    chunk_overlap: int = 128,
    use_amp: bool = True,
    refresh: bool = False,
) -> Tuple[dict, int, str]:
    if chunk_size < 31:
        raise ValueError("chunk_size must be at least 31")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= overlap < chunk_size")

    feature_dir = os.path.join(cache_dir, "full_sequence_esm2")
    os.makedirs(feature_dir, exist_ok=True)
    unique = samples.drop_duplicates("sequence_key")[["sequence_key", "full_sequence"]]
    entries = {}
    pending = []
    for row in unique.itertuples(index=False):
        sequence_hash = _sequence_hash(row.full_sequence)
        signature = f"{model_name}|{chunk_size}|{chunk_overlap}|{row.sequence_key}|{sequence_hash}"
        filename = f"{_safe_key(signature)}.npy"
        path = os.path.join(feature_dir, filename)
        entries[row.sequence_key] = {
            "file": filename,
            "length": int(len(row.full_sequence)),
            "sequence_hash": sequence_hash,
        }
        if refresh or not os.path.isfile(path):
            pending.append((row.sequence_key, row.full_sequence, path))

    hidden_dim = None
    if pending:
        print(f"[INFO] Extracting full-sequence ESM2 for {len(pending)} protein chains.")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(device)
        model.eval()
        amp_enabled = bool(use_amp and device.type == "cuda")
        for sequence_key, sequence, path in tqdm(pending, desc="Full-protein ESM2"):
            sums = None
            counts = np.zeros((len(sequence), 1), dtype=np.float32)
            for start in _chunk_starts(len(sequence), chunk_size, chunk_overlap):
                chunk = sequence[start:start + chunk_size]
                encoded = tokenizer(
                    chunk,
                    add_special_tokens=True,
                    padding=False,
                    truncation=False,
                    return_tensors="pt",
                )
                encoded = {key: value.to(device) for key, value in encoded.items()}
                with torch.inference_mode(), _autocast(device, amp_enabled):
                    output = model(**encoded).last_hidden_state[0, 1:len(chunk) + 1]
                chunk_features = output.float().cpu().numpy()
                if sums is None:
                    hidden_dim = int(chunk_features.shape[1])
                    sums = np.zeros((len(sequence), hidden_dim), dtype=np.float32)
                end = start + len(chunk)
                sums[start:end] += chunk_features
                counts[start:end] += 1.0
            if sums is None or bool((counts == 0).any()):
                raise RuntimeError(f"Incomplete ESM2 coverage for {sequence_key}")
            features = sums / counts
            np.save(path, features.astype(np.float16), allow_pickle=False)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    first_entry = next(iter(entries.values()))
    first_features = np.load(os.path.join(feature_dir, first_entry["file"]), mmap_mode="r")
    hidden_dim = int(first_features.shape[1])
    manifest = {
        "esm_model": model_name,
        "chunk_size": int(chunk_size),
        "chunk_overlap": int(chunk_overlap),
        "feature_dtype": "float16",
        "hidden_dim": hidden_dim,
        "num_unique_protein_chains": int(len(entries)),
        "num_sequences_exceeding_chunk": int(sum(item["length"] > chunk_size for item in entries.values())),
        "entries": entries,
    }
    manifest_path = os.path.join(feature_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    return manifest, hidden_dim, manifest_path

