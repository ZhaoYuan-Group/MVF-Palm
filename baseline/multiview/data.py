import os
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from sequence.sequence_baseline.data import extract_esm2_features, load_esm2_model
from sequence.sequence_baseline.main import build_esm_cache_path
from structure.structure_only.data import (
    ProteinGraphBuilder,
    align_samples_with_graphs,
    collect_graphs,
    read_sequence_dataframe,
    summarize_graph_collection,
    to_structure_only_graph,
)
from structure.structure_only.main import build_graph_cache_path, load_graph_cache

from .config import CFG


class MultiViewDataset(Dataset):
    def __init__(self, seq_features: np.ndarray, graphs: List[Data], labels: np.ndarray, augment_seq: bool = False):
        self.seq_features = seq_features.astype(np.float32)
        self.graphs = graphs
        self.labels = labels.astype(np.float32)
        self.augment_seq = augment_seq

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        seq_x = self.seq_features[idx].copy()
        if self.augment_seq:
            from sequence.sequence_baseline.config import CFG as SEQ_CFG

            length, dim = seq_x.shape
            pad_mask = np.all(np.isclose(seq_x, 0.0), axis=1)
            if SEQ_CFG.gauss_std > 0:
                noise = np.random.normal(0, SEQ_CFG.gauss_std, size=seq_x.shape).astype(np.float32)
                noise[pad_mask] = 0.0
                seq_x = seq_x + noise
            if 0.0 < SEQ_CFG.drop_prob < 1.0:
                keep_mask = np.random.rand(length) >= SEQ_CFG.drop_prob
                keep_mask = np.logical_or(keep_mask, pad_mask)
                seq_x = seq_x * keep_mask[:, None].astype(np.float32)
            if SEQ_CFG.max_crop_frac > 0:
                max_crop = max(1, int(length * SEQ_CFG.max_crop_frac))
                crop = np.random.randint(-max_crop, max_crop + 1)
                if crop > 0:
                    seq_x = np.vstack([seq_x[crop:], np.zeros((crop, dim), dtype=np.float32)])
                elif crop < 0:
                    crop = -crop
                    seq_x = np.vstack([np.zeros((crop, dim), dtype=np.float32), seq_x[:-crop]])
            seq_x = np.nan_to_num(seq_x * (1.0 + np.random.uniform(-0.03, 0.03)), nan=0.0, posinf=0.0, neginf=0.0)

        return (
            torch.tensor(seq_x, dtype=torch.float32),
            self.graphs[idx],
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


def collate_multiview(batch):
    seq_x, graphs, labels = zip(*batch)
    return torch.stack(seq_x, dim=0), Batch.from_data_list(list(graphs)), torch.stack(labels, dim=0)


def subset_graphs(graphs: List[Data], indices: np.ndarray) -> List[Data]:
    return [graphs[int(idx)] for idx in indices]


def load_or_build_graphs(args, cache_dir: str):
    graph_cache_path = build_graph_cache_path(cache_dir, args.pos_graph_dir, args.neg_graph_dir, args.pdb_dir, args.dssp_dir)
    use_graph_cache = os.path.exists(graph_cache_path) and not args.refresh_graph_cache and not args.refresh_cache
    if use_graph_cache:
        print(f"[INFO] Loading cached graphs from {graph_cache_path}")
        return load_graph_cache(graph_cache_path), graph_cache_path

    graph_builder = ProteinGraphBuilder(args.pdb_dir, dist_threshold=args.graph_dist_threshold, dssp_dir=args.dssp_dir)
    graphs_by_exact = collect_graphs(graph_builder, args.pos_graph_dir, args.neg_graph_dir)
    torch.save(graphs_by_exact, graph_cache_path)
    print(f"[INFO] Saved graph cache to {graph_cache_path}")
    return graphs_by_exact, graph_cache_path


def load_or_extract_sequence_features(args, aligned_df, cache_dir: str):
    esm_cache_path = build_esm_cache_path(cache_dir, aligned_df, args.pos_csv, args.neg_csv)
    use_esm_cache = os.path.exists(esm_cache_path) and not args.refresh_esm_cache and not args.refresh_cache
    if use_esm_cache:
        print(f"[INFO] Loading cached ESM2 features from {esm_cache_path}")
        return np.load(esm_cache_path)["features"].astype("float32"), esm_cache_path

    tokenizer, esm_model = load_esm2_model(args.esm_model, CFG.device)
    seq_features = extract_esm2_features(
        aligned_df["sequence"].tolist(),
        tokenizer=tokenizer,
        model=esm_model,
        max_len=args.max_len,
        batch_size=args.esm_batch_size,
        device=CFG.device,
    )
    np.savez_compressed(esm_cache_path, features=seq_features)
    print(f"[INFO] Saved ESM2 cache to {esm_cache_path}")
    return seq_features, esm_cache_path


def build_aligned_multiview_data(args, cache_dir: str):
    df = read_sequence_dataframe(args.pos_csv, args.neg_csv, args.seq_col, args.id_col, args.site_col, args.chain_col)
    print(f"[INFO] Loaded {len(df)} labeled sequence samples.")

    graphs_by_exact, graph_cache_path = load_or_build_graphs(args, cache_dir)
    graph_report = None
    if not args.skip_data_scan:
        graph_report = summarize_graph_collection(graphs_by_exact)

    aligned_df = align_samples_with_graphs(df, graphs_by_exact, strict=args.strict_align)
    seq_features, esm_cache_path = load_or_extract_sequence_features(args, aligned_df, cache_dir)
    labels = aligned_df["label"].astype("float32").values
    graphs = [to_structure_only_graph(graph, feature_mode=args.structure_feature_mode) for graph in aligned_df["graph"].tolist()]
    return aligned_df, seq_features, graphs, labels, graph_report, graph_cache_path, esm_cache_path

