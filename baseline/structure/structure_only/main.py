import argparse
import os
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler
from features.graph_normalization import normalize_fold_graphs

from .config import CFG
from .data import (
    GraphOnlyDataset,
    ProteinGraphBuilder,
    align_samples_with_graphs,
    collect_graphs,
    read_sequence_dataframe,
    summarize_graph_collection,
    to_structure_only_graph,
)
from .model import FocalLoss, StructureOnlyPredictor
from .train import create_loader, evaluate_model, split_indices, subset_graphs, train_model
from .utils import collect_dir_fingerprints, file_fingerprint, plot_roc_curve, save_metrics, set_seed, stable_hash


def str2bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def build_graph_cache_path(cache_dir: str, pos_graph_dir: str, neg_graph_dir: str, pdb_dir: str, dssp_dir: str) -> str:
    signature = {
        "graph_cache_version": CFG.graph_cache_version,
        "graph_feature_set": "code_structure_features",
        "graph_dist_threshold": CFG.graph_dist_threshold,
        "min_sample_plddt": CFG.min_sample_plddt,
        "normalize_graph_node_features": CFG.normalize_graph_node_features,
        "edge_seq_dist_log1p": CFG.edge_seq_dist_log1p,
        "use_dssp_features": CFG.use_dssp_features,
        "use_target_anchor_features": CFG.use_target_anchor_features,
        "pos_graph_files": collect_dir_fingerprints(pos_graph_dir, ".csv"),
        "neg_graph_files": collect_dir_fingerprints(neg_graph_dir, ".csv"),
        "pdb_files": collect_dir_fingerprints(pdb_dir, ".pdb") + collect_dir_fingerprints(pdb_dir, ".PDB"),
        "dssp_files": (
            collect_dir_fingerprints(dssp_dir, ".dssp")
            + collect_dir_fingerprints(dssp_dir, ".mkdssp")
            + collect_dir_fingerprints(dssp_dir, ".txt")
            + collect_dir_fingerprints(dssp_dir, ".tsv")
            + collect_dir_fingerprints(dssp_dir, ".csv")
        ),
    }
    return os.path.join(cache_dir, f"structure_graphs_{stable_hash(signature)}.pt")


def load_graph_cache(graph_cache_path: str):
    try:
        return torch.load(graph_cache_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(graph_cache_path, map_location="cpu")


def load_or_build_graphs(args, cache_dir: str):
    graph_cache_path = build_graph_cache_path(cache_dir, args.pos_graph_dir, args.neg_graph_dir, args.pdb_dir, args.dssp_dir)
    use_graph_cache = os.path.exists(graph_cache_path) and not args.refresh_graph_cache and not args.refresh_cache
    if use_graph_cache:
        print(f"[INFO] Loading cached graphs from {graph_cache_path}")
        return load_graph_cache(graph_cache_path), graph_cache_path

    if os.path.exists(graph_cache_path):
        print(f"[INFO] Refreshing graph cache at {graph_cache_path}")
    graph_builder = ProteinGraphBuilder(args.pdb_dir, dist_threshold=CFG.graph_dist_threshold, dssp_dir=args.dssp_dir)
    graphs_by_exact = collect_graphs(graph_builder, args.pos_graph_dir, args.neg_graph_dir)
    torch.save(graphs_by_exact, graph_cache_path)
    print(f"[INFO] Saved graph cache to {graph_cache_path}")
    return graphs_by_exact, graph_cache_path


def _graph_report_stats(graph_report: dict):
    edge_stats = graph_report.get("edge_count_stats_undirected", graph_report.get("edge_count_stats", {}))
    density_stats = graph_report.get("density_stats_undirected", {})
    return edge_stats, density_stats


def summarize_cv_metrics(fold_results: list, split_name: str) -> dict:
    metric_names = ("auc", "acc", "f1", "precision", "recall", "specificity", "mcc", "loss")
    summary = {}
    for name in metric_names:
        values = np.asarray([fold[split_name][name] for fold in fold_results], dtype=float)
        summary[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    return summary


def run_experiment(args, metrics_dir: str, model_dir: str, cache_dir: str, threshold_tag: str) -> dict:
    seq_df = read_sequence_dataframe(args.pos_csv, args.neg_csv, args.seq_col, args.id_col, args.site_col, args.chain_col)
    print(f"[INFO] Loaded {len(seq_df)} labeled samples for threshold={threshold_tag}.")

    graphs_by_exact, graph_cache_path = load_or_build_graphs(args, cache_dir)
    graph_report = None
    if not args.skip_data_scan:
        graph_report = summarize_graph_collection(graphs_by_exact)
        graph_report_path = os.path.join(metrics_dir, f"structure_only_graph_report_{threshold_tag}.json")
        save_metrics(graph_report, graph_report_path)
        edge_stats, density_stats = _graph_report_stats(graph_report)
        print(
            "[INFO] Graph scan | "
            f"threshold={threshold_tag} | "
            f"graphs={graph_report['num_graphs']} | "
            f"nodes(mean)={graph_report['node_count_stats'].get('mean', 0):.2f} | "
            f"edges_undir(mean)={edge_stats.get('mean', 0):.2f} | "
            f"density_undir(mean)={density_stats.get('mean', 0):.4f} | "
            f"anomalies={graph_report['anomaly_count']}"
        )

    aligned_df = align_samples_with_graphs(seq_df, graphs_by_exact, strict=args.strict_align)
    labels = aligned_df["label"].astype("float32").values
    graphs = [to_structure_only_graph(graph, feature_mode=args.structure_feature_mode) for graph in aligned_df["graph"].tolist()]
    graphs_with_target = sum(
        int(hasattr(graph, "target_node_mask") and bool(graph.target_node_mask.any()))
        for graph in graphs
    )
    target_pooling_summary = {
        "graphs_with_target_node": int(graphs_with_target),
        "graphs_using_mean_fallback": int(len(graphs) - graphs_with_target),
        "target_node_coverage": float(graphs_with_target / len(graphs)) if graphs else 0.0,
    }
    if CFG.pooling_type == "target":
        print(
            "[INFO] Target pooling coverage | "
            f"target={graphs_with_target}/{len(graphs)} | "
            f"mean_fallback={len(graphs) - graphs_with_target}"
        )

    graph_node_dim = int(graphs[0].x.shape[1])
    edge_dim = int(graphs[0].edge_attr.shape[1]) if graphs[0].edge_attr.dim() == 2 else 1
    fold_results = []
    model_paths = []
    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(split_indices(labels), start=1):
        set_seed(CFG.seed + fold_idx - 1)
        print(f"[INFO] Starting structure-only 5-fold CV: fold {fold_idx}/5")
        train_labels = labels[train_idx]
        n_pos = int((train_labels == 1).sum())
        n_neg = len(train_labels) - n_pos
        sampler = None
        if n_pos > 0 and n_neg > 0:
            weights = [(n_neg / n_pos) if labels[idx] == 1 else 1.0 for idx in train_idx]
            sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), len(weights), replacement=True)

        fold_graphs, normalization = normalize_fold_graphs(
            graphs, train_idx,
            enabled=CFG.normalize_graph_node_features and args.structure_feature_mode != "topology",
        )
        train_ds = GraphOnlyDataset(subset_graphs(fold_graphs, train_idx), labels[train_idx])
        train_eval_ds = GraphOnlyDataset(subset_graphs(fold_graphs, train_idx), labels[train_idx])
        val_ds = GraphOnlyDataset(subset_graphs(fold_graphs, val_idx), labels[val_idx])
        test_ds = GraphOnlyDataset(subset_graphs(fold_graphs, test_idx), labels[test_idx])

        train_loader = create_loader(train_ds, batch_size=CFG.batch_size, shuffle=(sampler is None), sampler=sampler)
        train_eval_loader = create_loader(train_eval_ds, batch_size=CFG.batch_size)
        val_loader = create_loader(val_ds, batch_size=CFG.batch_size)
        test_loader = create_loader(test_ds, batch_size=CFG.batch_size)

        model = StructureOnlyPredictor(graph_node_input_dim=graph_node_dim, edge_dim=edge_dim).to(CFG.device)
        if CFG.use_focal:
            criterion = FocalLoss(alpha=CFG.focal_alpha, gamma=CFG.focal_gamma)
        elif CFG.use_class_weight and n_pos > 0 and n_neg > 0:
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=CFG.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()

        save_path = os.path.join(
            model_dir,
            f"best_structure_only_{args.structure_feature_mode}_pool_{CFG.pooling_type}_{threshold_tag}_fold_{fold_idx}.pth",
        )
        save_metrics(normalization, save_path + ".normalization.json")
        history, val_metrics, test_metrics = train_model(model, train_loader, val_loader, test_loader, criterion, save_path)
        threshold = test_metrics["optimal_threshold_from_val"]
        train_metrics = evaluate_model(model, train_eval_loader, criterion=criterion, device=CFG.device, threshold=threshold)
        fold_results.append(
            {
                "fold": fold_idx,
                "history": history,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "train_samples": int(len(train_ds)),
                "val_samples": int(len(val_ds)),
                "test_samples": int(len(test_ds)),
                "model_path": save_path,
                "graph_normalization": normalization,
            }
        )
        model_paths.append(save_path)
        print(f"[INFO] Fold {fold_idx}/5 | Validation AUC: {val_metrics['auc']:.4f} | Test AUC: {test_metrics['auc']:.4f}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cv_summary = {
        "validation": summarize_cv_metrics(fold_results, "val_metrics"),
        "test": summarize_cv_metrics(fold_results, "test_metrics"),
    }
    oof_y_true = np.concatenate([fold["test_metrics"]["y_true"] for fold in fold_results])
    oof_y_prob = np.concatenate([fold["test_metrics"]["y_prob"] for fold in fold_results])
    metrics_path = os.path.join(metrics_dir, f"structure_only_5fold_metrics_{args.structure_feature_mode}_pool_{CFG.pooling_type}_{threshold_tag}.json")
    figures_dir = os.path.join(os.path.dirname(metrics_dir), "figures")
    roc_curve_path = os.path.join(figures_dir, f"structure_only_5fold_oof_roc_{args.structure_feature_mode}_pool_{CFG.pooling_type}_{threshold_tag}.png")
    roc_curve_saved = plot_roc_curve(
        oof_y_true,
        oof_y_prob,
        roc_curve_path,
        title="Structure-only 5-Fold Out-of-Fold ROC Curve",
    )

    payload = {
        "cross_validation": {"n_splits": 5, "stratified": True, "shuffle": True, "seed": CFG.seed},
        "folds": fold_results,
        "cv_summary": cv_summary,
        "oof_predictions": {"y_true": oof_y_true, "y_prob": oof_y_prob},
        "num_samples": int(len(aligned_df)),
        "structure_feature_mode": args.structure_feature_mode,
        "graph_encoder_type": CFG.graph_encoder_type,
        "pooling_type": CFG.pooling_type,
        "graph_dist_threshold": CFG.graph_dist_threshold,
        "min_sample_plddt": CFG.min_sample_plddt,
        "dssp_dir": args.dssp_dir,
        "use_dssp_features": CFG.use_dssp_features,
        "use_target_anchor_features": CFG.use_target_anchor_features,
        "target_pooling_summary": target_pooling_summary,
        "graph_node_dim": graph_node_dim,
        "edge_dim": edge_dim,
        "model": "structure_only_gnn",
        "model_paths": model_paths,
        "graph_cache_path": graph_cache_path,
        "oof_roc_curve_path": roc_curve_path if roc_curve_saved else None,
    }
    if graph_report is not None:
        edge_stats, density_stats = _graph_report_stats(graph_report)
        payload["graph_report_summary"] = {
            "num_graphs": graph_report["num_graphs"],
            "anomaly_count": graph_report["anomaly_count"],
            "edge_count_stats_undirected": edge_stats,
            "density_stats_undirected": density_stats,
        }
    save_metrics(payload, metrics_path)

    val_auc = cv_summary["validation"]["auc"]
    test_auc = cv_summary["test"]["auc"]
    print("[INFO] Structure-only baseline 5-fold cross-validation completed.")
    print(f"[INFO] Validation AUC: {val_auc['mean']:.4f} +/- {val_auc['std']:.4f} | Test AUC: {test_auc['mean']:.4f} +/- {test_auc['std']:.4f}")
    print(f"[INFO] Models saved to: {model_dir}")
    if roc_curve_saved:
        print(f"[INFO] Out-of-fold ROC curve saved to: {roc_curve_path}")
    print(f"[INFO] Metrics saved to: {metrics_path}")
    return {
        "threshold_tag": threshold_tag,
        "graph_dist_threshold": CFG.graph_dist_threshold,
        "val_auc": val_auc["mean"],
        "test_auc": test_auc["mean"],
        "model_paths": model_paths,
        "metrics_path": metrics_path,
        "oof_roc_curve_path": roc_curve_path if roc_curve_saved else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Structure-only baseline: code-style structure graph features -> GNN")
    parser.add_argument("--pos_csv", type=str, required=True)
    parser.add_argument("--neg_csv", type=str, required=True)
    parser.add_argument("--pos_graph_dir", type=str, default="../gnn_feature/pos-results/hbond_data")
    parser.add_argument("--neg_graph_dir", type=str, default="../gnn_feature/neg-results/hbond_data")
    parser.add_argument("--pdb_dir", type=str, default="../pdbs")
    parser.add_argument("--dssp_dir", type=str, default="../dssp")
    parser.add_argument("--seq_col", type=str, default="Fragment")
    parser.add_argument("--id_col", type=str, default="ID")
    parser.add_argument("--site_col", type=str, default="Site")
    parser.add_argument("--chain_col", type=str, default="Chain")
    parser.add_argument("--save_dir", type=str, default="./structure_only_results")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--strict_align", action="store_true")
    parser.add_argument("--skip_data_scan", action="store_true")
    parser.add_argument("--batch_size", type=int, default=CFG.batch_size)
    parser.add_argument("--epochs", type=int, default=CFG.epochs)
    parser.add_argument("--num_workers", type=int, default=CFG.num_workers)
    parser.add_argument("--lr", type=float, default=CFG.lr)
    parser.add_argument("--weight_decay", type=float, default=CFG.weight_decay)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--refresh_cache", action="store_true")
    parser.add_argument("--refresh_graph_cache", action="store_true")
    parser.add_argument("--graph_dist_threshold", type=float, default=CFG.graph_dist_threshold)
    parser.add_argument("--graph_encoder_type", type=str, default=CFG.graph_encoder_type, choices=["gine", "graphsage"])
    parser.add_argument(
        "--pooling_type",
        type=str,
        default=CFG.pooling_type,
        choices=["mean", "mean_max", "attention", "target"],
    )
    parser.add_argument("--min_sample_plddt", type=float, default=CFG.min_sample_plddt)
    parser.add_argument("--min_protein_plddt", type=float, default=None)
    parser.add_argument("--use_dssp_features", type=str2bool, default=CFG.use_dssp_features)
    parser.add_argument("--use_target_anchor_features", type=str2bool, default=CFG.use_target_anchor_features)
    parser.add_argument("--structure_feature_mode", type=str, default="structure", choices=["structure", "existing_graph", "topology"])
    parser.add_argument("--scan_graph_thresholds", type=str, default=None)
    parser.add_argument("--use_focal", type=str2bool, default=CFG.use_focal)
    args = parser.parse_args()

    CFG.batch_size = args.batch_size
    CFG.epochs = args.epochs
    CFG.num_workers = args.num_workers
    CFG.lr = args.lr
    CFG.weight_decay = args.weight_decay
    CFG.graph_dist_threshold = args.graph_dist_threshold
    CFG.graph_encoder_type = args.graph_encoder_type
    CFG.pooling_type = args.pooling_type
    CFG.min_sample_plddt = args.min_sample_plddt if args.min_protein_plddt is None else args.min_protein_plddt
    CFG.use_dssp_features = args.use_dssp_features
    CFG.use_target_anchor_features = args.use_target_anchor_features
    CFG.use_focal = args.use_focal
    if args.use_amp and args.no_amp:
        raise ValueError("Choose only one of --use_amp or --no_amp.")
    if args.use_amp:
        CFG.use_amp = True
    elif args.no_amp:
        CFG.use_amp = False

    set_seed(CFG.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    metrics_dir = os.path.join(args.save_dir, "metrics")
    model_dir = os.path.join(args.save_dir, "models")
    cache_dir = args.cache_dir or os.path.join(args.save_dir, "cache")
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    original_cfg = deepcopy(CFG)
    thresholds = [CFG.graph_dist_threshold]
    if args.scan_graph_thresholds:
        thresholds = [float(item.strip()) for item in args.scan_graph_thresholds.split(",") if item.strip()]
        if not thresholds:
            raise ValueError("--scan_graph_thresholds was provided but no valid thresholds were parsed.")

    scan_results = []
    for threshold in thresholds:
        CFG.graph_dist_threshold = float(threshold)
        threshold_tag = f"thr_{str(threshold).replace('.', 'p')}"
        print(
            "[INFO] Running structure-only baseline | "
            f"feature_mode={args.structure_feature_mode} | "
            f"graph_encoder={CFG.graph_encoder_type} | "
            f"graph_dist_threshold={CFG.graph_dist_threshold}"
        )
        scan_results.append(run_experiment(args, metrics_dir, model_dir, cache_dir, threshold_tag))

    if len(scan_results) > 1:
        summary_path = os.path.join(metrics_dir, f"structure_only_threshold_scan_{args.structure_feature_mode}.json")
        save_metrics({"scan_results": scan_results}, summary_path)
        best_result = max(scan_results, key=lambda item: item["val_auc"])
        print(f"[INFO] Threshold scan summary saved to: {summary_path}")
        print(
            "[INFO] Best threshold by validation AUC | "
            f"threshold={best_result['graph_dist_threshold']:.2f} | "
            f"val_auc={best_result['val_auc']:.4f} | "
            f"test_auc={best_result['test_auc']:.4f}"
        )

    CFG.graph_dist_threshold = original_cfg.graph_dist_threshold


if __name__ == "__main__":
    main()
