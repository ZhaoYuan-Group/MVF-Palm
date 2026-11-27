import argparse
import os

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler
from features.graph_normalization import normalize_fold_graphs

from sequence.sequence_baseline.config import CFG as SEQ_CFG
from sequence.sequence_baseline.utils import plot_roc_curve, save_metrics, set_seed
from structure.structure_only.config import CFG as STRUCT_CFG
from structure.structure_only.model import load_structure_encoder_state

from .config import CFG
from .data import MultiViewDataset, build_aligned_multiview_data, subset_graphs
from .model import SequenceStructureMultiViewPredictor, build_criterion
from .train import create_loader, evaluate_model, split_indices, train_model


def str2bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def summarize_cv_metrics(fold_results: list, split_name: str) -> dict:
    metric_names = ("auc", "acc", "f1", "precision", "recall", "specificity", "mcc", "loss")
    summary = {}
    for name in metric_names:
        values = np.asarray([fold[split_name][name] for fold in fold_results], dtype=float)
        summary[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    return summary


def load_checkpoint(path: str) -> dict:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if isinstance(state, dict):
        for wrapper_key in ("model_state", "state_dict"):
            if wrapper_key in state and isinstance(state[wrapper_key], dict):
                state = state[wrapper_key]
                break
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint does not contain a state dict: {path}")
    return state


def load_pretrained_encoders(model, sequence_checkpoint: str, structure_checkpoint: str) -> None:
    if not os.path.isfile(sequence_checkpoint):
        raise FileNotFoundError(f"Sequence checkpoint not found: {sequence_checkpoint}")
    if not os.path.isfile(structure_checkpoint):
        raise FileNotFoundError(f"Structure checkpoint not found: {structure_checkpoint}")

    sequence_state = load_checkpoint(sequence_checkpoint)
    sequence_encoder_state = {
        key: value for key, value in sequence_state.items()
        if not key.startswith("classifier.")
    }
    model.sequence_encoder.load_state_dict(sequence_encoder_state, strict=True)

    structure_state = load_checkpoint(structure_checkpoint)
    prefix = "graph_encoder."
    structure_encoder_state = {
        key[len(prefix):]: value for key, value in structure_state.items()
        if key.startswith(prefix)
    }
    if not structure_encoder_state:
        raise ValueError(f"No graph_encoder parameters found in: {structure_checkpoint}")
    load_structure_encoder_state(
        model.structure_encoder,
        structure_encoder_state,
        structure_checkpoint,
    )

    print(f"[INFO] Loaded sequence encoder from: {sequence_checkpoint}")
    print(f"[INFO] Loaded structure encoder from: {structure_checkpoint}")


def apply_args_to_cfg(args):
    CFG.batch_size = args.batch_size
    CFG.epochs = args.epochs
    CFG.patience = args.patience
    CFG.num_workers = args.num_workers
    CFG.seq_lr = args.seq_lr
    CFG.struct_lr = args.struct_lr
    CFG.fusion_lr = args.fusion_lr
    CFG.weight_decay = args.weight_decay
    CFG.fusion_mode = args.fusion_mode
    CFG.residual_gate_init_bias = args.residual_gate_init_bias
    CFG.adaptive_gamma = args.adaptive_gamma
    CFG.auxiliary_loss_weight = args.auxiliary_loss_weight
    CFG.consistency_loss_weight = args.consistency_loss_weight
    CFG.loss_type = args.loss_type
    CFG.sampler_type = args.sampler_type
    CFG.use_focal = args.loss_type == "focal"
    CFG.use_class_weight = args.use_class_weight

    SEQ_CFG.max_len = args.max_len
    SEQ_CFG.esm_model = args.esm_model
    SEQ_CFG.esm_batch_size = args.esm_batch_size
    SEQ_CFG.batch_size = args.batch_size
    SEQ_CFG.num_workers = args.num_workers
    SEQ_CFG.use_focal = CFG.use_focal
    SEQ_CFG.use_amp = CFG.use_amp

    STRUCT_CFG.batch_size = args.batch_size
    STRUCT_CFG.num_workers = args.num_workers
    STRUCT_CFG.graph_dist_threshold = args.graph_dist_threshold
    STRUCT_CFG.graph_encoder_type = args.graph_encoder_type
    STRUCT_CFG.pooling_type = args.pooling_type
    STRUCT_CFG.min_sample_plddt = args.min_sample_plddt if args.min_protein_plddt is None else args.min_protein_plddt
    STRUCT_CFG.use_dssp_features = args.use_dssp_features
    STRUCT_CFG.use_target_anchor_features = args.use_target_anchor_features
    STRUCT_CFG.use_focal = CFG.use_focal
    STRUCT_CFG.use_amp = CFG.use_amp

    if args.use_amp and args.no_amp:
        raise ValueError("Choose only one of --use_amp or --no_amp.")
    if args.use_amp:
        CFG.use_amp = True
        SEQ_CFG.use_amp = True
        STRUCT_CFG.use_amp = True
    elif args.no_amp:
        CFG.use_amp = False
        SEQ_CFG.use_amp = False
        STRUCT_CFG.use_amp = False


def run_experiment(args, metrics_dir: str, model_dir: str, cache_dir: str) -> dict:
    aligned_df, seq_features, graphs, labels, graph_report, graph_cache_path, esm_cache_path = build_aligned_multiview_data(args, cache_dir)
    graph_node_dim = int(graphs[0].x.shape[1])
    edge_dim = int(graphs[0].edge_attr.shape[1]) if graphs[0].edge_attr.dim() == 2 else 1
    graphs_with_target = sum(
        int(hasattr(graph, "target_node_mask") and bool(graph.target_node_mask.any()))
        for graph in graphs
    )
    target_pooling_summary = {
        "graphs_with_target_node": int(graphs_with_target),
        "graphs_using_mean_fallback": int(len(graphs) - graphs_with_target),
        "target_node_coverage": float(graphs_with_target / len(graphs)) if graphs else 0.0,
    }
    if STRUCT_CFG.pooling_type == "target":
        print(
            "[INFO] Target pooling coverage | "
            f"target={graphs_with_target}/{len(graphs)} | "
            f"mean_fallback={len(graphs) - graphs_with_target}"
        )
    fold_results = []
    model_paths = []
    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(split_indices(labels), start=1):
        set_seed(CFG.seed + fold_idx - 1)
        print(f"[INFO] Starting multiview 5-fold CV: fold {fold_idx}/5")
        train_labels = labels[train_idx]
        n_pos = int((train_labels == 1).sum())
        n_neg = len(train_labels) - n_pos
        sampler = None
        if CFG.sampler_type == "weighted" and n_pos > 0 and n_neg > 0:
            weights = [(n_neg / n_pos) if labels[idx] == 1 else 1.0 for idx in train_idx]
            sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), len(weights), replacement=True)

        fold_graphs, normalization = normalize_fold_graphs(
            graphs, train_idx,
            enabled=STRUCT_CFG.normalize_graph_node_features and args.structure_feature_mode != "topology",
        )
        train_ds = MultiViewDataset(seq_features[train_idx], subset_graphs(fold_graphs, train_idx), labels[train_idx], augment_seq=True)
        train_eval_ds = MultiViewDataset(seq_features[train_idx], subset_graphs(fold_graphs, train_idx), labels[train_idx], augment_seq=False)
        val_ds = MultiViewDataset(seq_features[val_idx], subset_graphs(fold_graphs, val_idx), labels[val_idx], augment_seq=False)
        test_ds = MultiViewDataset(seq_features[test_idx], subset_graphs(fold_graphs, test_idx), labels[test_idx], augment_seq=False)

        train_loader = create_loader(train_ds, batch_size=CFG.batch_size, shuffle=(sampler is None), sampler=sampler)
        train_eval_loader = create_loader(train_eval_ds, batch_size=CFG.batch_size)
        val_loader = create_loader(val_ds, batch_size=CFG.batch_size)
        test_loader = create_loader(test_ds, batch_size=CFG.batch_size)

        model = SequenceStructureMultiViewPredictor(
            seq_input_dim=seq_features.shape[2],
            graph_node_input_dim=graph_node_dim,
            edge_dim=edge_dim,
        ).to(CFG.device)
        sequence_checkpoint = None
        structure_checkpoint = None
        use_pretrained = bool(args.sequence_pretrained_dir and args.structure_pretrained_dir)
        if use_pretrained:
            threshold_tag = f"thr_{str(args.graph_dist_threshold).replace('.', 'p')}"
            sequence_checkpoint = os.path.join(
                args.sequence_pretrained_dir,
                f"best_sequence_cnn_lstm_fold_{fold_idx}.pth",
            )
            structure_checkpoint = os.path.join(
                args.structure_pretrained_dir,
                (
                    f"best_structure_only_{args.structure_feature_mode}"
                    f"_pool_{STRUCT_CFG.pooling_type}_{threshold_tag}"
                    f"_fold_{fold_idx}.pth"
                ),
            )
            load_pretrained_encoders(model, sequence_checkpoint, structure_checkpoint)
        criterion = build_criterion(n_pos=n_pos, n_neg=n_neg)

        save_path = os.path.join(model_dir, f"best_sequence_structure_adaptive_multiview_{args.structure_feature_mode}_fold_{fold_idx}.pth")
        save_metrics(normalization, save_path + ".normalization.json")
        history, val_metrics, test_metrics = train_model(
            model,
            train_loader,
            val_loader,
            test_loader,
            criterion,
            save_path,
            freeze_encoder_epochs=args.freeze_encoder_epochs if use_pretrained else 0,
        )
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
                "final_view_weights": model.fusion.view_weights.detach().cpu().numpy(),
                "model_path": save_path,
                "graph_normalization": normalization,
                "pretrained_sequence_checkpoint": sequence_checkpoint,
                "pretrained_structure_checkpoint": structure_checkpoint,
                "freeze_encoder_epochs": args.freeze_encoder_epochs if use_pretrained else 0,
                "patience": CFG.patience,
                "fusion_mode": CFG.fusion_mode,
                "residual_gate_init_bias": CFG.residual_gate_init_bias,
                "loss_weights": {
                    "adaptive_gamma": CFG.adaptive_gamma,
                    "auxiliary_loss_weight": CFG.auxiliary_loss_weight,
                    "consistency_loss_weight": CFG.consistency_loss_weight,
                },
                "imbalance_handling": {
                    "loss_type": CFG.loss_type,
                    "sampler_type": CFG.sampler_type,
                    "use_class_weight": CFG.use_class_weight,
                    "effective_pos_weight": (
                        float(n_neg / n_pos)
                        if CFG.loss_type == "bce" and CFG.use_class_weight and n_pos > 0 and n_neg > 0
                        else None
                    ),
                    "focal_alpha": CFG.focal_alpha if CFG.loss_type == "focal" else None,
                    "focal_gamma": CFG.focal_gamma if CFG.loss_type == "focal" else None,
                },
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
    mean_view_weights = np.mean(np.vstack([fold["final_view_weights"] for fold in fold_results]), axis=0)
    residual_gate_values = [
        fold["test_metrics"]["residual_gate_mean"] for fold in fold_results
        if "residual_gate_mean" in fold["test_metrics"]
    ]

    figures_dir = os.path.join(os.path.dirname(metrics_dir), "figures")
    roc_curve_path = os.path.join(figures_dir, f"multiview_5fold_oof_roc_{args.structure_feature_mode}.png")
    roc_curve_saved = plot_roc_curve(oof_y_true, oof_y_prob, roc_curve_path, title="Adaptive Multiview 5-Fold Out-of-Fold ROC Curve")

    metrics_path = os.path.join(metrics_dir, f"adaptive_multiview_5fold_metrics_{args.structure_feature_mode}.json")
    payload = {
        "cross_validation": {"n_splits": 5, "stratified": True, "shuffle": True, "seed": CFG.seed},
        "folds": fold_results,
        "cv_summary": cv_summary,
        "oof_predictions": {"y_true": oof_y_true, "y_prob": oof_y_prob},
        "num_samples": int(len(aligned_df)),
        "view_order": ["sequence", "structure"],
        "mean_final_view_weights": mean_view_weights,
        "fusion_mode": CFG.fusion_mode,
        "residual_gate_init_bias": CFG.residual_gate_init_bias,
        "loss_weights": {
            "adaptive_gamma": CFG.adaptive_gamma,
            "auxiliary_loss_weight": CFG.auxiliary_loss_weight,
            "consistency_loss_weight": CFG.consistency_loss_weight,
        },
        "imbalance_handling": {
            "loss_type": CFG.loss_type,
            "sampler_type": CFG.sampler_type,
            "use_class_weight": CFG.use_class_weight,
            "focal_alpha": CFG.focal_alpha if CFG.loss_type == "focal" else None,
            "focal_gamma": CFG.focal_gamma if CFG.loss_type == "focal" else None,
        },
        "residual_gate_summary": (
            {
                "mean": float(np.mean(residual_gate_values)),
                "std": float(np.std(residual_gate_values, ddof=1)),
                "values": residual_gate_values,
            }
            if residual_gate_values else None
        ),
        "model": "sequence_structure_adaptive_multiview",
        "model_paths": model_paths,
        "esm_cache_path": esm_cache_path,
        "graph_cache_path": graph_cache_path,
        "oof_roc_curve_path": roc_curve_path if roc_curve_saved else None,
        "sequence_hparams_reused": {
            "esm_model": SEQ_CFG.esm_model,
            "max_len": SEQ_CFG.max_len,
            "esm_reduced_dim": SEQ_CFG.esm_reduced_dim,
            "conv_filters": SEQ_CFG.conv_filters,
            "lstm_hidden_dim": SEQ_CFG.lstm_hidden_dim,
            "dropout": SEQ_CFG.dropout,
        },
        "structure_hparams_reused": {
            "graph_encoder_type": STRUCT_CFG.graph_encoder_type,
            "pooling_type": STRUCT_CFG.pooling_type,
            "graph_dist_threshold": STRUCT_CFG.graph_dist_threshold,
            "graph_hidden_dim": STRUCT_CFG.graph_hidden_dim,
            "graph_emb_dim": STRUCT_CFG.graph_emb_dim,
            "dropout": STRUCT_CFG.dropout,
        },
        "target_pooling_summary": target_pooling_summary,
    }
    if graph_report is not None:
        payload["graph_report_summary"] = {
            "num_graphs": graph_report["num_graphs"],
            "anomaly_count": graph_report["anomaly_count"],
            "node_count_stats": graph_report["node_count_stats"],
            "edge_count_stats_undirected": graph_report.get("edge_count_stats_undirected", {}),
        }
    save_metrics(payload, metrics_path)

    val_auc = cv_summary["validation"]["auc"]
    test_auc = cv_summary["test"]["auc"]
    print("[INFO] Adaptive multiview 5-fold cross-validation completed.")
    print(f"[INFO] Validation AUC: {val_auc['mean']:.4f} +/- {val_auc['std']:.4f} | Test AUC: {test_auc['mean']:.4f} +/- {test_auc['std']:.4f}")
    print(f"[INFO] Mean final view weights [sequence, structure]: {mean_view_weights}")
    if residual_gate_values:
        print(
            f"[INFO] Mean residual structure gate: "
            f"{np.mean(residual_gate_values):.4f} +/- {np.std(residual_gate_values, ddof=1):.4f}"
        )
    print(f"[INFO] Models saved to: {model_dir}")
    print(f"[INFO] Metrics saved to: {metrics_path}")
    return {"val_auc": val_auc["mean"], "test_auc": test_auc["mean"], "model_paths": model_paths, "metrics_path": metrics_path}


def main():
    parser = argparse.ArgumentParser(description="Adaptive multiview palmitoylation predictor: sequence + structure")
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
    parser.add_argument("--save_dir", type=str, default="./multiview_results")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--strict_align", action="store_true")
    parser.add_argument("--skip_data_scan", action="store_true")
    parser.add_argument("--refresh_cache", action="store_true")
    parser.add_argument("--refresh_esm_cache", action="store_true")
    parser.add_argument("--refresh_graph_cache", action="store_true")
    parser.add_argument("--sequence_pretrained_dir", type=str, default=None)
    parser.add_argument("--structure_pretrained_dir", type=str, default=None)
    parser.add_argument("--freeze_encoder_epochs", type=int, default=3)

    parser.add_argument("--max_len", type=int, default=SEQ_CFG.max_len)
    parser.add_argument("--esm_model", type=str, default=SEQ_CFG.esm_model)
    parser.add_argument("--esm_batch_size", type=int, default=SEQ_CFG.esm_batch_size)
    parser.add_argument("--batch_size", type=int, default=CFG.batch_size)
    parser.add_argument("--epochs", type=int, default=CFG.epochs)
    parser.add_argument("--patience", type=int, default=CFG.patience)
    parser.add_argument("--num_workers", type=int, default=CFG.num_workers)
    parser.add_argument("--seq_lr", type=float, default=CFG.seq_lr)
    parser.add_argument("--struct_lr", type=float, default=CFG.struct_lr)
    parser.add_argument("--fusion_lr", type=float, default=CFG.fusion_lr)
    parser.add_argument("--weight_decay", type=float, default=CFG.weight_decay)
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default=CFG.fusion_mode,
        choices=["adaptive", "residual_gate"],
    )
    parser.add_argument(
        "--residual_gate_init_bias",
        type=float,
        default=CFG.residual_gate_init_bias,
    )
    parser.add_argument("--adaptive_gamma", type=float, default=CFG.adaptive_gamma)
    parser.add_argument("--auxiliary_loss_weight", type=float, default=CFG.auxiliary_loss_weight)
    parser.add_argument("--consistency_loss_weight", type=float, default=CFG.consistency_loss_weight)

    parser.add_argument("--graph_dist_threshold", type=float, default=STRUCT_CFG.graph_dist_threshold)
    parser.add_argument("--graph_encoder_type", type=str, default=STRUCT_CFG.graph_encoder_type, choices=["gine", "graphsage"])
    parser.add_argument(
        "--pooling_type",
        type=str,
        default=STRUCT_CFG.pooling_type,
        choices=["mean", "mean_max", "attention", "target"],
    )
    parser.add_argument("--min_sample_plddt", type=float, default=STRUCT_CFG.min_sample_plddt)
    parser.add_argument("--min_protein_plddt", type=float, default=None)
    parser.add_argument("--use_dssp_features", type=str2bool, default=STRUCT_CFG.use_dssp_features)
    parser.add_argument("--use_target_anchor_features", type=str2bool, default=STRUCT_CFG.use_target_anchor_features)
    parser.add_argument("--structure_feature_mode", type=str, default="structure", choices=["structure", "existing_graph", "topology"])

    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--loss_type", type=str, choices=["focal", "bce"], default=CFG.loss_type)
    parser.add_argument("--sampler_type", type=str, choices=["weighted", "none"], default=CFG.sampler_type)
    parser.add_argument("--use_class_weight", type=str2bool, default=CFG.use_class_weight)
    parser.add_argument(
        "--use_focal",
        type=str2bool,
        default=None,
        help="Deprecated compatibility option; overrides --loss_type when supplied.",
    )
    args = parser.parse_args()

    if args.use_focal is not None:
        args.loss_type = "focal" if args.use_focal else "bce"

    if bool(args.sequence_pretrained_dir) != bool(args.structure_pretrained_dir):
        raise ValueError(
            "--sequence_pretrained_dir and --structure_pretrained_dir must be provided together."
        )
    if args.freeze_encoder_epochs < 0:
        raise ValueError("--freeze_encoder_epochs must be non-negative.")
    if args.patience < 1:
        raise ValueError("--patience must be at least 1.")
    for name in (
        "adaptive_gamma",
        "auxiliary_loss_weight",
        "consistency_loss_weight",
    ):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name} must be non-negative.")

    apply_args_to_cfg(args)
    if CFG.loss_type == "bce" and CFG.sampler_type == "weighted" and CFG.use_class_weight:
        print(
            "[WARN] Both weighted sampling and BCE pos_weight are enabled; "
            "this applies class-imbalance correction twice."
        )
    set_seed(CFG.seed)
    print(
        "[INFO] Multiview objective | "
        f"fusion={CFG.fusion_mode} | adaptive_gamma={CFG.adaptive_gamma:g} | "
        f"auxiliary_weight={CFG.auxiliary_loss_weight:g} | "
        f"consistency_weight={CFG.consistency_loss_weight:g} | "
        f"loss={CFG.loss_type} | sampler={CFG.sampler_type} | "
        f"class_weight={CFG.use_class_weight} | "
        f"patience={CFG.patience}"
    )
    os.makedirs(args.save_dir, exist_ok=True)
    metrics_dir = os.path.join(args.save_dir, "metrics")
    model_dir = os.path.join(args.save_dir, "models")
    cache_dir = args.cache_dir or os.path.join(args.save_dir, "cache")
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    run_experiment(args, metrics_dir, model_dir, cache_dir)


if __name__ == "__main__":
    main()
