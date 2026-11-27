import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler

from .config import CFG
from .data import SequenceDataset, extract_esm2_features, load_esm2_model, read_sequence_dataframe
from .model import FocalLoss, SequenceCNNLSTMPredictor
from .train import create_loader, evaluate_model, split_indices, train_model
from .utils import file_fingerprint, plot_roc_curve, save_metrics, set_seed, stable_hash


def str2bool(value):
    if isinstance(value, bool):
        return value
    normalized = str(value).lower()
    if normalized in {"true", "1", "yes", "y", "on"}:
        return True
    if normalized in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def build_esm_cache_path(cache_dir: str, seq_df, pos_csv: str, neg_csv: str) -> str:
    sample_records = seq_df[["protein_id", "site_norm", "chain_norm", "sequence", "label"]].fillna("").to_dict("records")
    signature = {
        "esm_cache_version": CFG.esm_cache_version,
        "esm_model": CFG.esm_model,
        "max_len": CFG.max_len,
        "pos_csv": file_fingerprint(pos_csv),
        "neg_csv": file_fingerprint(neg_csv),
        "samples": sample_records,
    }
    return os.path.join(cache_dir, f"seq_esm_{stable_hash(signature)}.npz")


def summarize_cv_metrics(fold_results: list, split_name: str) -> dict:
    metric_names = ("auc", "acc", "f1", "precision", "recall", "specificity", "mcc", "loss")
    summary = {}
    for name in metric_names:
        values = np.asarray([fold[split_name][name] for fold in fold_results], dtype=float)
        summary[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    return summary


def run_experiment(args, metrics_dir: str, model_dir: str, cache_dir: str) -> dict:
    seq_df = read_sequence_dataframe(args.pos_csv, args.neg_csv, args.seq_col, args.id_col, args.site_col, args.chain_col)
    print(f"[INFO] Loaded {len(seq_df)} sequence samples.")

    esm_cache_path = build_esm_cache_path(cache_dir, seq_df, args.pos_csv, args.neg_csv)
    use_esm_cache = os.path.exists(esm_cache_path) and not args.refresh_esm_cache and not args.refresh_cache
    if use_esm_cache:
        print(f"[INFO] Loading cached ESM2 features from {esm_cache_path}")
        seq_features = np.load(esm_cache_path)["features"].astype("float32")
    else:
        if os.path.exists(esm_cache_path):
            print(f"[INFO] Refreshing ESM2 cache at {esm_cache_path}")
        tokenizer, esm_model = load_esm2_model(CFG.esm_model, CFG.device)
        seq_features = extract_esm2_features(
            seq_df["sequence"].tolist(),
            tokenizer=tokenizer,
            model=esm_model,
            max_len=CFG.max_len,
            batch_size=CFG.esm_batch_size,
            device=CFG.device,
        )
        np.savez_compressed(esm_cache_path, features=seq_features)
        print(f"[INFO] Saved ESM2 cache to {esm_cache_path}")

    labels = seq_df["label"].astype("float32").values
    fold_results = []
    model_paths = []
    for fold_idx, (train_idx, val_idx, test_idx) in enumerate(split_indices(labels), start=1):
        set_seed(CFG.seed + fold_idx - 1)
        print(f"[INFO] Starting sequence 5-fold CV: fold {fold_idx}/5")
        train_labels = labels[train_idx]
        n_pos = int((train_labels == 1).sum())
        n_neg = len(train_labels) - n_pos
        sampler = None
        if n_pos > 0 and n_neg > 0:
            weights = [(n_neg / n_pos) if labels[idx] == 1 else 1.0 for idx in train_idx]
            sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), len(weights), replacement=True)

        train_ds = SequenceDataset(seq_features[train_idx], labels[train_idx], augment=True)
        train_eval_ds = SequenceDataset(seq_features[train_idx], labels[train_idx], augment=False)
        val_ds = SequenceDataset(seq_features[val_idx], labels[val_idx], augment=False)
        test_ds = SequenceDataset(seq_features[test_idx], labels[test_idx], augment=False)

        train_loader = create_loader(train_ds, batch_size=CFG.batch_size, shuffle=(sampler is None), sampler=sampler)
        train_eval_loader = create_loader(train_eval_ds, batch_size=CFG.batch_size)
        val_loader = create_loader(val_ds, batch_size=CFG.batch_size)
        test_loader = create_loader(test_ds, batch_size=CFG.batch_size)

        model = SequenceCNNLSTMPredictor(seq_input_dim=seq_features.shape[2]).to(CFG.device)
        if CFG.use_focal:
            criterion = FocalLoss(alpha=CFG.focal_alpha, gamma=CFG.focal_gamma)
        elif CFG.use_class_weight and n_pos > 0 and n_neg > 0:
            pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=CFG.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()

        save_path = os.path.join(model_dir, f"best_sequence_cnn_lstm_fold_{fold_idx}.pth")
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

    metrics_path = os.path.join(metrics_dir, "sequence_cnn_lstm_5fold_metrics.json")
    figures_dir = os.path.join(os.path.dirname(metrics_dir), "figures")
    roc_curve_path = os.path.join(figures_dir, "sequence_cnn_lstm_5fold_oof_roc.png")
    roc_curve_saved = plot_roc_curve(
        oof_y_true,
        oof_y_prob,
        roc_curve_path,
        title="Sequence 5-Fold Out-of-Fold ROC Curve",
    )
    payload = {
        "cross_validation": {"n_splits": 5, "stratified": True, "shuffle": True, "seed": CFG.seed},
        "folds": fold_results,
        "cv_summary": cv_summary,
        "oof_predictions": {"y_true": oof_y_true, "y_prob": oof_y_prob},
        "num_samples": int(len(seq_df)),
        "esm_model": CFG.esm_model,
        "max_len": CFG.max_len,
        "esm_reduced_dim": CFG.esm_reduced_dim,
        "model": "sequence_only_esm2_linear512_cnn_lstm_attention",
        "model_paths": model_paths,
        "esm_cache_path": esm_cache_path,
        "oof_roc_curve_path": roc_curve_path if roc_curve_saved else None,
    }
    save_metrics(payload, metrics_path)

    val_auc = cv_summary["validation"]["auc"]
    test_auc = cv_summary["test"]["auc"]
    print("[INFO] Sequence baseline 5-fold cross-validation completed.")
    print(f"[INFO] Validation AUC: {val_auc['mean']:.4f} +/- {val_auc['std']:.4f} | Test AUC: {test_auc['mean']:.4f} +/- {test_auc['std']:.4f}")
    print(f"[INFO] Models saved to: {model_dir}")
    if roc_curve_saved:
        print(f"[INFO] Out-of-fold ROC curve saved to: {roc_curve_path}")
    print(f"[INFO] Metrics saved to: {metrics_path}")
    return {
        "val_auc": val_auc["mean"],
        "test_auc": test_auc["mean"],
        "model_paths": model_paths,
        "metrics_path": metrics_path,
        "oof_roc_curve_path": roc_curve_path if roc_curve_saved else None,
    }


def main():
    parser = argparse.ArgumentParser(description="Sequence-only baseline: ESM2 -> 512D -> CNN+LSTM")
    parser.add_argument("--pos_csv", type=str, required=True)
    parser.add_argument("--neg_csv", type=str, required=True)
    parser.add_argument("--seq_col", type=str, default="Fragment")
    parser.add_argument("--id_col", type=str, default="ID")
    parser.add_argument("--site_col", type=str, default="Site")
    parser.add_argument("--chain_col", type=str, default="Chain")
    parser.add_argument("--save_dir", type=str, default="./sequence_baseline_results")
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--max_len", type=int, default=CFG.max_len)
    parser.add_argument("--batch_size", type=int, default=CFG.batch_size)
    parser.add_argument("--esm_batch_size", type=int, default=CFG.esm_batch_size)
    parser.add_argument("--epochs", type=int, default=CFG.epochs)
    parser.add_argument("--num_workers", type=int, default=CFG.num_workers)
    parser.add_argument("--lr", type=float, default=CFG.lr)
    parser.add_argument("--weight_decay", type=float, default=CFG.weight_decay)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--refresh_cache", action="store_true")
    parser.add_argument("--refresh_esm_cache", action="store_true")
    parser.add_argument("--use_focal", type=str2bool, default=CFG.use_focal)
    args = parser.parse_args()

    CFG.max_len = args.max_len
    CFG.batch_size = args.batch_size
    CFG.esm_batch_size = args.esm_batch_size
    CFG.epochs = args.epochs
    CFG.num_workers = args.num_workers
    CFG.lr = args.lr
    CFG.weight_decay = args.weight_decay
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

    run_experiment(args, metrics_dir, model_dir, cache_dir)


if __name__ == "__main__":
    main()

