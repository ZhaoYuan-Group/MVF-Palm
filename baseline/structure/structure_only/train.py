from contextlib import nullcontext
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from .config import CFG
from .data import collate_graph_only
from .utils import compute_auc, find_optimal_threshold


def _get_autocast(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=device.type, enabled=True)
    if device.type == "cuda" and hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "autocast"):
        return torch.cuda.amp.autocast(enabled=True)
    return nullcontext()


def _get_grad_scaler(enabled: bool):
    if not enabled:
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            try:
                return torch.amp.GradScaler("cuda", enabled=False)
            except TypeError:
                return torch.amp.GradScaler(enabled=False)
        if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "GradScaler"):
            return torch.cuda.amp.GradScaler(enabled=False)
        return None

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except TypeError:
            return torch.amp.GradScaler(enabled=True)
    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "GradScaler"):
        return torch.cuda.amp.GradScaler(enabled=True)
    return None


def _tensor_is_finite(tensor: Optional[torch.Tensor]) -> bool:
    if tensor is None:
        return True
    return bool(torch.isfinite(tensor).all().item())


def create_loader(dataset, batch_size: int, shuffle: bool = False, sampler=None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=CFG.num_workers,
        pin_memory=bool(CFG.device.type == "cuda"),
        collate_fn=collate_graph_only,
    )


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: Optional[nn.Module], device: torch.device, threshold: float = 0.5):
    model.eval()
    amp_enabled = bool(CFG.use_amp and device.type == "cuda")
    y_true = []
    y_prob = []
    total_loss = 0.0
    total_samples = 0
    skipped_batches = 0

    with torch.no_grad():
        for graph_batch, labels in loader:
            graph_batch = graph_batch.to(device)
            labels = labels.to(device, non_blocking=True)
            if not _tensor_is_finite(graph_batch.x) or not _tensor_is_finite(graph_batch.edge_attr) or not _tensor_is_finite(labels):
                skipped_batches += 1
                continue
            with _get_autocast(device, amp_enabled):
                logits = model(graph_batch)
                if not _tensor_is_finite(logits):
                    skipped_batches += 1
                    continue
                if criterion is not None:
                    loss = criterion(logits, labels)
                    if not _tensor_is_finite(loss):
                        skipped_batches += 1
                        continue
                    total_loss += loss.item() * labels.size(0)
            y_prob.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
            y_true.extend(labels.cpu().numpy().tolist())
            total_samples += labels.size(0)

    if skipped_batches > 0:
        print(f"[WARN] Skipped {skipped_batches} non-finite eval batches.")

    y_true_np = np.array(y_true)
    y_prob_np = np.array(y_prob)
    if len(y_true_np) == 0:
        return {
            "auc": 0.0,
            "acc": 0.0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
            "mcc": 0.0,
            "loss": 0.0,
            "y_true": y_true_np,
            "y_prob": y_prob_np,
        }

    y_pred_np = (y_prob_np > threshold).astype(int)
    cm = confusion_matrix(y_true_np, y_pred_np) if len(y_true_np) > 0 else np.array([[0]])
    if cm.size == 1:
        tn = cm[0, 0] if len(y_pred_np) > 0 and y_pred_np[0] == 0 else 0
        fp = fn = tp = 0
    else:
        tn, fp, fn, tp = cm.ravel()

    return {
        "auc": compute_auc(y_true_np, y_prob_np),
        "acc": accuracy_score(y_true_np, y_pred_np),
        "f1": f1_score(y_true_np, y_pred_np, zero_division=0),
        "precision": precision_score(y_true_np, y_pred_np, zero_division=0),
        "recall": recall_score(y_true_np, y_pred_np, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "mcc": matthews_corrcoef(y_true_np, y_pred_np) if len(np.unique(y_pred_np)) > 1 and len(np.unique(y_true_np)) > 1 else 0.0,
        "loss": total_loss / total_samples if total_samples > 0 else 0.0,
        "y_true": y_true_np,
        "y_prob": y_prob_np,
    }


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader, criterion: nn.Module, save_path: str):
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    amp_enabled_global = bool(CFG.use_amp and CFG.device.type == "cuda")
    scaler = _get_grad_scaler(amp_enabled_global)
    best_state = None
    best_val_auc = -np.inf
    epochs_no_improve = 0
    history = {"train_loss": [], "train_auc": [], "val_loss": [], "val_auc": []}

    for epoch in range(1, CFG.epochs + 1):
        model.train()
        train_probs = []
        train_targets = []
        losses = []
        skipped_batches = 0

        for graph_batch, labels in train_loader:
            graph_batch = graph_batch.to(CFG.device)
            labels = labels.to(CFG.device, non_blocking=True)
            if not _tensor_is_finite(graph_batch.x) or not _tensor_is_finite(graph_batch.edge_attr) or not _tensor_is_finite(labels):
                skipped_batches += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            with _get_autocast(CFG.device, amp_enabled_global):
                logits = model(graph_batch)
                labels_smooth = labels * (1.0 - CFG.label_smooth_eps) + 0.5 * CFG.label_smooth_eps
                loss = criterion(logits, labels_smooth)
            if not _tensor_is_finite(logits) or not _tensor_is_finite(loss):
                skipped_batches += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.clip_norm)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            losses.append(loss.item())
            train_probs.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
            train_targets.extend(labels.detach().cpu().numpy().tolist())

        if skipped_batches > 0:
            print(f"[WARN] Epoch {epoch}: skipped {skipped_batches} non-finite train batches.")

        train_auc = compute_auc(np.array(train_targets), np.array(train_probs)) if train_probs else 0.5
        val_metrics = evaluate_model(model, val_loader, criterion=criterion, device=CFG.device)

        history["train_loss"].append(float(np.mean(losses)) if losses else 0.0)
        history["train_auc"].append(train_auc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_auc"].append(val_metrics["auc"])
        scheduler.step(val_metrics["auc"])

        print(
            f"Epoch {epoch}/{CFG.epochs} | "
            f"train_loss={history['train_loss'][-1]:.4f} | "
            f"train_auc={train_auc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f}"
        )

        if val_metrics["auc"] > best_val_auc + 1e-4:
            best_val_auc = val_metrics["auc"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(best_state, save_path)
            epochs_no_improve = 0
            print(f"[INFO] Saved new best structure-only model to {save_path}")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= CFG.patience:
            print(f"[INFO] Early stopping triggered at epoch {epoch}")
            break

    if best_state is None:
        raise RuntimeError("Training finished without producing a valid best checkpoint.")

    model.load_state_dict(best_state)
    val_best = evaluate_model(model, val_loader, criterion=criterion, device=CFG.device)
    threshold = find_optimal_threshold(val_best["y_true"], val_best["y_prob"])
    test_metrics = evaluate_model(model, test_loader, criterion=criterion, device=CFG.device, threshold=threshold)
    test_metrics["optimal_threshold_from_val"] = threshold
    return history, val_best, test_metrics


def split_indices(labels: np.ndarray):
    labels = np.asarray(labels)
    all_idx = np.arange(len(labels))
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=CFG.seed)
    folds = []
    for fold_idx, (train_val_idx, test_idx) in enumerate(splitter.split(all_idx, labels), start=1):
        train_idx, val_idx = train_test_split(
            train_val_idx,
            test_size=0.125,
            random_state=CFG.seed + fold_idx,
            stratify=labels[train_val_idx],
        )
        folds.append((train_idx, val_idx, test_idx))
    return folds


def subset_graphs(graphs: List[Data], indices: np.ndarray) -> List[Data]:
    return [graphs[int(idx)] for idx in indices]
