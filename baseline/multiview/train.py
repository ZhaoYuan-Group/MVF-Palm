from contextlib import nullcontext
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

from sequence.sequence_baseline.utils import compute_auc, find_optimal_threshold

from .config import CFG
from .data import collate_multiview
from .model import multiview_loss


def _get_autocast(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=device.type, enabled=True)
    if device.type == "cuda" and hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "autocast"):
        return torch.cuda.amp.autocast(enabled=True)
    return nullcontext()


def _get_grad_scaler(enabled: bool):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    if hasattr(torch.cuda, "amp") and hasattr(torch.cuda.amp, "GradScaler"):
        return torch.cuda.amp.GradScaler(enabled=enabled)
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
        collate_fn=collate_multiview,
    )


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


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: Optional[nn.Module], device: torch.device, threshold: float = 0.5):
    model.eval()
    amp_enabled = bool(CFG.use_amp and device.type == "cuda")
    y_true, y_prob = [], []
    total_loss, total_samples = 0.0, 0
    skipped_batches = 0
    view_weight_records = []
    residual_gate_records = []

    with torch.no_grad():
        for seq_x, graph_batch, labels in loader:
            seq_x = seq_x.to(device, non_blocking=True)
            graph_batch = graph_batch.to(device)
            labels = labels.to(device, non_blocking=True)
            if not _tensor_is_finite(seq_x) or not _tensor_is_finite(graph_batch.x) or not _tensor_is_finite(graph_batch.edge_attr):
                skipped_batches += 1
                continue
            with _get_autocast(device, amp_enabled):
                outputs = model(seq_x, graph_batch)
                logits = outputs["logits"]
                if criterion is not None:
                    loss = multiview_loss(outputs, labels, criterion) + model.fusion.adaptive_regularization()
                    total_loss += loss.item() * labels.size(0)
            if not _tensor_is_finite(logits):
                skipped_batches += 1
                continue
            y_prob.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
            y_true.extend(labels.cpu().numpy().tolist())
            view_weight_records.append(outputs["view_weights"].cpu().numpy())
            if outputs.get("residual_gate") is not None:
                residual_gate_records.extend(outputs["residual_gate"].float().cpu().numpy().tolist())
            total_samples += labels.size(0)

    if skipped_batches > 0:
        print(f"[WARN] Skipped {skipped_batches} non-finite eval batches.")

    y_true_np = np.array(y_true)
    y_prob_np = np.array(y_prob)
    if len(y_true_np) == 0:
        return {"auc": 0.0, "acc": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0, "specificity": 0.0, "mcc": 0.0, "loss": 0.0, "y_true": y_true_np, "y_prob": y_prob_np}

    y_pred_np = (y_prob_np > threshold).astype(int)
    cm = confusion_matrix(y_true_np, y_pred_np)
    if cm.size == 1:
        tn = cm[0, 0] if y_pred_np.size > 0 and y_pred_np[0] == 0 else 0
        fp = fn = tp = 0
    else:
        tn, fp, fn, tp = cm.ravel()

    metrics = {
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
    if view_weight_records:
        metrics["view_weights"] = np.mean(np.vstack(view_weight_records), axis=0)
    if residual_gate_records:
        metrics["residual_gate_mean"] = float(np.mean(residual_gate_records))
        metrics["residual_gate_std"] = float(np.std(residual_gate_records))
    return metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    save_path: str,
    freeze_encoder_epochs: int = 0,
):
    freeze_encoder_epochs = max(0, int(freeze_encoder_epochs))
    encoders = (model.sequence_encoder, model.structure_encoder)
    if freeze_encoder_epochs > 0:
        for encoder in encoders:
            encoder.requires_grad_(False)
        print(f"[INFO] Encoders frozen for the first {freeze_encoder_epochs} epochs.")

    optimizer = torch.optim.AdamW(
        [
            {"params": model.sequence_encoder.parameters(), "lr": CFG.seq_lr},
            {"params": model.structure_encoder.parameters(), "lr": CFG.struct_lr},
            {"params": model.fusion.parameters(), "lr": CFG.fusion_lr},
        ],
        weight_decay=CFG.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    amp_enabled = bool(CFG.use_amp and CFG.device.type == "cuda")
    scaler = _get_grad_scaler(amp_enabled)
    best_state = None
    best_val_auc = -np.inf
    epochs_no_improve = 0
    history = {
        "train_loss": [],
        "train_auc": [],
        "val_loss": [],
        "val_auc": [],
        "view_weights": [],
        "residual_gate_mean": [],
    }

    for epoch in range(1, CFG.epochs + 1):
        if freeze_encoder_epochs > 0 and epoch == freeze_encoder_epochs + 1:
            for encoder in encoders:
                encoder.requires_grad_(True)
            epochs_no_improve = 0
            print(
                f"[INFO] Encoders unfrozen at epoch {epoch}; "
                "early-stopping counter reset."
            )

        model.train()
        if epoch <= freeze_encoder_epochs:
            for encoder in encoders:
                encoder.eval()
        train_probs, train_targets, losses = [], [], []
        skipped_batches = 0

        for seq_x, graph_batch, labels in train_loader:
            seq_x = seq_x.to(CFG.device, non_blocking=True)
            graph_batch = graph_batch.to(CFG.device)
            labels = labels.to(CFG.device, non_blocking=True)
            if not _tensor_is_finite(seq_x) or not _tensor_is_finite(graph_batch.x) or not _tensor_is_finite(graph_batch.edge_attr):
                skipped_batches += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            with _get_autocast(CFG.device, amp_enabled):
                outputs = model(seq_x, graph_batch)
                loss = multiview_loss(outputs, labels, criterion) + model.fusion.adaptive_regularization()
            if not _tensor_is_finite(outputs["logits"]) or not _tensor_is_finite(loss):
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
            model.fusion.update_view_weights()

            losses.append(loss.item())
            train_probs.extend(torch.sigmoid(outputs["logits"]).detach().cpu().numpy().tolist())
            train_targets.extend(labels.detach().cpu().numpy().tolist())

        if skipped_batches > 0:
            print(f"[WARN] Epoch {epoch}: skipped {skipped_batches} non-finite train batches.")

        train_auc = compute_auc(np.array(train_targets), np.array(train_probs)) if train_probs else 0.5
        val_metrics = evaluate_model(model, val_loader, criterion=criterion, device=CFG.device)
        scheduler.step(val_metrics["auc"])

        history["train_loss"].append(float(np.mean(losses)) if losses else 0.0)
        history["train_auc"].append(train_auc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_auc"].append(val_metrics["auc"])
        history["view_weights"].append(model.fusion.view_weights.detach().cpu().numpy().tolist())
        history["residual_gate_mean"].append(val_metrics.get("residual_gate_mean"))

        weight_text = ", ".join(f"{value:.3f}" for value in history["view_weights"][-1])
        gate_text = ""
        if history["residual_gate_mean"][-1] is not None:
            gate_text = f" | residual_gate={history['residual_gate_mean'][-1]:.4f}"
        print(
            f"Epoch {epoch}/{CFG.epochs} | train_loss={history['train_loss'][-1]:.4f} | "
            f"train_auc={train_auc:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_auc={val_metrics['auc']:.4f} | view_weights=[{weight_text}]"
            f"{gate_text}"
        )

        if val_metrics["auc"] > best_val_auc + 1e-4:
            best_val_auc = val_metrics["auc"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(best_state, save_path)
            epochs_no_improve = 0
            print(f"[INFO] Saved new best multiview model to {save_path}")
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
