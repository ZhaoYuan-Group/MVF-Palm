import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch

from sequence.sequence_baseline.config import CFG as SEQ_CFG
from sequence.sequence_baseline.model import FocalLoss
from structure.structure_only.model import GraphEncoder

from .config import CFG


class SequenceEncoder(nn.Module):
    

    def __init__(self, seq_input_dim: int):
        super().__init__()
        self.esm_reduce = nn.Sequential(
            nn.Linear(seq_input_dim, SEQ_CFG.esm_reduced_dim),
            nn.LayerNorm(SEQ_CFG.esm_reduced_dim),
            nn.GELU(),
            nn.Dropout(SEQ_CFG.dropout),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(SEQ_CFG.esm_reduced_dim, SEQ_CFG.conv_filters, kernel_size=5, padding=2),
            nn.BatchNorm1d(SEQ_CFG.conv_filters),
            nn.GELU(),
            nn.Dropout(SEQ_CFG.spatial_dropout),
            nn.Conv1d(SEQ_CFG.conv_filters, SEQ_CFG.conv_filters, kernel_size=3, padding=1),
            nn.BatchNorm1d(SEQ_CFG.conv_filters),
            nn.GELU(),
            nn.Dropout(SEQ_CFG.dropout),
        )
        self.lstm = nn.LSTM(
            input_size=SEQ_CFG.conv_filters,
            hidden_size=SEQ_CFG.lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.output_dim = 2 * SEQ_CFG.lstm_hidden_dim
        self.attention = nn.Sequential(
            nn.Linear(self.output_dim, SEQ_CFG.classifier_hidden_dim),
            nn.Tanh(),
            nn.Linear(SEQ_CFG.classifier_hidden_dim, 1),
        )

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        mask = seq_x.abs().sum(dim=-1) > 0
        all_pad = ~mask.any(dim=1)
        if all_pad.any():
            mask = mask.clone()
            mask[all_pad, 0] = True

        x = self.esm_reduce(seq_x)
        x = x * mask.unsqueeze(-1).to(x.dtype)
        x = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = x * mask.unsqueeze(-1).to(x.dtype)
        lstm_out, _ = self.lstm(x)
        lstm_out = lstm_out * mask.unsqueeze(-1).to(lstm_out.dtype)
        scores = self.attention(lstm_out).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return torch.sum(lstm_out * weights, dim=1)


class AdaptiveViewWeightingHead(nn.Module):
    

    def __init__(self, view_dims):
        super().__init__()
        self.view_dims = list(view_dims)
        self.view_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(dim, CFG.fusion_dim),
                    nn.LayerNorm(CFG.fusion_dim),
                    nn.GELU(),
                    nn.Dropout(CFG.fusion_dropout),
                )
                for dim in self.view_dims
            ]
        )
        self.view_classifiers = nn.ModuleList([nn.Linear(CFG.fusion_dim, 1) for _ in self.view_dims])
        self.fused_classifier = nn.Sequential(
            nn.Linear(CFG.fusion_dim, CFG.fusion_hidden_dim),
            nn.LayerNorm(CFG.fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(CFG.fusion_dropout),
            nn.Linear(CFG.fusion_hidden_dim, 1),
        )
        self.fusion_mode = CFG.fusion_mode
        if self.fusion_mode not in {"adaptive", "residual_gate"}:
            raise ValueError(f"Unsupported fusion mode: {self.fusion_mode}")
        self.residual_gate = nn.Linear(CFG.fusion_dim * 2, 1)
        nn.init.zeros_(self.residual_gate.weight)
        nn.init.constant_(self.residual_gate.bias, CFG.residual_gate_init_bias)
        self.register_buffer("view_weights", torch.full((len(self.view_dims),), 1.0 / len(self.view_dims)))
        self.register_buffer("last_residual_gate_mean", torch.sigmoid(torch.tensor(CFG.residual_gate_init_bias)))

    @torch.no_grad()
    def update_view_weights(self) -> None:
        if self.fusion_mode == "residual_gate":
            gate = self.last_residual_gate_mean.clamp(0.0, 1.0)
            effective = torch.stack([torch.ones_like(gate), gate])
            effective = effective / effective.sum().clamp_min(1e-8)
            momentum = CFG.adaptive_update_momentum
            self.view_weights.mul_(momentum).add_(effective, alpha=1.0 - momentum)
            self.view_weights.div_(self.view_weights.sum().clamp_min(1e-8))
            return

        norms = []
        for classifier in self.view_classifiers:
            norm = torch.norm(classifier.weight.detach(), p="fro").clamp_min(1e-8).pow(2.0 / 3.0)
            norms.append(norm)
        weights = torch.stack(norms)
        weights = weights / weights.sum().clamp_min(1e-8)
        momentum = CFG.adaptive_update_momentum
        self.view_weights.mul_(momentum).add_(weights.to(self.view_weights.device), alpha=1.0 - momentum)
        self.view_weights.div_(self.view_weights.sum().clamp_min(1e-8))

    def adaptive_regularization(self) -> torch.Tensor:
        if self.fusion_mode == "residual_gate":
            return CFG.adaptive_gamma * self.residual_gate.weight.pow(2).sum()

        reg = torch.zeros((), dtype=self.view_weights.dtype, device=self.view_weights.device)
        for weight, classifier in zip(self.view_weights, self.view_classifiers):
            reg = reg + classifier.weight.pow(2).sum() / weight.clamp_min(1e-6).pow(2)
        return CFG.adaptive_gamma * reg

    def forward(self, embeddings):
        projected = [projector(emb) for projector, emb in zip(self.view_projections, embeddings)]
        residual_gate = None
        if self.fusion_mode == "residual_gate":
            residual_gate = torch.sigmoid(self.residual_gate(torch.cat(projected, dim=1)))
            weighted_shared = projected[0] + residual_gate * projected[1]
            with torch.no_grad():
                self.last_residual_gate_mean.copy_(
                    residual_gate.detach().float().mean().to(self.last_residual_gate_mean.device)
                )
        else:
            weighted_shared = torch.stack(
                [weight * view for weight, view in zip(self.view_weights.to(projected[0].device), projected)],
                dim=0,
            ).sum(dim=0)
        view_logits = [classifier(view).squeeze(1) for classifier, view in zip(self.view_classifiers, projected)]
        fused_logits = self.fused_classifier(weighted_shared).squeeze(1)
        return {
            "logits": fused_logits,
            "view_logits": view_logits,
            "projected": projected,
            "view_weights": self.view_weights.detach().clone(),
            "residual_gate": residual_gate.squeeze(1) if residual_gate is not None else None,
        }


class SequenceStructureMultiViewPredictor(nn.Module):
    def __init__(self, seq_input_dim: int, graph_node_input_dim: int, edge_dim: int):
        super().__init__()
        self.sequence_encoder = SequenceEncoder(seq_input_dim=seq_input_dim)
        self.structure_encoder = GraphEncoder(node_input_dim=graph_node_input_dim, edge_dim=edge_dim)
        self.fusion = AdaptiveViewWeightingHead([self.sequence_encoder.output_dim, self.structure_encoder.project[0].out_features])

    def forward(self, seq_x: torch.Tensor, graph_batch: Batch):
        seq_emb = self.sequence_encoder(seq_x)
        graph_emb = self.structure_encoder(graph_batch)
        return self.fusion([seq_emb, graph_emb])


def build_criterion(n_pos: int, n_neg: int):
    if CFG.loss_type == "focal":
        return FocalLoss(alpha=CFG.focal_alpha, gamma=CFG.focal_gamma)
    if CFG.loss_type == "bce" and CFG.use_class_weight and n_pos > 0 and n_neg > 0:
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=CFG.device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if CFG.loss_type == "bce":
        return nn.BCEWithLogitsLoss()
    raise ValueError(f"Unsupported loss type: {CFG.loss_type}")


def multiview_loss(outputs: dict, labels: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
    labels_smooth = labels * (1.0 - CFG.label_smooth_eps) + 0.5 * CFG.label_smooth_eps
    fused_loss = criterion(outputs["logits"], labels_smooth)
    aux_loss = torch.zeros((), dtype=fused_loss.dtype, device=fused_loss.device)
    for view_logits in outputs["view_logits"]:
        aux_loss = aux_loss + criterion(view_logits, labels_smooth)
    aux_loss = aux_loss / max(len(outputs["view_logits"]), 1)

    consistency = torch.zeros((), dtype=fused_loss.dtype, device=fused_loss.device)
    fused_prob = torch.sigmoid(outputs["logits"].detach())
    for view_logits in outputs["view_logits"]:
        consistency = consistency + F.mse_loss(torch.sigmoid(view_logits), fused_prob)
    consistency = consistency / max(len(outputs["view_logits"]), 1)
    return fused_loss + CFG.auxiliary_loss_weight * aux_loss + CFG.consistency_loss_weight * consistency
