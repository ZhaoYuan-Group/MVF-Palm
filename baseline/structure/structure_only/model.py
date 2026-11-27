import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, SAGEConv, global_max_pool, global_mean_pool
from torch_geometric.utils import softmax

from .config import CFG


def load_structure_encoder_state(
    encoder: nn.Module,
    state_dict: dict,
    checkpoint_path: str,
) -> None:
    
    expected_state = encoder.state_dict()
    shape_mismatches = []
    for key, value in state_dict.items():
        expected = expected_state.get(key)
        if expected is None or not hasattr(value, "shape"):
            continue
        if tuple(value.shape) != tuple(expected.shape):
            shape_mismatches.append(
                f"{key}: checkpoint={tuple(value.shape)}, model={tuple(expected.shape)}"
            )
    if shape_mismatches:
        preview = "; ".join(shape_mismatches[:3])
        raise ValueError(
            "Incompatible structure checkpoint: its encoder shapes do not match the "
            "current graph feature layout. The default structure input changed from "
            "the legacy 76-dimensional layout to 74 dimensions after removing the "
            "duplicated ECD/RSA pair. Also ensure target-anchor and encoder settings "
            "match. Retrain the structure model and then rerun the dependent "
            f"multiview stage. Checkpoint: {checkpoint_path}. "
            f"Shape mismatch: {preview}"
        )
    encoder.load_state_dict(state_dict, strict=True)


class GraphEncoder(nn.Module):
    def __init__(self, node_input_dim: int, edge_dim: int):
        super().__init__()

        def mlp(in_dim: int, out_dim: int):
            return nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.GELU(),
                nn.Dropout(CFG.dropout),
                nn.Linear(out_dim, out_dim),
            )

        hidden = CFG.graph_hidden_dim
        self.encoder_type = CFG.graph_encoder_type.lower()
        if self.encoder_type == "gine":
            self.conv1 = GINEConv(mlp(node_input_dim, hidden), edge_dim=edge_dim)
            self.conv2 = GINEConv(mlp(hidden, hidden), edge_dim=edge_dim)
            self.conv3 = GINEConv(mlp(hidden, hidden), edge_dim=edge_dim)
        elif self.encoder_type == "graphsage":
            self.conv1 = SAGEConv(node_input_dim, hidden)
            self.conv2 = SAGEConv(hidden, hidden)
            self.conv3 = SAGEConv(hidden, hidden)
        else:
            raise ValueError(f"Unsupported graph_encoder_type: {CFG.graph_encoder_type}")
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.norm3 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(CFG.dropout)
        self.pooling_type = CFG.pooling_type.lower()
        if self.pooling_type not in {"mean", "mean_max", "attention", "target"}:
            raise ValueError(f"Unsupported pooling_type for this baseline: {CFG.pooling_type}")
        pooled_dim = hidden * 2 if self.pooling_type == "mean_max" else hidden
        if self.pooling_type == "attention":
            self.attention_score = nn.Sequential(
                nn.Linear(hidden, hidden // 2),
                nn.GELU(),
                nn.Dropout(CFG.dropout),
                nn.Linear(hidden // 2, 1),
            )
        self.project = nn.Sequential(
            nn.Linear(pooled_dim, CFG.graph_emb_dim),
            nn.LayerNorm(CFG.graph_emb_dim),
            nn.GELU(),
            nn.Dropout(CFG.dropout),
        )

    def _conv(self, conv, x, edge_index, edge_attr):
        if self.encoder_type == "gine":
            return conv(x, edge_index, edge_attr)
        return conv(x, edge_index)

    @staticmethod
    def _target_pool(x: torch.Tensor, graph_batch: Batch, batch: torch.Tensor) -> torch.Tensor:
        num_graphs = int(graph_batch.num_graphs)
        fallback = global_mean_pool(x, batch, size=num_graphs)
        target_mask = getattr(graph_batch, "target_node_mask", None)
        if target_mask is None or target_mask.numel() != x.size(0):
            return fallback

        target_mask = target_mask.reshape(-1).to(device=x.device, dtype=torch.bool)
        target_weight = target_mask.to(dtype=x.dtype).unsqueeze(1)
        target_sum = x.new_zeros((num_graphs, x.size(1)))
        target_count = x.new_zeros((num_graphs, 1))
        target_sum.index_add_(0, batch, x * target_weight)
        target_count.index_add_(0, batch, target_weight)
        target_mean = target_sum / target_count.clamp_min(1.0)
        return torch.where(target_count > 0, target_mean, fallback)

    def forward(self, graph_batch: Batch) -> torch.Tensor:
        x, edge_index, edge_attr, batch = graph_batch.x, graph_batch.edge_index, graph_batch.edge_attr, graph_batch.batch
        x = self.dropout(F.gelu(self.norm1(self._conv(self.conv1, x, edge_index, edge_attr))))
        x = self.dropout(F.gelu(self.norm2(self._conv(self.conv2, x, edge_index, edge_attr))))
        x = self.dropout(F.gelu(self.norm3(self._conv(self.conv3, x, edge_index, edge_attr))))
        if self.pooling_type == "mean_max":
            pooled = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        elif self.pooling_type == "attention":
            score = self.attention_score(x).squeeze(-1)
            weight = softmax(score, batch).unsqueeze(-1)
            pooled = torch.zeros(
                int(batch.max().item()) + 1,
                x.size(1),
                dtype=x.dtype,
                device=x.device,
            )
            pooled.index_add_(0, batch, x * weight)
        elif self.pooling_type == "target":
            pooled = self._target_pool(x, graph_batch, batch)
        else:
            pooled = global_mean_pool(x, batch)
        return self.project(pooled)


class StructureOnlyPredictor(nn.Module):
    def __init__(self, graph_node_input_dim: int, edge_dim: int):
        super().__init__()
        self.graph_encoder = GraphEncoder(node_input_dim=graph_node_input_dim, edge_dim=edge_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(CFG.dropout),
            nn.Linear(CFG.graph_emb_dim, CFG.classifier_hidden_dim),
            nn.LayerNorm(CFG.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(CFG.dropout),
            nn.Linear(CFG.classifier_hidden_dim, 1),
        )

    def forward(self, graph_batch: Batch) -> torch.Tensor:
        graph_emb = self.graph_encoder(graph_batch)
        return self.classifier(graph_emb).squeeze(1)


class FocalLoss(nn.Module):
    def __init__(self, alpha: float, gamma: float, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        pt = torch.exp(-bce_loss)
        alpha_tensor = targets * self.alpha + (1 - targets) * (1 - self.alpha)
        focal = alpha_tensor * (1 - pt) ** self.gamma * bce_loss
        if self.reduction == "sum":
            return focal.sum()
        if self.reduction == "mean":
            return focal.mean()
        return focal
