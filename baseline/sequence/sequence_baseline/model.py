import torch
import torch.nn as nn

from .config import CFG


class SequenceCNNLSTMPredictor(nn.Module):
    

    def __init__(self, seq_input_dim: int):
        super().__init__()
        self.esm_reduce = nn.Sequential(
            nn.Linear(seq_input_dim, CFG.esm_reduced_dim),
            nn.LayerNorm(CFG.esm_reduced_dim),
            nn.GELU(),
            nn.Dropout(CFG.dropout),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(CFG.esm_reduced_dim, CFG.conv_filters, kernel_size=5, padding=2),
            nn.BatchNorm1d(CFG.conv_filters),
            nn.GELU(),
            nn.Dropout(CFG.spatial_dropout),
            nn.Conv1d(CFG.conv_filters, CFG.conv_filters, kernel_size=3, padding=1),
            nn.BatchNorm1d(CFG.conv_filters),
            nn.GELU(),
            nn.Dropout(CFG.dropout),
        )
        self.lstm = nn.LSTM(
            input_size=CFG.conv_filters,
            hidden_size=CFG.lstm_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        lstm_dim = 2 * CFG.lstm_hidden_dim
        self.attention = nn.Sequential(
            nn.Linear(lstm_dim, CFG.classifier_hidden_dim),
            nn.Tanh(),
            nn.Linear(CFG.classifier_hidden_dim, 1),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(CFG.dropout),
            nn.Linear(lstm_dim, CFG.classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(CFG.dropout),
            nn.Linear(CFG.classifier_hidden_dim, 1),
        )

    def encode(self, seq_x: torch.Tensor) -> torch.Tensor:
        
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
        pooled = torch.sum(lstm_out * weights, dim=1)
        return pooled

    def forward(self, seq_x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(seq_x)).squeeze(1)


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
