from dataclasses import dataclass

import torch

from sequence.sequence_baseline.config import CFG as SEQ_CFG
from structure.structure_only.config import CFG as STRUCT_CFG


@dataclass
class Config:
    

    seed: int = SEQ_CFG.seed
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size: int = min(SEQ_CFG.batch_size, STRUCT_CFG.batch_size)
    num_workers: int = max(SEQ_CFG.num_workers, STRUCT_CFG.num_workers)
    use_amp: bool = bool(SEQ_CFG.use_amp or STRUCT_CFG.use_amp)

    epochs: int = max(SEQ_CFG.epochs, STRUCT_CFG.epochs)
    patience: int = 8
    clip_norm: float = min(SEQ_CFG.clip_norm, STRUCT_CFG.clip_norm)

    seq_lr: float = SEQ_CFG.lr
    struct_lr: float = STRUCT_CFG.lr
    fusion_lr: float = 1e-4
    weight_decay: float = max(SEQ_CFG.weight_decay, STRUCT_CFG.weight_decay)

    fusion_dim: int = 128
    fusion_hidden_dim: int = 128
    fusion_dropout: float = 0.35
    fusion_mode: str = "adaptive"
    residual_gate_init_bias: float = -2.0
    adaptive_gamma: float = 1e-2
    adaptive_update_momentum: float = 0.75
    auxiliary_loss_weight: float = 0.25
    consistency_loss_weight: float = 0.05
    label_smooth_eps: float = max(SEQ_CFG.label_smooth_eps, STRUCT_CFG.label_smooth_eps)

    loss_type: str = "focal"
    sampler_type: str = "weighted"
    use_focal: bool = bool(SEQ_CFG.use_focal and STRUCT_CFG.use_focal)
    focal_alpha: float = SEQ_CFG.focal_alpha
    focal_gamma: float = SEQ_CFG.focal_gamma
    use_class_weight: bool = bool(SEQ_CFG.use_class_weight or STRUCT_CFG.use_class_weight)


CFG = Config()
