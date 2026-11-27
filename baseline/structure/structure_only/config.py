from dataclasses import dataclass

import torch


@dataclass
class Config:
    graph_cache_version: str = "structure_only_v4_raw_ecd_rsa_train_fold_scaler"
    seed: int = 42
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size: int = 32
    num_workers: int = 0
    use_amp: bool = False

    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 5e-4
    patience: int = 5
    clip_norm: float = 1.0

    graph_dist_threshold: float = 8.0
    min_sample_plddt: float = 0.0
    graph_encoder_type: str = "gine"
    pooling_type: str = "mean"
    graph_hidden_dim: int = 128
    graph_emb_dim: int = 128
    classifier_hidden_dim: int = 128
    dropout: float = 0.35

    label_smooth_eps: float = 0.03
    use_focal: bool = True
    focal_alpha: float = 0.75
    focal_gamma: float = 1.5
    use_class_weight: bool = True

    normalize_graph_node_features: bool = True
    edge_seq_dist_log1p: bool = True
    use_dssp_features: bool = True
    use_target_anchor_features: bool = True

    @property
    def min_protein_plddt(self) -> float:
        return self.min_sample_plddt

    @min_protein_plddt.setter
    def min_protein_plddt(self, value: float) -> None:
        self.min_sample_plddt = value


CFG = Config()
