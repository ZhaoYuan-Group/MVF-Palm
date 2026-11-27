from dataclasses import dataclass

import torch


@dataclass
class Config:
    esm_cache_version: str = "seq_baseline_v1"
    esm_model: str = "facebook/esm2_t36_3B_UR50D"
    seed: int = 42 
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    max_len: int = 31
    esm_batch_size: int = 8
    batch_size: int = 32
    num_workers: int = 0
    use_amp: bool = False

    epochs: int = 50
    lr: float = 8e-5
    weight_decay: float = 5e-4
    patience: int = 5
    clip_norm: float = 1.0
    
    
    esm_reduced_dim: int = 256  
    conv_filters: int = 128
    lstm_hidden_dim: int = 64  
    classifier_hidden_dim: int = 128
    dropout: float = 0.55  
    spatial_dropout: float = 0.25

    gauss_std: float = 0.01
    drop_prob: float = 0.06
    max_crop_frac: float = 0.08
    label_smooth_eps: float = 0.03

    use_focal: bool = True
    focal_alpha: float = 0.75
    focal_gamma: float = 1.5
    use_class_weight: bool = True


CFG = Config()
