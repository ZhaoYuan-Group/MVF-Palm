
import numpy as np


def centered_window(features, target_index, radius=15):
    if features.ndim != 2 or not 0 <= target_index < len(features):
        raise ValueError(f"Invalid target index {target_index} for features {features.shape}")
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    out = np.zeros((2 * radius + 1, features.shape[1]), dtype=np.float32)
    start = max(0, target_index - radius)
    end = min(len(features), target_index + radius + 1)
    dest = radius - (target_index - start)
    out[dest:dest + end - start] = features[start:end]
    if not np.isfinite(out).all():
        raise ValueError("Non-finite ESM2 features")
    return out
