from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


MODULE_DIR = Path(__file__).resolve().parent
PU_DIR = MODULE_DIR.parent
SOURCE_ROOT = PU_DIR.parent
PROJECT_ROOT = SOURCE_ROOT
EXPERIMENT_ROOT = PU_DIR / "_vendor"


def resolve_dependency(name: str) -> Path:
    candidate = EXPERIMENT_ROOT / name
    if candidate.is_dir():
        return candidate.resolve()
    raise FileNotFoundError(f"Bundled dependency missing: {candidate}")


def site_key(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["ID"].astype(str)
        + "|"
        + frame["Chain"].fillna("").astype(str)
        + "|"
        + frame["Site"].astype(int).astype(str)
    )


def protein_group(ids: pd.Series) -> pd.Series:
    
    return ids.astype(str).str.split("-", n=1).str[0]


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def parse_int_list(raw: str) -> list[int]:
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def parse_float_list(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def stable_seed(*parts: object) -> int:
    token = "|".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(token).hexdigest()[:8], 16) % (2**31 - 1)


def wait_for(paths: Iterable[Path], timeout_seconds: int, label: str) -> None:
    paths = list(paths)
    started = time.time()
    last_report = 0.0
    while True:
        missing = [path for path in paths if not path.exists()]
        if not missing:
            return
        elapsed = time.time() - started
        if elapsed > timeout_seconds:
            raise TimeoutError(
                f"Timed out waiting for {label}; missing {len(missing)}/{len(paths)}: "
                f"{[str(path) for path in missing[:5]]}"
            )
        if elapsed - last_report >= 30:
            print(
                f"[COORDINATION] waiting for {len(missing)}/{len(paths)} {label}; "
                f"examples={[str(path) for path in missing[:3]]}",
                flush=True,
            )
            last_report = elapsed
        time.sleep(2)


def wilson_upper(errors: int, total: int, z: float = 1.959963984540054) -> float:
    if total <= 0:
        return float("nan")
    p = errors / total
    denominator = 1.0 + z * z / total
    centre = p + z * z / (2.0 * total)
    radius = z * np.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    return float((centre + radius) / denominator)


def grouped_bootstrap_upper(
    frame: pd.DataFrame,
    outcome_col: str,
    group_col: str = "protein_group",
    repeats: int = 1000,
    seed: int = 731,
) -> float:
    
    if frame.empty:
        return float("nan")
    grouped = [group[outcome_col].to_numpy(dtype=float) for _, group in frame.groupby(group_col)]
    if not grouped:
        return float("nan")
    rng = np.random.default_rng(seed)
    estimates = np.empty(repeats, dtype=float)
    for index in range(repeats):
        sampled = rng.integers(0, len(grouped), size=len(grouped))
        values = np.concatenate([grouped[item] for item in sampled])
        estimates[index] = values.mean() if len(values) else np.nan
    return float(np.nanquantile(estimates, 0.95))


def jaccard(sets: list[set[str]]) -> float:
    values: list[float] = []
    for left in range(len(sets)):
        for right in range(left + 1, len(sets)):
            union = sets[left] | sets[right]
            values.append(1.0 if not union else len(sets[left] & sets[right]) / len(union))
    return float(np.mean(values)) if values else 1.0
