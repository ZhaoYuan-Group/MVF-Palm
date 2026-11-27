#!/usr/bin/env python3


from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    module = Path(__file__).resolve().parent
    rng = np.random.default_rng(19)
    rows = []
    for protein in range(30):
        for site_index in range(4):
            label = int(site_index == 0)
            rows.append({
                "ID": f"P{protein:03d}", "Chain": "A", "Site": 10 + site_index,
                "Fragment": "A" * 15 + "C" + "A" * 15,
                "Chain-Site": f"A:{10 + site_index}", "Label": label,
                "site_key": f"P{protein:03d}|A|{10 + site_index}",
                "protein_group": f"P{protein:03d}", "split_group": f"P{protein:03d}",
                "structure_quality": 0 if (protein == 0 and site_index == 3) else 1,
                "structure_feature_path": "synthetic",
            })
    frame = pd.DataFrame(rows)
    labels = frame["Label"].to_numpy()
    sequence = rng.normal(size=(len(frame), 24)).astype(np.float32)
    structure = rng.normal(size=(len(frame), 12)).astype(np.float32)
    sequence[:, 0] += labels * 2.5
    structure[:, 0] += labels * 2.0

    with tempfile.TemporaryDirectory(prefix="conservative_selector_test_") as temporary:
        root = Path(temporary)
        cache, output = root / "cache", root / "results"
        cache.mkdir()
        frame.to_csv(cache / "site_table.csv", index=False)
        np.savez_compressed(cache / "features.npz", sequence=sequence, structure=structure)
        (cache / "_READY.json").write_text(json.dumps({"accessibility_version": "rsa_tien2013_clipped_v1"}), encoding="utf-8")
        shared = [
            "--cache-dir", str(cache), "--output-dir", str(output),
            "--n-splits", "3", "--selection-mask-rate", "0.20",
            "--selection-seeds", "11", "--audit-mask-rates", "0.20",
            "--audit-seeds", "21", "--selection-bags", "2", "--final-bags", "2",
            "--bootstrap-repeats", "20", "--min-u-yield", "0",
            "--alpha", "0.20", "--core-alpha", "0.10", "--min-frequency", "0.50",
            "--quota-counts", "20,30,40",
            "--selection-primary-quota", "20",
            "--max-quota-contamination", "0.50", "--max-quota-wilson-upper", "0.80",
        ]
        environment = os.environ.copy()
        environment.pop("RANK", None)
        environment.pop("WORLD_SIZE", None)
        for stage in ("select", "audit", "real"):
            subprocess.run(
                [sys.executable, str(module / "main.py"), "--stage", stage, *shared],
                check=True, cwd=module, env=environment,
            )
        required = [
            output / "locked_models.json", output / "audit_summary.csv",
            output / "real_u_predictions.csv", output / "selected_data" / "nega_core.csv",
            output / "quota_audit_summary.csv", output / "selected_data" / "nega_ranked_20.csv",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise RuntimeError(f"Synthetic run did not create: {missing}")
        real = pd.read_csv(output / "real_u_predictions.csv")
        if len(real) != int((frame["Label"] == 0).sum()) or real["site_key"].duplicated().any():
            raise RuntimeError("Synthetic OOF output has missing or duplicated U sites")
        if int(real["selected_quota_20"].sum()) != 20:
            raise RuntimeError("Synthetic quota ranking did not select exactly 20 U sites")
        locked = json.loads((output / "locked_models.json").read_text(encoding="utf-8"))
        if locked.get("selection_primary_quota") != 20:
            raise RuntimeError("S1 selection did not lock the requested primary quota")
        quota_audit = pd.read_csv(output / "quota_audit_summary.csv")
        expected_columns = {
            "hidden_positive_selected_fraction_of_all_hidden",
            "hidden_positive_removal_recall",
        }
        if not expected_columns.issubset(quota_audit.columns):
            raise RuntimeError("Quota audit is missing corrected hidden-positive recall columns")
        print("SELF TEST PASSED", {"real_U": len(real), "RN_core": int((real.category == "RN-core").sum())})


if __name__ == "__main__":
    main()
