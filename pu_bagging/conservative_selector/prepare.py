#!/usr/bin/env python3


from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common import MODULE_DIR, PROJECT_ROOT, atomic_csv, atomic_json, protein_group, resolve_dependency, site_key

sys.path.insert(0, str(PROJECT_ROOT))
from features.rsa_features import RSA_VERSION, read_dssp_rsa, require_rsa


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {aa: index for index, aa in enumerate(AA_ORDER)}
PROPERTIES = {
    "hydrophobic": set("AILMFWVY"),
    "positive": set("KRH"),
    "negative": set("DE"),
    "polar": set("STNQCY"),
    "aromatic": set("FWYH"),
}
SS_ORDER = "HBEGITS-"


def sequence_features(fragments: pd.Series, window_size: int) -> tuple[np.ndarray, list[str]]:
    if window_size != 31:
        raise ValueError("This selector is intentionally fixed to local31; set --window-size 31")
    feature_names: list[str] = []
    for position in range(window_size):
        offset = position - window_size // 2
        feature_names.extend(f"onehot_{offset:+d}_{aa}" for aa in AA_ORDER)
    for position in range(window_size):
        offset = position - window_size // 2
        feature_names.extend(f"property_{offset:+d}_{name}" for name in PROPERTIES)
    feature_names.extend(f"aac_{aa}" for aa in AA_ORDER)
    feature_names.extend(["padding_fraction", "unknown_fraction"])

    matrix = np.zeros((len(fragments), len(feature_names)), dtype=np.float32)
    onehot_width = window_size * len(AA_ORDER)
    property_width = window_size * len(PROPERTIES)
    property_items = list(PROPERTIES.items())
    for row_index, raw in enumerate(fragments.astype(str)):
        fragment = raw.upper()
        if len(fragment) != window_size:
            raise ValueError(f"Expected local31 but found fragment length {len(fragment)}: {raw!r}")
        unknown = 0
        for position, aa in enumerate(fragment):
            aa_index = AA_INDEX.get(aa)
            if aa_index is not None:
                matrix[row_index, position * len(AA_ORDER) + aa_index] = 1.0
            elif aa not in {"-", "X"}:
                unknown += 1
            property_start = onehot_width + position * len(PROPERTIES)
            for property_index, (_, residues) in enumerate(property_items):
                matrix[row_index, property_start + property_index] = float(aa in residues)
        composition_start = onehot_width + property_width
        valid = [aa for aa in fragment if aa in AA_INDEX]
        denominator = max(len(valid), 1)
        for aa, aa_index in AA_INDEX.items():
            matrix[row_index, composition_start + aa_index] = valid.count(aa) / denominator
        matrix[row_index, -2] = fragment.count("-") / window_size
        matrix[row_index, -1] = (fragment.count("X") + unknown) / window_size
    return matrix, feature_names


def _numeric_summary(values: pd.Series) -> list[float]:
    array = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(array):
        return [0.0] * 8
    return [
        float(np.mean(array)), float(np.std(array)), float(np.min(array)),
        float(np.quantile(array, 0.25)), float(np.median(array)),
        float(np.quantile(array, 0.75)), float(np.max(array)), float(np.sum(array)),
    ]


STRUCTURE_FEATURE_NAMES = [
    "feature_file_present", "atom_rows", "unique_residues",
    *[f"density_{name}" for name in ("mean", "std", "min", "q25", "median", "q75", "max", "sum")],
    *[f"rsa_{name}" for name in ("mean", "std", "min", "q25", "median", "q75", "max", "sum")],
    *[f"hbond_type_{kind}_fraction" for kind in range(4)],
    "same_chain_fraction", "target_residue_fraction",
    "within_1_fraction", "within_2_fraction", "within_4_fraction", "within_8_fraction",
    "dssp_present", *[f"target_ss_{state}" for state in SS_ORDER], "target_dssp_rsa",
]


def _find_dssp(dssp_dir: Path, protein_id: str) -> Path | None:
    base = protein_id.split("-", 1)[0]
    for stem in (protein_id, base):
        for suffix in (".dssp", ".mkdssp", ".txt", ".tsv", ".csv"):
            candidate = dssp_dir / f"{stem}{suffix}"
            if candidate.exists():
                return candidate
    matches = sorted(dssp_dir.glob(f"{protein_id}*")) or sorted(dssp_dir.glob(f"{base}*"))
    return matches[0] if matches else None


def _read_dssp(path: Path | None) -> dict[tuple[str, int], tuple[str, float]]:
    frame = read_dssp_rsa(path)
    return {(str(row.chain), int(row.resnum)): (row.ss if row.ss in SS_ORDER else "-", float(row.rsa))
            for row in frame.itertuples(index=False)}


def _feature_path(feature_dir: Path, protein_id: str, chain: str, site: int) -> Path:
    return feature_dir / f"hbond_sidechain_{protein_id}_{chain}_{int(site)}.csv"


def _one_structure_feature(
    row: tuple[str, str, int], feature_dir: Path, dssp_records: dict[str, dict]
) -> tuple[list[float], bool, str]:
    protein_id, chain, site = row
    path = _feature_path(feature_dir, protein_id, chain, site)
    zeros = [0.0] * len(STRUCTURE_FEATURE_NAMES)
    dssp = dssp_records.get(protein_id, {})
    dssp_target_present = (chain, site) in dssp
    ss, target_rsa = dssp.get((chain, site), ("-", 0.0))
    dssp_tail = [float(dssp_target_present)] + [float(ss == state) for state in SS_ORDER] + [float(target_rsa)]
    if not path.exists():
        zeros[-len(dssp_tail):] = dssp_tail
        return zeros, False, str(path)
    try:
        table = pd.read_csv(path)
    except Exception:
        zeros[-len(dssp_tail):] = dssp_tail
        return zeros, False, str(path)
    columns = {str(item).strip().lower() for item in table.columns}
    if "rsa" not in columns and columns.intersection({"acc", "asa", "accessibility"}):
        raise ValueError(f"Legacy ACC features require conversion to RSA: {path}")
    required = {"density", "rsa", "hbond_type"}
    if table.empty or not required.issubset({str(item).lower() for item in table.columns}):
        zeros[-len(dssp_tail):] = dssp_tail
        return zeros, False, str(path)
    try:
        table = require_rsa(table)
    except ValueError:
        return zeros, False, str(path)
    lower = {str(column).lower(): column for column in table.columns}
    density_numeric = pd.to_numeric(table[lower["density"]], errors="coerce")
    rsa_numeric = pd.to_numeric(table[lower["rsa"]], errors="coerce")
    resnum = pd.to_numeric(table[lower["resnum"]], errors="coerce") if "resnum" in lower else pd.Series(np.nan, index=table.index)
    distance = (resnum - int(site)).abs()
    hbond = pd.to_numeric(table[lower["hbond_type"]], errors="coerce")
    chain_values = table[lower["chain"]].astype(str) if "chain" in lower else pd.Series(chain, index=table.index)
    values = [
        1.0, float(len(table)), float(resnum.dropna().nunique()),
        *_numeric_summary(density_numeric),
        *_numeric_summary(rsa_numeric),
        *[float((hbond == kind).mean()) for kind in range(4)],
        float((chain_values == str(chain)).mean()),
        float((resnum == int(site)).mean()),
        *[float((distance <= radius).mean()) for radius in (1, 2, 4, 8)],
        *dssp_tail,
    ]
    target_anchor_present = bool(((resnum == int(site)) & (chain_values == str(chain))).any())
    valid = (
        len(values) == len(STRUCTURE_FEATURE_NAMES)
        and np.isfinite(values).all()
        and density_numeric.notna().any()
        and float(rsa_numeric.notna().mean()) >= 0.5
        and target_anchor_present
        and dssp_target_present
    )
    return values if valid else zeros, bool(valid), str(path)


def apply_cluster_table(frame: pd.DataFrame, cluster_table: Path | None) -> tuple[pd.DataFrame, str]:
    frame = frame.copy()
    frame["protein_group"] = protein_group(frame["ID"])
    frame["split_group"] = frame["protein_group"]
    if cluster_table is None:
        return frame, "base_accession"
    mapping = pd.read_csv(cluster_table)
    lowered = {str(column).lower(): column for column in mapping.columns}
    protein_col = next((lowered[key] for key in ("id", "protein_id", "protein", "member") if key in lowered), None)
    cluster_col = next((lowered[key] for key in ("cluster_id", "cluster", "representative") if key in lowered), None)
    if protein_col is None or cluster_col is None:
        raise ValueError("Cluster table needs protein ID and cluster ID columns")
    lookup = dict(zip(mapping[protein_col].astype(str), mapping[cluster_col].astype(str)))
    mapped = frame["ID"].astype(str).map(lookup)
    mapped_base = frame["protein_group"].map(lookup)
    frame["split_group"] = mapped.fillna(mapped_base).fillna(frame["protein_group"])
    return frame, "homology_cluster_with_base_accession_fallback"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive-sites", type=Path, required=True)
    parser.add_argument("--pdb-dir", type=Path, required=True)
    parser.add_argument("--dssp-dir", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True,
                        help="Directory containing hbond_sidechain_*.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cluster-table", type=Path)
    parser.add_argument("--window-size", type=int, default=31)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    return parser


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = build_parser().parse_args()
    output = args.output_dir.resolve()
    ready = output / "_READY.json"
    required = [args.positive_sites, args.pdb_dir, args.dssp_dir, args.feature_dir]
    if args.cluster_table:
        required.append(args.cluster_table)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Required preparation paths are missing:\n- " + "\n- ".join(missing))
    desired_inputs = {
        "accessibility_version": RSA_VERSION,
        "positive_sites": str(args.positive_sites.resolve()),
        "pdb_dir": str(args.pdb_dir.resolve()),
        "dssp_dir": str(args.dssp_dir.resolve()),
        "feature_dir": str(args.feature_dir.resolve()),
        "cluster_table": str(args.cluster_table.resolve()) if args.cluster_table else None,
        "window_size": args.window_size,
    }
    if ready.exists() and not args.force:
        previous = json.loads(ready.read_text(encoding="utf-8"))
        if all(previous.get(key) == value for key, value in desired_inputs.items()):
            print(f"[PREPARE] cache already ready: {ready}", flush=True)
            return
        print("[PREPARE] input configuration changed; rebuilding cache", flush=True)
    if ready.exists():
        ready.unlink()

    positive_module = resolve_dependency("positive_only_pipeline")
    if str(positive_module.parent) not in sys.path:
        sys.path.insert(0, str(positive_module.parent))
    from positive_only_pipeline.prepare_data import prepare_dataset

    dataset_dir = output / "dataset"
    summary = prepare_dataset(
        args.positive_sites, args.pdb_dir, dataset_dir,
        window_size=args.window_size, chain_scope="all",
    )
    frame = pd.read_csv(dataset_dir / "all_cys_sites.csv")
    frame["Chain"] = frame["Chain"].fillna("").astype(str)
    frame["site_key"] = site_key(frame)
    frame, split_mode = apply_cluster_table(frame, args.cluster_table)
    if frame["site_key"].duplicated().any():
        raise RuntimeError("Duplicate site keys found after preparation")

    print(f"[PREPARE] extracting local31 sequence features for {len(frame)} sites", flush=True)
    sequence_matrix, sequence_names = sequence_features(frame["Fragment"], args.window_size)

    print(f"[PREPARE] aggregating shallow structure features with {args.workers} workers", flush=True)
    dssp_records: dict[str, dict] = {}
    for protein_id in frame["ID"].astype(str).unique():
        dssp_records[protein_id] = _read_dssp(_find_dssp(args.dssp_dir, protein_id))
    rows = [(str(row.ID), str(row.Chain), int(row.Site)) for row in frame.itertuples(index=False)]
    worker = lambda row: _one_structure_feature(row, args.feature_dir, dssp_records)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        extracted = list(executor.map(worker, rows))
    structure_matrix = np.asarray([item[0] for item in extracted], dtype=np.float32)
    frame["structure_quality"] = [int(item[1]) for item in extracted]
    frame["structure_feature_path"] = [item[2] for item in extracted]

    output.mkdir(parents=True, exist_ok=True)
    atomic_csv(output / "site_table.csv", frame)
    feature_path = output / "features.npz"
    feature_temporary = output / f"features.tmp.{os.getpid()}.npz"
    np.savez_compressed(
        feature_temporary, sequence=sequence_matrix, structure=structure_matrix,
        sequence_names=np.asarray(sequence_names), structure_names=np.asarray(STRUCTURE_FEATURE_NAMES),
    )
    feature_temporary.replace(feature_path)
    manifest = {
        "schema_version": 1,
        "selector": "disjoint_local31_sequence_plus_shallow_structure",
        **desired_inputs,
        "split_mode": split_mode,
        "num_sites": int(len(frame)),
        "num_positive": int((frame["Label"] == 1).sum()),
        "num_unlabeled": int((frame["Label"] == 0).sum()),
        "num_split_groups": int(frame["split_group"].nunique()),
        "structure_quality_pass": int(frame["structure_quality"].sum()),
        "structure_quality_fail": int((frame["structure_quality"] == 0).sum()),
        "sequence_feature_count": len(sequence_names),
        "structure_feature_count": len(STRUCTURE_FEATURE_NAMES),
        "site_table_sha256": _sha256(output / "site_table.csv"),
        "features_sha256": _sha256(feature_path),
        "source_dataset_summary": summary,
    }
    atomic_json(output / "manifest.json", manifest)
    atomic_json(ready, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
