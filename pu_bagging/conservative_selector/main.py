#!/usr/bin/env python3


from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import (
    atomic_csv,
    atomic_json,
    grouped_bootstrap_upper,
    jaccard,
    parse_float_list,
    parse_int_list,
    stable_seed,
    wait_for,
    wilson_upper,
)
from models import (
    COMPLEXITY_RANK,
    MODEL_FAMILY,
    SEQUENCE_MODELS,
    bagging_pu_scores,
    positive_conformal,
    selection_frequency,
)


STRUCTURE_MODEL = "structure_extra_trees"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["select", "audit", "real"], required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=20260727)
    parser.add_argument("--selection-mask-rate", type=float, default=0.30)
    parser.add_argument("--selection-seeds", default="1201,1202,1203,1204,1205")
    parser.add_argument("--audit-mask-rates", default="0.10,0.20,0.30,0.50")
    parser.add_argument("--audit-seeds", default="4101,4102,4103,4104,4105")
    parser.add_argument("--selection-bags", type=int, default=10)
    parser.add_argument("--final-bags", type=int, default=20)
    parser.add_argument("--unlabeled-ratio", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--core-alpha", type=float, default=0.025,
                        help="Stricter P-conformal threshold for RN-core")
    parser.add_argument("--min-frequency", type=float, default=0.80)
    parser.add_argument("--min-u-yield", type=float, default=0.01,
                        help="Legacy strict-RN yield diagnostic; not used to rank v3 S1 models")
    parser.add_argument("--quota-counts", default="2000,2500,3000",
                        help="Nested low-risk U candidate set sizes")
    parser.add_argument("--selection-primary-quota", type=int,
                        help="Fixed RN count used to select S1 models; defaults to the smallest quota-count")
    parser.add_argument("--max-quota-contamination", type=float, default=0.03,
                        help="Pre-registered maximum hidden-P fraction in any quota audit scenario")
    parser.add_argument("--max-quota-wilson-upper", type=float, default=0.04,
                        help="Pre-registered maximum Wilson 95%% upper bound for quota contamination")
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    parser.add_argument("--coordination-timeout", type=int, default=86400)
    return parser


def configuration(args: argparse.Namespace) -> dict:
    ready_path = args.cache_dir.resolve() / "_READY.json"
    cache_fingerprint = (
        hashlib.sha256(ready_path.read_bytes()).hexdigest()[:16]
        if ready_path.exists() else "missing"
    )
    quota_counts = parse_int_list(args.quota_counts)
    selection_primary_quota = args.selection_primary_quota or min(quota_counts)
    return {
        "schema_version": 3,
        "n_splits": args.n_splits,
        "split_seed": args.split_seed,
        "selection_mask_rate": args.selection_mask_rate,
        "selection_seeds": parse_int_list(args.selection_seeds),
        "audit_mask_rates": parse_float_list(args.audit_mask_rates),
        "audit_seeds": parse_int_list(args.audit_seeds),
        "selection_bags": args.selection_bags,
        "final_bags": args.final_bags,
        "unlabeled_ratio": args.unlabeled_ratio,
        "alpha": args.alpha,
        "core_alpha": args.core_alpha,
        "min_frequency": args.min_frequency,
        "min_u_yield": args.min_u_yield,
        "quota_counts": quota_counts,
        "selection_primary_quota": selection_primary_quota,
        "max_quota_contamination": args.max_quota_contamination,
        "max_quota_wilson_upper": args.max_quota_wilson_upper,
        "candidate_models": list(SEQUENCE_MODELS),
        "structure_model": STRUCTURE_MODEL,
        "feature_policy": "S1=local31_handcrafted_only;S2=shallow_structure_rsa_tien2013;no_ESM_no_GNN_no_KNN",
        "cache_fingerprint": cache_fingerprint,
    }


def run_token(config: dict) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def load_data(cache_dir: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    ready = cache_dir / "_READY.json"
    if not ready.exists():
        raise FileNotFoundError(f"Preparation cache is not ready: {ready}")
    if json.loads(ready.read_text(encoding="utf-8")).get("accessibility_version") != "rsa_tien2013_clipped_v1":
        raise ValueError("RSA cache required: rerun prepare into a new cache directory")
    frame = pd.read_csv(cache_dir / "site_table.csv")
    arrays = np.load(cache_dir / "features.npz", allow_pickle=False)
    sequence = arrays["sequence"].astype(np.float32)
    structure = arrays["structure"].astype(np.float32)
    if len(frame) != len(sequence) or len(frame) != len(structure):
        raise RuntimeError("Feature arrays and site table have inconsistent row counts")
    required = {"site_key", "Label", "protein_group", "split_group", "structure_quality"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prepared site table is missing columns: {sorted(missing)}")
    return frame, sequence, structure


def folds(frame: pd.DataFrame, n_splits: int, split_seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    y = frame["Label"].to_numpy(dtype=np.int8)
    groups = frame["split_group"].astype(str).to_numpy()
    output = list(splitter.split(np.zeros(len(frame)), y, groups))
    for fold_index, (train, query) in enumerate(output, 1):
        overlap = set(groups[train]) & set(groups[query])
        if overlap:
            raise RuntimeError(f"Split leakage in fold {fold_index}: {list(overlap)[:3]}")
        if y[query].sum() < 3:
            raise RuntimeError(f"Fold {fold_index} has fewer than three positive sites")
    return output


def masked_positive_keys(frame: pd.DataFrame, rate: float, seed: int) -> set[str]:
    positive = frame.loc[frame["Label"] == 1, "site_key"].astype(str).sort_values().to_numpy()
    count = max(1, int(round(len(positive) * rate)))
    count = min(count, len(positive) - 1)
    rng = np.random.default_rng(seed)
    return set(rng.choice(positive, size=count, replace=False).tolist())


def predict_model(
    model_name: str,
    features: np.ndarray,
    frame: pd.DataFrame,
    train_index: np.ndarray,
    query_index: np.ndarray,
    hidden_keys: set[str],
    bags: int,
    args: argparse.Namespace,
    scenario_seed: int,
) -> pd.DataFrame:
    if model_name == STRUCTURE_MODEL:
        usable = frame.iloc[train_index]["structure_quality"].to_numpy(dtype=np.int8) == 1
        train_index = train_index[usable]
    train_frame = frame.iloc[train_index]
    query_frame = frame.iloc[query_index]
    observed = train_frame["Label"].to_numpy(dtype=np.int8).copy()
    observed[train_frame["site_key"].astype(str).isin(hidden_keys).to_numpy()] = 0
    scores = bagging_pu_scores(
        model_name,
        features[train_index],
        observed,
        features[query_index],
        bags=bags,
        unlabeled_ratio=args.unlabeled_ratio,
        seed=stable_seed("bagging", model_name, scenario_seed, int(query_index[0])),
    )
    query_hidden = query_frame["site_key"].astype(str).isin(hidden_keys).to_numpy()
    known_positive = (query_frame["Label"].to_numpy(dtype=np.int8) == 1) & ~query_hidden
    if model_name == STRUCTURE_MODEL:
        known_positive &= query_frame["structure_quality"].to_numpy(dtype=np.int8) == 1
    p_positive, bag_p = positive_conformal(scores, known_positive)
    status = np.where(
        query_frame["Label"].to_numpy(dtype=np.int8) == 0,
        "true_U",
        np.where(query_hidden, "hidden_P", "known_P"),
    )
    return pd.DataFrame({
        "site_key": query_frame["site_key"].astype(str).to_numpy(),
        "ID": query_frame["ID"].astype(str).to_numpy(),
        "Chain": query_frame["Chain"].fillna("").astype(str).to_numpy(),
        "Site": query_frame["Site"].astype(int).to_numpy(),
        "Fragment": query_frame["Fragment"].astype(str).to_numpy(),
        "protein_group": query_frame["protein_group"].astype(str).to_numpy(),
        "true_label": query_frame["Label"].astype(int).to_numpy(),
        "status": status,
        "model": model_name,
        "score_mean": scores.mean,
        "score_std": scores.std,
        "p_positive": p_positive,
        "selection_frequency": selection_frequency(bag_p, args.alpha),
        "core_frequency": selection_frequency(bag_p, args.core_alpha),
        "structure_quality": query_frame["structure_quality"].astype(int).to_numpy(),
    })


def assigned_folds(all_folds: list, rank: int, world_size: int):
    for zero_index, indices in enumerate(all_folds):
        if zero_index % world_size == rank:
            yield zero_index + 1, indices


def run_selection_fold(
    fold_number: int,
    indices: tuple[np.ndarray, np.ndarray],
    frame: pd.DataFrame,
    sequence: np.ndarray,
    args: argparse.Namespace,
) -> pd.DataFrame:
    train_index, query_index = indices
    rows: list[pd.DataFrame] = []
    for seed in parse_int_list(args.selection_seeds):
        hidden = masked_positive_keys(frame, args.selection_mask_rate, seed)
        for model_name in SEQUENCE_MODELS:
            print(f"[SELECT] fold={fold_number} seed={seed} model={model_name}", flush=True)
            prediction = predict_model(
                model_name, sequence, frame, train_index, query_index, hidden,
                args.selection_bags, args, seed,
            )
            prediction["fold"] = fold_number
            prediction["mask_rate"] = args.selection_mask_rate
            prediction["mask_seed"] = seed
            rows.append(prediction)
    return pd.concat(rows, ignore_index=True)


def summarize_one_scenario(
    subset: pd.DataFrame,
    args: argparse.Namespace,
    seed: int,
) -> dict:
    selected = (
        (subset["p_positive"] <= args.alpha)
        & (subset["selection_frequency"] >= args.min_frequency)
    )
    hidden = subset["status"] == "hidden_P"
    unlabeled = subset["status"] == "true_U"
    hidden_table = subset.loc[hidden, ["protein_group"]].copy()
    hidden_table["selected_as_rn"] = selected[hidden].astype(int).to_numpy()
    errors = int(selected[hidden].sum())
    total = int(hidden.sum())
    leakage = errors / total if total else float("nan")
    return {
        "mask_seed": int(seed),
        "hidden_positive_total": total,
        "hidden_positive_selected_as_rn": errors,
        "hidden_positive_rn_fnr": leakage,
        "hidden_positive_removal_recall": 1.0 - leakage if total else float("nan"),
        "hidden_positive_wilson95_upper": wilson_upper(errors, total),
        "hidden_positive_protein_bootstrap95_upper": grouped_bootstrap_upper(
            hidden_table, "selected_as_rn", repeats=args.bootstrap_repeats,
            seed=stable_seed("bootstrap", seed),
        ),
        "u_total": int(unlabeled.sum()),
        "u_selected": int(selected[unlabeled].sum()),
        "u_yield_fraction": float(selected[unlabeled].mean()) if unlabeled.any() else 0.0,
        "mean_bag_frequency_selected": float(subset.loc[selected, "selection_frequency"].mean()) if selected.any() else 0.0,
    }


def primary_quota_selection(
    subset: pd.DataFrame,
    count: int,
    model_name: str,
    seed: int,
    args: argparse.Namespace,
) -> tuple[dict, set[str]]:
    
    eligible = (
        subset["status"].isin(["true_U", "hidden_P"])
        & (subset["structure_quality"].astype(int) == 1)
    )
    if int(eligible.sum()) < count:
        raise ValueError(
            f"Primary selection quota {count} exceeds eligible pool {int(eligible.sum())} "
            f"for model={model_name}, seed={seed}"
        )
    ordered = subset.loc[eligible].sort_values(
        ["p_positive", "selection_frequency", "site_key"],
        ascending=[True, False, True],
        kind="stable",
    )
    selected_index = ordered.index[:count]
    selected = pd.Series(False, index=subset.index)
    selected.loc[selected_index] = True
    hidden = (subset["status"] == "hidden_P") & eligible
    hidden_total = int(hidden.sum())
    hidden_selected = int((selected & hidden).sum())
    leakage = hidden_selected / hidden_total if hidden_total else float("nan")
    contamination = hidden_selected / count
    selected_table = subset.loc[selected, ["protein_group"]].copy()
    selected_table["is_hidden_positive"] = hidden[selected].astype(int).to_numpy()
    summary = {
        "primary_quota": int(count),
        "quota_selected_count": int(count),
        "quota_hidden_positive_total": hidden_total,
        "quota_hidden_positive_selected": hidden_selected,
        "quota_hidden_positive_selected_fraction_of_all_hidden": leakage,
        "quota_hidden_positive_removal_recall": 1.0 - leakage if hidden_total else float("nan"),
        "quota_selected_hidden_positive_fraction": contamination,
        "quota_selected_hidden_positive_wilson95_upper": wilson_upper(hidden_selected, count),
        "quota_selected_hidden_positive_protein_bootstrap95_upper": grouped_bootstrap_upper(
            selected_table,
            "is_hidden_positive",
            repeats=args.bootstrap_repeats,
            seed=stable_seed("selection_quota_bootstrap", model_name, seed, count),
        ),
    }
    return summary, set(subset.loc[selected, "site_key"].astype(str))


def aggregate_selection(files: list[Path], output_dir: Path, token: str, args: argparse.Namespace) -> None:
    predictions = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    primary_quota = args.selection_primary_quota or min(parse_int_list(args.quota_counts))
    summaries: list[dict] = []
    strict_stability_by_model: dict[str, float] = {}
    quota_stability_by_model: dict[str, float] = {}
    for model_name, model_table in predictions.groupby("model"):
        strict_selected_sets: list[set[str]] = []
        quota_selected_sets: list[set[str]] = []
        for seed, subset in model_table.groupby("mask_seed"):
            summary = summarize_one_scenario(subset, args, int(seed))
            quota_summary, quota_set = primary_quota_selection(
                subset, primary_quota, model_name, int(seed), args,
            )
            summary.update(quota_summary)
            summary["model"] = model_name
            summaries.append(summary)
            selected = (
                (subset["status"] == "true_U")
                & (subset["p_positive"] <= args.alpha)
                & (subset["selection_frequency"] >= args.min_frequency)
            )
            strict_selected_sets.append(set(subset.loc[selected, "site_key"].astype(str)))
            quota_selected_sets.append(quota_set)
        strict_stability_by_model[model_name] = jaccard(strict_selected_sets)
        quota_stability_by_model[model_name] = jaccard(quota_selected_sets)

    scenario_summary = pd.DataFrame(summaries)
    model_rows = []
    for model_name, table in scenario_summary.groupby("model"):
        strict_worst_safety = float(np.nanmax(np.maximum(
            table["hidden_positive_wilson95_upper"],
            table["hidden_positive_protein_bootstrap95_upper"],
        )))
        quota_worst_safety = float(np.nanmax(np.maximum(
            table["quota_selected_hidden_positive_wilson95_upper"],
            table["quota_selected_hidden_positive_protein_bootstrap95_upper"],
        )))
        minimum_yield = float(table["u_yield_fraction"].min())
        model_rows.append({
            "model": model_name,
            "model_family": MODEL_FAMILY[model_name],
            "primary_quota": int(primary_quota),
            "worst_hidden_positive_removal_recall_at_primary_quota": float(
                table["quota_hidden_positive_removal_recall"].min()
            ),
            "mean_hidden_positive_removal_recall_at_primary_quota": float(
                table["quota_hidden_positive_removal_recall"].mean()
            ),
            "worst_selected_hidden_positive_safety_upper_at_primary_quota": quota_worst_safety,
            "worst_selected_hidden_positive_fraction_at_primary_quota": float(
                table["quota_selected_hidden_positive_fraction"].max()
            ),
            "quota_selection_jaccard": quota_stability_by_model[model_name],
            "worst_hidden_positive_safety_upper": strict_worst_safety,
            "mean_hidden_positive_rn_fnr": float(table["hidden_positive_rn_fnr"].mean()),
            "minimum_u_yield_fraction": minimum_yield,
            "mean_u_yield_fraction": float(table["u_yield_fraction"].mean()),
            "strict_selection_jaccard": strict_stability_by_model[model_name],
            "primary_quota_eligible": bool((table["quota_selected_count"] == primary_quota).all()),
            "complexity_rank": COMPLEXITY_RANK[model_name],
        })
    model_summary = pd.DataFrame(model_rows)
    ranked = model_summary[model_summary["primary_quota_eligible"]].copy()
    if len(ranked) < 2:
        raise RuntimeError("At least two S1 models must be able to fill the primary quota")
    ranked = ranked.sort_values(
        [
            "worst_hidden_positive_removal_recall_at_primary_quota",
            "worst_selected_hidden_positive_safety_upper_at_primary_quota",
            "quota_selection_jaccard",
            "mean_hidden_positive_removal_recall_at_primary_quota",
            "complexity_rank",
        ],
        ascending=[False, True, False, False, True],
    ).reset_index(drop=True)
    if len(ranked) < 2:
        raise RuntimeError("At least two valid S1 models are required for winner/runner-up locking")
    winner = str(ranked.loc[0, "model"])
    winner_family = MODEL_FAMILY[winner]
    diverse_runner = ranked[ranked["model_family"] != winner_family]
    runner = str((diverse_runner.iloc[0] if not diverse_runner.empty else ranked.iloc[1])["model"])
    ranking = {str(row.model): index + 1 for index, row in ranked.iterrows()}
    model_summary["eligible_quota_recall_rank"] = model_summary["model"].map(ranking)
    model_summary["selected_role"] = np.select(
        [model_summary["model"] == winner, model_summary["model"] == runner],
        ["winner", "runner_up_veto"], default="not_selected",
    )
    locked = {
        "run_token": token,
        "winner": winner,
        "runner_up": runner,
        "structure_veto": STRUCTURE_MODEL,
        "alpha": args.alpha,
        "core_alpha": args.core_alpha,
        "min_frequency": args.min_frequency,
        "selection_primary_quota": int(primary_quota),
        "selection_metric": "hidden_positive_removal_recall_at_fixed_RN_quota",
        "ranking_rule": (
            "highest worst hidden-P removal recall at the primary quota; then lowest selected-set "
            "95% safety upper; then quota stability; then mean removal recall; then simplicity"
        ),
        "runner_rule": "best eligible model from a different algorithm family when available",
        "selection_data_role": "calibration_only; audit seeds are untouched",
    }
    atomic_csv(output_dir / "model_selection_scenarios.csv", scenario_summary)
    atomic_csv(
        output_dir / "model_selection_summary.csv",
        model_summary.sort_values(["eligible_quota_recall_rank", "model"], na_position="last"),
    )
    atomic_json(output_dir / "locked_models.json", locked)
    print(f"[LOCKED] winner={winner}; runner_up={runner}; structure_veto={STRUCTURE_MODEL}", flush=True)


def run_consensus_fold(
    stage: str,
    fold_number: int,
    indices: tuple[np.ndarray, np.ndarray],
    frame: pd.DataFrame,
    sequence: np.ndarray,
    structure: np.ndarray,
    locked: dict,
    args: argparse.Namespace,
) -> pd.DataFrame:
    train_index, query_index = indices
    if stage == "audit":
        scenarios = [
            (rate, seed, masked_positive_keys(frame, rate, seed))
            for rate in parse_float_list(args.audit_mask_rates)
            for seed in parse_int_list(args.audit_seeds)
        ]
    else:
        scenarios = [(0.0, 0, set())]
    model_specs = (
        (locked["winner"], sequence),
        (locked["runner_up"], sequence),
        (locked["structure_veto"], structure),
    )
    rows: list[pd.DataFrame] = []
    for rate, seed, hidden in scenarios:
        for model_name, features in model_specs:
            print(f"[{stage.upper()}] fold={fold_number} rate={rate:.2f} seed={seed} model={model_name}", flush=True)
            prediction = predict_model(
                model_name, features, frame, train_index, query_index, hidden,
                args.final_bags, args, stable_seed(stage, rate, seed),
            )
            prediction["fold"] = fold_number
            prediction["mask_rate"] = rate
            prediction["mask_seed"] = seed
            rows.append(prediction)
    return pd.concat(rows, ignore_index=True)


def wide_consensus(predictions: pd.DataFrame, locked: dict, args: argparse.Namespace) -> pd.DataFrame:
    predictions = predictions.copy()
    predictions["Chain"] = predictions["Chain"].fillna("").astype(str)
    index_columns = [
        "site_key", "ID", "Chain", "Site", "Fragment", "protein_group",
        "true_label", "status", "fold", "mask_rate", "mask_seed", "structure_quality",
    ]
    value_columns = ["score_mean", "score_std", "p_positive", "selection_frequency", "core_frequency"]
    wide = predictions.pivot(index=index_columns, columns="model", values=value_columns)
    wide.columns = [f"{metric}__{model}" for metric, model in wide.columns]
    wide = wide.reset_index()
    models = [locked["winner"], locked["runner_up"], locked["structure_veto"]]
    extended = np.ones(len(wide), dtype=bool)
    core = np.ones(len(wide), dtype=bool)
    for model in models:
        extended &= (
            (wide[f"p_positive__{model}"] <= args.alpha)
            & (wide[f"selection_frequency__{model}"] >= args.min_frequency)
        )
        core &= (
            (wide[f"p_positive__{model}"] <= args.core_alpha)
            & (wide[f"core_frequency__{model}"] >= args.min_frequency)
        )
    quality = wide["structure_quality"].astype(int).to_numpy() == 1
    wide["selected_rn_extended"] = (extended & quality).astype(int)
    wide["selected_rn_core"] = (core & quality).astype(int)
    return wide


def add_quota_ranking(frame: pd.DataFrame, locked: dict, args: argparse.Namespace) -> pd.DataFrame:
    
    frame = frame.copy()
    models = [locked["winner"], locked["runner_up"], locked["structure_veto"]]
    p_columns = [f"p_positive__{model}" for model in models]
    frequency_columns = [f"selection_frequency__{model}" for model in models]
    frame["ensemble_positive_risk"] = frame[p_columns].max(axis=1)
    frame["ensemble_mean_positive_risk"] = frame[p_columns].mean(axis=1)
    frame["ensemble_min_bag_frequency"] = frame[frequency_columns].min(axis=1)
    frame["quota_rank"] = np.nan
    eligible = (
        frame["status"].isin(["true_U", "hidden_P"])
        & (frame["structure_quality"].astype(int) == 1)
    )
    ordered = frame.loc[eligible].sort_values(
        ["ensemble_positive_risk", "ensemble_mean_positive_risk",
         "ensemble_min_bag_frequency", "site_key"],
        ascending=[True, True, False, True],
        kind="stable",
    )
    frame.loc[ordered.index, "quota_rank"] = np.arange(1, len(ordered) + 1)
    for count in parse_int_list(args.quota_counts):
        if count <= 0:
            raise ValueError("quota-counts must contain positive integers")
        frame[f"selected_quota_{count}"] = (frame["quota_rank"] <= count).astype(int)
    return frame


def aggregate_audit(files: list[Path], output_dir: Path, locked: dict, args: argparse.Namespace) -> None:
    predictions = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    wide = wide_consensus(predictions, locked, args)
    wide = pd.concat(
        [add_quota_ranking(subset, locked, args) for _, subset in wide.groupby(["mask_rate", "mask_seed"], sort=True)],
        ignore_index=True,
    )
    summaries = []
    for (rate, seed), subset in wide.groupby(["mask_rate", "mask_seed"]):
        hidden = subset["status"] == "hidden_P"
        unlabeled = subset["status"] == "true_U"
        for tier, column in (("core", "selected_rn_core"), ("extended", "selected_rn_extended")):
            hidden_table = subset.loc[hidden, ["protein_group", column]].rename(columns={column: "error"})
            errors = int(subset.loc[hidden, column].sum())
            total = int(hidden.sum())
            leakage = errors / total if total else float("nan")
            summaries.append({
                "mask_rate": float(rate), "mask_seed": int(seed), "tier": tier,
                "hidden_positive_total": total,
                "hidden_positive_selected_as_rn": errors,
                "hidden_positive_rn_fnr": leakage,
                "hidden_positive_removal_recall": 1.0 - leakage if total else float("nan"),
                "hidden_positive_wilson95_upper": wilson_upper(errors, total),
                "hidden_positive_protein_bootstrap95_upper": grouped_bootstrap_upper(
                    hidden_table, "error", repeats=args.bootstrap_repeats,
                    seed=stable_seed("audit_bootstrap", rate, seed, tier),
                ),
                "u_total": int(unlabeled.sum()),
                "u_selected": int(subset.loc[unlabeled, column].sum()),
                "u_yield_fraction": float(subset.loc[unlabeled, column].mean()) if unlabeled.any() else 0.0,
            })
    summary = pd.DataFrame(summaries)
    quota_summaries = []
    for (rate, seed), subset in wide.groupby(["mask_rate", "mask_seed"]):
        hidden = subset["status"] == "hidden_P"
        pool = subset["status"].isin(["true_U", "hidden_P"])
        quality = subset["structure_quality"].astype(int) == 1
        eligible_hidden = hidden & quality
        eligible_pool = pool & quality
        background_hidden_fraction = float(eligible_hidden.sum() / eligible_pool.sum())
        for count in parse_int_list(args.quota_counts):
            column = f"selected_quota_{count}"
            chosen = subset[column] == 1
            selected_count = int(chosen.sum())
            hidden_selected = int((chosen & hidden).sum())
            selected_table = subset.loc[chosen, ["protein_group"]].copy()
            selected_table["is_hidden_positive"] = hidden[chosen].astype(int).to_numpy()
            contamination = hidden_selected / selected_count if selected_count else float("nan")
            wilson = wilson_upper(hidden_selected, selected_count)
            eligible_hidden_total = int(eligible_hidden.sum())
            hidden_leakage = (
                hidden_selected / eligible_hidden_total if eligible_hidden_total else float("nan")
            )
            quota_summaries.append({
                "mask_rate": float(rate), "mask_seed": int(seed), "requested_count": int(count),
                "selected_count": selected_count,
                "hidden_positive_total": int(hidden.sum()),
                "hidden_positive_eligible_total": eligible_hidden_total,
                "hidden_positive_selected": hidden_selected,
                "hidden_positive_selected_fraction_of_all_hidden": hidden_leakage,
                "hidden_positive_removal_recall": (
                    1.0 - hidden_leakage if eligible_hidden_total else float("nan")
                ),
                "selected_hidden_positive_fraction": contamination,
                "selected_hidden_positive_wilson95_upper": wilson,
                "selected_hidden_positive_protein_bootstrap95_upper": grouped_bootstrap_upper(
                    selected_table, "is_hidden_positive", repeats=args.bootstrap_repeats,
                    seed=stable_seed("quota_bootstrap", rate, seed, count),
                ),
                "background_hidden_positive_fraction": background_hidden_fraction,
                "relative_contamination_vs_background": contamination / background_hidden_fraction,
                "passes_preregistered_gate": bool(
                    contamination <= args.max_quota_contamination
                    and wilson <= args.max_quota_wilson_upper
                ),
            })
    quota_summary = pd.DataFrame(quota_summaries)
    atomic_csv(output_dir / "audit_predictions.csv", wide)
    atomic_csv(output_dir / "audit_summary.csv", summary)
    atomic_csv(output_dir / "quota_audit_summary.csv", quota_summary)
    aggregate = {
        "locked_models": locked,
        "audit_mask_rates": parse_float_list(args.audit_mask_rates),
        "audit_seeds": parse_int_list(args.audit_seeds),
        "core_worst_hidden_positive_wilson95_upper": float(
            summary.loc[summary["tier"] == "core", "hidden_positive_wilson95_upper"].max()
        ),
        "extended_worst_hidden_positive_wilson95_upper": float(
            summary.loc[summary["tier"] == "extended", "hidden_positive_wilson95_upper"].max()
        ),
        "quota_counts": parse_int_list(args.quota_counts),
        "quota_worst_hidden_positive_removal_recall": {
            str(count): float(quota_summary.loc[
                quota_summary["requested_count"] == count,
                "hidden_positive_removal_recall",
            ].min())
            for count in parse_int_list(args.quota_counts)
        },
        "quota_mean_hidden_positive_removal_recall": {
            str(count): float(quota_summary.loc[
                quota_summary["requested_count"] == count,
                "hidden_positive_removal_recall",
            ].mean())
            for count in parse_int_list(args.quota_counts)
        },
        "quota_worst_selected_hidden_positive_fraction": {
            str(count): float(quota_summary.loc[
                quota_summary["requested_count"] == count,
                "selected_hidden_positive_fraction",
            ].max())
            for count in parse_int_list(args.quota_counts)
        },
        "quota_worst_selected_hidden_positive_wilson95_upper": {
            str(count): float(quota_summary.loc[
                quota_summary["requested_count"] == count,
                "selected_hidden_positive_wilson95_upper",
            ].max())
            for count in parse_int_list(args.quota_counts)
        },
        "quota_passes_all_audit_scenarios": {
            str(count): bool(quota_summary.loc[
                quota_summary["requested_count"] == count,
                "passes_preregistered_gate",
            ].all())
            for count in parse_int_list(args.quota_counts)
        },
        "note": "Hidden-P audit is an internal safety estimate, not proof that selected real U are true negatives.",
    }
    atomic_json(output_dir / "audit_summary.json", aggregate)


def training_table(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame[["ID", "Fragment", "Chain", "Site"]].copy()
    output["Chain"] = output["Chain"].fillna("").astype(str)
    output["Chain-Site"] = output["Chain"].fillna("").astype(str) + ":" + output["Site"].astype(int).astype(str)
    return output


def aggregate_real(files: list[Path], output_dir: Path, locked: dict, args: argparse.Namespace) -> None:
    predictions = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    wide = wide_consensus(predictions, locked, args)
    winner, runner = locked["winner"], locked["runner_up"]
    is_u = wide["true_label"] == 0
    high = (
        is_u
        & (wide[f"p_positive__{winner}"] >= 0.50)
        & (wide[f"p_positive__{runner}"] >= 0.50)
    )
    wide["category"] = np.select(
        [wide["true_label"] == 1, is_u & (wide["selected_rn_core"] == 1),
         is_u & (wide["selected_rn_extended"] == 1), high],
        ["known_P", "RN-core", "RN-extended", "U-high"],
        default="U-mid",
    )
    u_table = add_quota_ranking(wide[is_u].copy(), locked, args)
    counts = u_table[u_table["category"].isin(["RN-core", "RN-extended"])].groupby("protein_group")["site_key"].transform("count")
    u_table["protein_inverse_sqrt_weight"] = 1.0
    selected = u_table["category"].isin(["RN-core", "RN-extended"])
    u_table.loc[selected, "protein_inverse_sqrt_weight"] = 1.0 / np.sqrt(counts[selected].clip(lower=1))

    core = u_table[u_table["category"] == "RN-core"].copy()
    extended = u_table[u_table["category"].isin(["RN-core", "RN-extended"])].copy()
    positive = wide[wide["true_label"] == 1].copy()
    if set(core["site_key"]) & set(positive["site_key"]):
        raise RuntimeError("A known positive leaked into RN-core")
    if u_table["site_key"].duplicated().any():
        raise RuntimeError("Real-U OOF output contains duplicate sites")

    selected_dir = output_dir / "selected_data"
    atomic_csv(output_dir / "real_u_predictions.csv", u_table)
    atomic_csv(output_dir / "real_all_oof_predictions.csv", wide)
    atomic_csv(selected_dir / "rn_core_detailed.csv", core)
    atomic_csv(selected_dir / "rn_extended_including_core_detailed.csv", extended)
    atomic_csv(selected_dir / "nega_core.csv", training_table(core))
    atomic_csv(selected_dir / "nega_extended_including_core.csv", training_table(extended))
    atomic_csv(selected_dir / "posi_frg.csv", training_table(positive))
    quota_outputs = {}
    for count in parse_int_list(args.quota_counts):
        quota = u_table[u_table[f"selected_quota_{count}"] == 1].copy()
        protein_counts = quota.groupby("protein_group")["site_key"].transform("count")
        quota["quota_protein_inverse_sqrt_weight"] = 1.0 / np.sqrt(protein_counts.clip(lower=1))
        detailed_path = selected_dir / f"rn_ranked_{count}_detailed.csv"
        training_path = selected_dir / f"nega_ranked_{count}.csv"
        atomic_csv(detailed_path, quota.sort_values("quota_rank"))
        atomic_csv(training_path, training_table(quota.sort_values("quota_rank")))
        quota_outputs[str(count)] = {
            "selected": int(len(quota)),
            "proteins": int(quota["protein_group"].nunique()),
            "training_file": str(training_path.resolve()),
            "detailed_file": str(detailed_path.resolve()),
        }
    quota_audit_path = output_dir / "quota_audit_summary.csv"
    quota_gate = {}
    if quota_audit_path.exists():
        quota_audit = pd.read_csv(quota_audit_path)
        quota_gate = {
            str(count): bool(quota_audit.loc[
                quota_audit["requested_count"] == count,
                "passes_preregistered_gate",
            ].all())
            for count in parse_int_list(args.quota_counts)
        }
    accepted_counts = [int(count) for count, passed in quota_gate.items() if passed]
    summary = {
        "known_positive": int(len(positive)),
        "real_unlabeled": int(len(u_table)),
        "RN-core": int(len(core)),
        "RN-extended_including_core": int(len(extended)),
        "U-high": int((u_table["category"] == "U-high").sum()),
        "U-mid": int((u_table["category"] == "U-mid").sum()),
        "structure_quality_failed_and_abstained": int((u_table["structure_quality"] == 0).sum()),
        "locked_models": locked,
        "strict_default_negative_file": (
            str((selected_dir / "nega_core.csv").resolve()) if len(core) else None
        ),
        "quota_ranked_candidates": quota_outputs,
        "quota_gate_passes_all_scenarios": quota_gate,
        "largest_quota_passing_all_scenarios": max(accepted_counts) if accepted_counts else None,
        "warning": (
            "Quota-ranked sets meet a requested sample budget but are not equivalent to strict RN. "
            "Accept them only after reviewing quota_audit_summary.csv from untouched audit seeds."
        ),
    }
    atomic_json(output_dir / "real_u_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    args = build_parser().parse_args()
    if not (0 < args.core_alpha <= args.alpha < 1):
        raise ValueError("Require 0 < core-alpha <= alpha < 1")
    if not (0 < args.min_frequency <= 1):
        raise ValueError("min-frequency must be in (0, 1]")
    if not (0 < args.max_quota_contamination < 1):
        raise ValueError("max-quota-contamination must be in (0, 1)")
    if not (args.max_quota_contamination <= args.max_quota_wilson_upper < 1):
        raise ValueError("max-quota-wilson-upper must be >= max-quota-contamination and < 1")
    quota_counts = parse_int_list(args.quota_counts)
    if not quota_counts or any(count <= 0 for count in quota_counts):
        raise ValueError("quota-counts must contain one or more positive integers")
    if quota_counts != sorted(set(quota_counts)):
        raise ValueError("quota-counts must be unique and sorted in ascending order")
    selection_primary_quota = args.selection_primary_quota or min(quota_counts)
    if selection_primary_quota not in quota_counts:
        raise ValueError("selection-primary-quota must be one of quota-counts")
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    config = configuration(args)
    token = run_token(config)
    output_dir = args.output_dir.resolve()
    work_dir = output_dir / "work" / token / args.stage
    output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        atomic_json(output_dir / "run_config.json", {**config, "run_token": token})

    frame, sequence, structure = load_data(args.cache_dir.resolve())
    all_folds = folds(frame, args.n_splits, args.split_seed)
    fold_paths = [work_dir / f"fold_{index:02d}.csv" for index in range(1, args.n_splits + 1)]

    locked_path = output_dir / "locked_models.json"
    if args.stage != "select":
        if not locked_path.exists():
            raise FileNotFoundError("Run stage=select first; locked_models.json is missing")
        locked = json.loads(locked_path.read_text(encoding="utf-8"))
        if locked.get("run_token") != token:
            raise RuntimeError("locked_models.json belongs to a different configuration; rerun all stages")
    else:
        locked = {}

    for fold_number, indices in assigned_folds(all_folds, rank, world_size):
        path = fold_paths[fold_number - 1]
        if path.exists():
            print(f"[RESUME] {path}", flush=True)
            continue
        if args.stage == "select":
            result = run_selection_fold(fold_number, indices, frame, sequence, args)
        else:
            result = run_consensus_fold(
                args.stage, fold_number, indices, frame, sequence, structure, locked, args,
            )
        atomic_csv(path, result)
        print(f"[DONE] {path}", flush=True)

    if rank != 0:
        return
    wait_for(fold_paths, args.coordination_timeout, f"{args.stage} fold outputs")
    if args.stage == "select":
        aggregate_selection(fold_paths, output_dir, token, args)
    elif args.stage == "audit":
        aggregate_audit(fold_paths, output_dir, locked, args)
    else:
        aggregate_real(fold_paths, output_dir, locked, args)


if __name__ == "__main__":
    main()
