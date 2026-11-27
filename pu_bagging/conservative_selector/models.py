from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


SEQUENCE_MODELS = (
    "elastic_lr",
    "linear_svm",
    "rbf_svm",
    "extra_trees",
    "hist_gbdt",
)
COMPLEXITY_RANK = {
    "elastic_lr": 0,
    "linear_svm": 1,
    "extra_trees": 2,
    "hist_gbdt": 3,
    "rbf_svm": 4,
}
MODEL_FAMILY = {
    "elastic_lr": "linear",
    "linear_svm": "linear",
    "rbf_svm": "kernel",
    "extra_trees": "tree",
    "hist_gbdt": "tree",
}


@dataclass
class BaggingScores:
    mean: np.ndarray
    std: np.ndarray
    bags: np.ndarray


def make_estimator(name: str, seed: int):
    if name == "elastic_lr":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(
                penalty="elasticnet", solver="saga", C=1.0, l1_ratio=0.5,
                max_iter=3000, class_weight="balanced", random_state=seed, n_jobs=1,
            )),
        ])
    if name == "linear_svm":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=seed, max_iter=10000)),
        ])
    if name == "rbf_svm":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", SVC(
                C=2.0, gamma="scale", class_weight="balanced", probability=False,
                cache_size=4096, random_state=seed,
            )),
        ])
    if name in {"extra_trees", "structure_extra_trees"}:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=250, max_depth=12, min_samples_leaf=3,
                max_features="sqrt", class_weight="balanced", random_state=seed,
                n_jobs=1,
            )),
        ])
    if name == "hist_gbdt":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                min_samples_leaf=10, l2_regularization=1.0, random_state=seed,
            )),
        ])
    raise KeyError(f"Unknown candidate model: {name}")


def decision_scores(estimator, features: np.ndarray) -> np.ndarray:
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(features), dtype=float).reshape(-1)
    probabilities = np.asarray(estimator.predict_proba(features), dtype=float)
    return probabilities[:, 1]


def bagging_pu_scores(
    name: str,
    train_features: np.ndarray,
    observed_labels: np.ndarray,
    query_features: np.ndarray,
    bags: int,
    unlabeled_ratio: float,
    seed: int,
) -> BaggingScores:
    
    positives = np.flatnonzero(observed_labels == 1)
    unlabeled = np.flatnonzero(observed_labels == 0)
    if len(positives) < 2 or len(unlabeled) < 2:
        raise ValueError(
            f"Insufficient training data for {name}: positives={len(positives)}, U={len(unlabeled)}"
        )
    draw_size = max(2, min(len(unlabeled), int(np.ceil(len(positives) * unlabeled_ratio))))
    output = np.empty((bags, len(query_features)), dtype=np.float32)
    for bag in range(bags):
        bag_seed = (seed + 104729 * (bag + 1)) % (2**31 - 1)
        rng = np.random.default_rng(bag_seed)
        sampled_u = rng.choice(unlabeled, size=draw_size, replace=True)
        train_indices = np.concatenate([positives, sampled_u])
        labels = np.concatenate([
            np.ones(len(positives), dtype=np.int8),
            np.zeros(len(sampled_u), dtype=np.int8),
        ])
        permutation = rng.permutation(len(train_indices))
        estimator = make_estimator(name, bag_seed)
        estimator.fit(train_features[train_indices[permutation]], labels[permutation])
        output[bag] = decision_scores(estimator, query_features).astype(np.float32)
    return BaggingScores(
        mean=output.mean(axis=0), std=output.std(axis=0), bags=output,
    )


def positive_conformal(
    scores: BaggingScores,
    calibration_positive: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    
    calibration_positive = np.asarray(calibration_positive, dtype=bool)
    if calibration_positive.sum() < 2:
        raise ValueError("At least two fold-held-out observed positives are needed for conformal calibration")
    calibration_mean = scores.mean[calibration_positive]
    p_mean = (
        1.0 + (calibration_mean[:, None] <= scores.mean[None, :]).sum(axis=0)
    ) / (len(calibration_mean) + 1.0)

    bag_p = np.empty_like(scores.bags, dtype=np.float32)
    for bag in range(scores.bags.shape[0]):
        calibration = scores.bags[bag, calibration_positive]
        bag_p[bag] = (
            1.0 + (calibration[:, None] <= scores.bags[bag][None, :]).sum(axis=0)
        ) / (len(calibration) + 1.0)
    return p_mean.astype(np.float32), bag_p


def selection_frequency(bag_p: np.ndarray, alpha: float) -> np.ndarray:
    return (bag_p <= alpha).mean(axis=0).astype(np.float32)
