# Optional Conservative Bagging PU Selector

This module is taken from `before/pu-bagging/conservative_selector` (the recall-aligned protocol). It identifies candidate reliable negatives (RN) among unlabeled cysteine sites while trying to exclude hidden positives. It is an optional preprocessing experiment, independent of the Full-protein ESM2-local31 supervised models. The root training script never starts it automatically.

Model definitions and selection/auditing defaults are preserved. Accessibility features have been changed from ACC to RSA, with new feature/cache versions and portable dependency paths. Source and release hashes are recorded in `../source_manifest.json`. Required preprocessing implementations are bundled under `../_vendor/positive_only_pipeline`; no surrounding `before` directory is needed.

## Protocol

1. Enumerate native CYS sites in proteins listed in `data/posi_site.csv`. Known sites are P; other CYS sites are U, not experimentally confirmed negatives.
2. Use five protein-exclusive OOF folds by base accession, or homology-cluster-exclusive folds when a cluster table is provided.
3. S1 uses local31 position one-hot, physicochemical, and composition features. Candidates are elastic-net logistic regression, linear SVM, RBF SVM, ExtraTrees, and HistGradientBoosting.
4. Select the winner and runner-up using 30% positive masking and selection seeds only. The primary quota is 2,000; ranking prioritizes worst-case hidden-positive removal recall, then contamination upper bounds, stability, average recall, and complexity.
5. Lock model families before opening independent audit seeds at masking rates of 10%, 20%, 30%, and 50%.
6. S2 uses shallow ECD/RSA/DSSP/hydrogen-bond statistics and an ExtraTrees veto. Sites with missing or invalid structure features abstain from RN selection.
7. Produce OOF scores for real U and export strict RN sets plus nested quota-ranked candidates.

This selector does not use Full-ESM, GNNs, multiview neural fusion, or KNN rewiring. `p_positive` is positive-class conformal compatibility, not a calibrated probability of being negative.

| Setting | Original default |
|---|---|
| Outer folds / split seed | 5 / 20260727 |
| Selection seeds | 1201,1202,1203,1204,1205 |
| Audit seeds | 4101,4102,4103,4104,4105 |
| Selection bags / final bags | 10 / 20 |
| U-to-P sampling ratio | 1.0 |
| Alpha / core alpha / minimum frequency | 0.05 / 0.025 / 0.80 |
| Quotas / primary quota | 2000,2500,3000 / 2000 |
| Maximum hidden-positive selected fraction | 0.03 |
| Maximum Wilson 95% upper bound | 0.04 |

## Installation and inputs

From the repository root, using Python 3.10 or newer:

```bash
python -m pip install -r pu_bagging/conservative_selector/requirements.txt
```

Sequential CPU execution does not require PyTorch. The four-process Bash launcher uses `torchrun` from the main project's PyTorch installation, but fitting remains CPU-bound. Default scheduling uses four ranks, eight preparation workers, and eight OpenMP threads per rank.

The dependency range caps scikit-learn below 1.10 because the unchanged original estimator uses arguments scheduled for removal in that version. This packaging constraint leaves the estimator configuration unchanged.

Provide `data/posi_site.csv` (columns `ID,Chain,Site`), matching PDB files in `pdbs/`, and DSSP files in `dssp/`. Unlike the downstream positive/negative fragment tables, this input lists known positive sites only. Precomputed structural CSVs must cover all candidate CYS sites and use `hbond_sidechain_{ID}_{Chain}_{Site}.csv` filenames with `resnum,density,rsa,hbond_type` and corresponding DSSP records.

Optional homology cluster tables have protein columns named `ID`, `protein_id`, `protein`, or `member`, and cluster columns named `cluster_id`, `cluster`, or `representative`. Without one, isolation is by base accession, not sequence-homology cluster.

## Complete run with precomputed structure features

From the repository root on Linux/Bash:

```bash
RUN_STRUCTURE_PREPARE=false FEATURE_DIR=/path/to/all_cys/hbond_data bash pu_bagging/conservative_selector/run_4gpu.sh
```

The feature directory must cover the full P/U candidate pool, not just an already selected negative subset. Default outputs are under `pu_bagging/results/conservative_selector_rsa_v1/`. To supply homology clusters, also set `CLUSTER_TABLE=/path/to/clusters.csv`.

The original sequence is preserved: enumerate sites, prepare features, select models, audit locked models, and score real U. `NPROC_PER_NODE`, `OMP_NUM_THREADS`, `RESULT_DIR`, and `CACHE_DIR` can override execution locations/resources. `PROJECT_ROOT` changes the data root only; bundled code remains inside this release.

## Generate structure features from PDB and DSSP

The original ECD → RSA → side-chain hydrogen-bond implementation is included. ECD generation additionally needs a separate Phenix/cctbx Python containing `iotbx` and `mmtbx`, with NumPy and pandas available; these dependencies are not supplied by the selector requirements.

```bash
CCTBX_PYTHON=/path/to/cctbx/python RUN_STRUCTURE_PREPARE=true bash pu_bagging/conservative_selector/run_4gpu.sh
```

When no feature directory is supplied, the launcher generates RSA features in a new directory. Legacy ACC features are never reused automatically.

## Sequential CPU execution

With structural CSVs already available, run from the repository root:

```bash
python pu_bagging/conservative_selector/prepare.py --positive-sites data/posi_site.csv --pdb-dir pdbs --dssp-dir dssp --feature-dir /path/to/all_cys/hbond_data --output-dir pu_bagging/results/conservative_selector_rsa_v1/cache
python pu_bagging/conservative_selector/main.py --stage select --cache-dir pu_bagging/results/conservative_selector_rsa_v1/cache --output-dir pu_bagging/results/conservative_selector_rsa_v1
python pu_bagging/conservative_selector/main.py --stage audit --cache-dir pu_bagging/results/conservative_selector_rsa_v1/cache --output-dir pu_bagging/results/conservative_selector_rsa_v1
python pu_bagging/conservative_selector/main.py --stage real --cache-dir pu_bagging/results/conservative_selector_rsa_v1/cache --output-dir pu_bagging/results/conservative_selector_rsa_v1
```

Add `--cluster-table /path/to/clusters.csv` to preparation when available. Run without inherited `RANK`/`WORLD_SIZE` variables for sequential execution. Commands retain all original scientific defaults. Completed fold CSVs can be reused on rerun. For changed inputs or settings, use fresh result/cache directories; the original preparation cache checks input paths/configuration and is not a complete content-change detector.

## Outputs and acceptance

- `locked_models.json`: selected S1 winner, runner-up, and protocol.
- `model_selection_summary.csv`: candidate selection comparisons.
- `audit_summary.csv` and `quota_audit_summary.csv`: independent masking audit results.
- `real_u_predictions.csv`: OOF evidence and classifications for U.
- `real_u_summary.json`: selection counts and `largest_quota_passing_all_scenarios`.
- `selected_data/posi_frg.csv`: corresponding positive fragment table.
- `selected_data/nega_core.csv`: strict consensus RN; may be empty.
- `selected_data/nega_extended_including_core.csv`: extended candidates.
- `selected_data/nega_ranked_2000.csv`, `nega_ranked_2500.csv`, `nega_ranked_3000.csv`: nested quota-ranked candidate tables.
- `selected_data/*_detailed.csv`: selection evidence and protein weighting information.

Quotas are sample budgets, not guarantees of biological negativity. Inspect actual counts and all audit scenarios. A null `largest_quota_passing_all_scenarios` means no requested quota passed every audit scenario. Hidden-positive removal recall measures exclusion of masked positives from candidate negatives; higher is better. The selected fraction of all hidden positives is its complement. Masking assumes hidden positives resemble known positives and cannot establish safety under arbitrary biological distribution shifts.

## Transfer to supervised training

After reviewing the audit, copy `selected_data/posi_frg.csv` and the accepted negative table into a separate dataset root as `data/posi_frg.csv` and `data/nega_frg.csv`. Include matching `pdbs/`, `dssp/`, and the positive/negative graph CSVs under `gnn_feature/pos-results/hbond_data/` and `gnn_feature/neg-results/hbond_data/`, respectively. Use the corresponding all-CYS structural CSVs for the selected sites; do not replace existing experiment inputs automatically.

Run the root `main.py --mode prepare --project-root /path/to/selected_dataset --results-dir /path/to/new_results`, then follow the root README with the same paths. Screening followed by downstream CV is not end-to-end nested PU selection CV; the selector's OOF protocol and the downstream site-level folds are separate.

## Checks

```bash
python pu_bagging/conservative_selector/self_test.py
```

This original synthetic test runs select → audit → real on a small dataset with reduced test-only bags, folds, and quotas. It checks OOF coverage, duplicate sites, locked selection quotas, audit fields, and exported files. Production defaults are unchanged. It does not validate real ECD generation or actual biological selection quality.

Release validation passed with Python 3.12 and scikit-learn 1.9.1: the synthetic end-to-end test completed with 90 unlabeled sites and 20 strict RN sites. Bash syntax validation, relocated dependency/local31 checks, and all eight existing supervised workflow tests also passed. No real-data screening or Phenix/cctbx feature generation was run during packaging.
