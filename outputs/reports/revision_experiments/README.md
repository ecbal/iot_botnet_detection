# Reviewer revision experiments

Run from the repository root with the same Python environment used for the
manuscript (`numpy`, `pandas`, `scikit-learn`, and `joblib` installed):

```bash
python3 scripts/feature_subset_experiment.py
python3 scripts/source_file_validation.py
```

The scripts expect the 89 original N-BaIoT traffic CSVs either in
`archive-2/archive/` or directly in `archive-2/`, plus the tracked
`archive-2/data_summary.csv`. The feature-count experiment also reads the
existing baseline ranking at
`outputs/reports/all_devices_stratified_random_forest_feature_importance.csv`.
Results are written to `outputs/reports/revision_experiments/`.

- `feature_subset_experiment.py` recreates the original row-stratified split
  using seed 42 and compares RF models with 5, 10, 15, 20, and 30 top-ranked
  features. The 20-feature confusion matrix should match the earlier report.
- `source_file_validation.py` holds out whole source CSVs. It selects 18 test
  files using file counts and seed 42, reranks features using only training
  files, then evaluates a new Top-20 RF on the held-out files.

Each configuration is measured once. Recorded fit/prediction times depend on
machine load and should not be expected to reproduce exactly. The source-file
experiment uses one deterministic file allocation; it is not a repeated
cross-validation estimate. The raw traffic CSVs remain ignored by Git.
