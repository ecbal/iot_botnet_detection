# Supplementary experimental protocol

## Dataset and original split

The original N-BaIoT collection contains 89 traffic CSVs, 7,062,606 rows, and 115 numeric features. Nine source files contain benign records; the other 80 contain attack records. The binary target is 0 for benign and 1 for attack. `source_file` is metadata, excluded from model inputs. Features are loaded as `float32` and targets as `uint8` for the new runs.

The primary stratified split follows the project script `scripts/split_all_devices_stratified.py`. Source files are traversed by ascending device ID, then lexicographic filename. For each class, the test quota is `round(0.2 * class_count)`. A NumPy `default_rng(42)` draws once per row; the row enters test when the draw is less than `remaining_test_quota / remaining_class_rows`, and both counters are updated. The resulting split has 5,650,085 training and 1,412,521 test rows. The latter contain 111,186 benign and 1,301,335 attack records. This is a row-level split; source files can contribute to both partitions. The reproduced 20-feature confusion matrix is TN=111,184, FP=2, FN=1, TP=1,301,334, exactly matching the previous report.

## Original Top-20 provenance

The saved importance CSV was produced by a 115-feature baseline Random Forest fitted only on the primary training rows. Importance is scikit-learn's impurity-based `feature_importances_`. The selected variables below are in decreasing importance order. The actual model matrices preserve the original 115-column CSV order within the chosen subset.

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | `HH_jit_L0.01_mean` | 0.141096240 |
| 2 | `HH_L0.01_radius` | 0.073049181 |
| 3 | `HpHp_L0.1_std` | 0.063821890 |
| 4 | `HpHp_L0.01_radius` | 0.054188044 |
| 5 | `HH_L0.01_covariance` | 0.052532988 |
| 6 | `HpHp_L0.1_radius` | 0.052012779 |
| 7 | `HpHp_L0.01_std` | 0.046935489 |
| 8 | `MI_dir_L0.01_weight` | 0.042557050 |
| 9 | `HH_L0.01_pcc` | 0.034466409 |
| 10 | `HpHp_L0.01_weight` | 0.034144423 |
| 11 | `HpHp_L0.1_weight` | 0.022801268 |
| 12 | `HH_L0.1_pcc` | 0.022622865 |
| 13 | `HH_jit_L0.1_variance` | 0.020559029 |
| 14 | `HpHp_L1_radius` | 0.019927549 |
| 15 | `HH_L0.1_covariance` | 0.016353680 |
| 16 | `MI_dir_L0.1_weight` | 0.016180845 |
| 17 | `HH_L0.1_radius` | 0.015778237 |
| 18 | `HH_jit_L5_mean` | 0.015492103 |
| 19 | `HH_L0.01_std` | 0.015332015 |
| 20 | `H_L1_weight` | 0.013867538 |

The fixed Top-20 list was also used in the prior nine-fold LODO experiment. The original ranking train split includes all nine devices, so a held-out LODO device could contribute to feature selection. LODO therefore excludes the device from classifier fitting, but is not fully nested. These figures should not be represented as a device-independent feature-selection estimate.

## Feature-count sensitivity experiment

Using the same primary split and the same saved ranking, five new Random Forest fits use the first 5, 10, 15, 20, and 30 ranked variables. Each has `n_estimators=100`, `random_state=42`, `n_jobs=-1`, and `verbose=1`; all other classifier options retain scikit-learn 1.8.0 defaults. Each size is fitted and timed once. Timing uses `time.perf_counter()` around `fit()` and `predict()` separately; data loading and prior importance computation are excluded. The row sets are identical for all five sizes. The experiment ran sequentially on the same machine; no uncertainty interval or repeated-run mean is implied.

| Features | Accuracy | Attack recall | Benign recall | FP | FN | Fit (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.999894515 | 0.999965420 | 0.999064630 | 104 | 45 | 56.23 |
| 10 | 0.999996460 | 1.000000000 | 0.999955030 | 5 | 0 | 42.80 |
| 15 | 0.999997876 | 1.000000000 | 0.999973018 | 3 | 0 | 44.41 |
| 20 | 0.999997876 | 0.999999232 | 0.999982012 | 2 | 1 | 66.75 |
| 30 | 0.999997876 | 0.999999232 | 0.999982012 | 2 | 1 | 103.12 |

The measured fit times in this new sequence should not be substituted for the earlier publication benchmark's timings: the earlier benchmark used isolated workers and a separate machine state.

## Source-file-disjoint validation

The 89 original source files are the grouping units. A deterministic NumPy `default_rng(42)` search evaluates 30,000 candidate allocations of two benign and 16 attack files. Candidates must include an attack file from each of the nine devices and both attack families. Among valid candidates, the first allocation minimizing the sum of normalized absolute deviations from 20% benign and attack row counts is selected; this rule uses labels and file counts, never model scores or feature values. Every row from each selected file goes to test, and no source filename occurs in both partitions.

The selected 18 test files are:

- `1.benign.csv`
- `1.gafgyt.tcp.csv`
- `1.mirai.ack.csv`
- `1.mirai.scan.csv`
- `1.mirai.udpplain.csv`
- `2.mirai.ack.csv`
- `2.mirai.syn.csv`
- `3.gafgyt.junk.csv`
- `4.gafgyt.combo.csv`
- `5.benign.csv`
- `5.gafgyt.junk.csv`
- `5.mirai.udpplain.csv`
- `6.gafgyt.udp.csv`
- `6.mirai.scan.csv`
- `7.gafgyt.tcp.csv`
- `8.gafgyt.junk.csv`
- `8.mirai.udpplain.csv`
- `9.gafgyt.udp.csv`

The remaining 71 files form the training partition. Train: 5,651,941 rows (444,230 benign; 5,207,711 attack). Test: 1,410,665 rows (111,702 benign; 1,298,963 attack).

Feature selection is repeated using training source files only. For each training file, a seeded Bernoulli sample with inclusion probability `min(5000, file_rows) / file_rows` is read, capped at 5,000 rows. The resulting 352,800-row sample contains 34,830 benign and 317,970 attack records. A 115-feature Random Forest with the same configuration ranks `feature_importances_`; the first 20 variables are used to fit a new classifier on all source-file training rows. Neither test labels nor test features participate in this ranking or fitting. The held-out test receives no scaling or SMOTE.

| Rank | Training-file-selected feature | Importance |
|---:|---|---:|
| 1 | `HH_jit_L0.01_mean` | 0.137937232 |
| 2 | `HpHp_L0.1_std` | 0.054285692 |
| 3 | `HpHp_L0.01_radius` | 0.052400804 |
| 4 | `HH_L0.01_radius` | 0.052351053 |
| 5 | `HpHp_L0.01_weight` | 0.049273685 |
| 6 | `MI_dir_L0.01_weight` | 0.043183361 |
| 7 | `MI_dir_L0.1_weight` | 0.037780411 |
| 8 | `HpHp_L0.1_radius` | 0.035549401 |
| 9 | `HH_jit_L0.1_mean` | 0.033602698 |
| 10 | `HpHp_L1_radius` | 0.030876543 |
| 11 | `HpHp_L0.01_std` | 0.030750812 |
| 12 | `H_L0.1_weight` | 0.025449750 |
| 13 | `HH_L0.01_covariance` | 0.024752881 |
| 14 | `H_L0.01_weight` | 0.024651982 |
| 15 | `HH_L0.1_radius` | 0.020961654 |
| 16 | `HH_L0.1_pcc` | 0.018321076 |
| 17 | `HH_jit_L0.1_variance` | 0.018127090 |
| 18 | `HH_L0.01_weight` | 0.018014949 |
| 19 | `HH_jit_L5_mean` | 0.015928636 |
| 20 | `H_L0.01_mean` | 0.015482004 |

The source-file-disjoint confusion matrix is TN=111,702, FP=0, FN=55, TP=1,298,908. Accuracy=0.999961011, attack recall=0.999957659, benign recall=1.000000000. This is one deterministic file allocation. It does not test chronological transfer, another dataset, or variation across file allocations.

## Published benchmark measurement details

The earlier resource table was produced by `scripts/run_publication_benchmark.py` with one complete measured run per model, using a fresh worker subprocess for each model. Its explicitly configured Random Forest parameters are `n_estimators=100`, `random_state=42`, `n_jobs=-1`, `verbose=1`; other parameters retain library defaults. The Top-20+SMOTE branch fits a default `StandardScaler` on training data, transforms train and test, and applies `SMOTE(random_state=42, k_neighbors=5, sampling_strategy="auto")` only to scaled training data. The test labels and class prevalence stay unchanged.

The benchmark measures preprocessing components, `fit()`, and `predict()` with `time.perf_counter()`. CSV parsing is timed separately and excluded from preprocessing. Feature-selection time is excluded because the fixed importance list was precomputed. Prepared training-matrix memory comes from pandas deep memory accounting or NumPy `nbytes`. Peak worker-process RSS, including threads, is sampled every 0.05 seconds with `psutil`. Uncompressed serialized classifier size is the total size of `joblib.dump(model, compress=0)` output; the SMOTE scaler and feature metadata are outside that model-size figure. Reported MB values use 1,048,576 bytes per MB. Timing and RSS values are single-run, machine-state-dependent observations.

The recorded environment for the original benchmark was Apple M4 MacBook Air, 16 GB RAM, macOS 26.5.2, Python 3.14.3, scikit-learn 1.8.0, imbalanced-learn 0.14.1. The complete existing implementation and raw benchmark records are in the project scripts and `outputs/publication_benchmark` directory. The new analyses were executed with the same scikit-learn and imbalanced-learn versions; the source-file validation script and feature-count script are retained in this revision workspace.
