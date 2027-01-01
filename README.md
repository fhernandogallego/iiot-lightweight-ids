# Lightweight machine learning for IIoT intrusion detection

Code for the paper *How Normal Traffic Coverage and Capture Order Shape Lightweight Intrusion Detection Results on Edge-IIoTset and WUSTL-IIoT-2021* (N. Soiza, F. Hernando-Gallego, D. García-Santos and D. Vasilev-Vasilev).

The code compares 20 configurations from five model families (logistic regression, decision trees, forests, gradient boosting and small neural networks) on Edge-IIoTset and WUSTL-IIoT-2021, with the following protocol:

- two defects of the data are removed first: in the ML file of Edge-IIoTset, all the rows of DDoS_UDP and MITM lack valid capture times and exhibit schema errors; in WUSTL-IIoT-2021, the feature `IdleTime` holds timestamp-like values that follow the capture order;
- identifier columns (addresses, timestamps, checksums, stream indices, ports) are removed and duplicate encoded feature–label pairs are dropped **before** the split. Column types, categories and constants are determined on the cleaned file before splitting;
- one stratified 70/15/15 split per dataset, plus four more random splits and a temporal split to measure robustness; feature ranking (mutual information), scaling and fitting use the training set only, and the best configuration of each family and the Pareto fronts are selected with the validation set;
- 5 to all features, int8 dynamic quantization of the MLPs and five seeds per configuration;
- macro-F1 together with single-thread latency (one row and batch), serialized model size and training time;
- an audit of duplicates, rows with the same features and different labels, and the classifier that assigns to each feature vector its most frequent label, with and without identifiers (its accuracy is an empirical ceiling for that sample and representation only).

## Requirements

Python 3.10 or later and the packages in `requirements.txt` (for a CPU-only PyTorch, install it first from `https://download.pytorch.org/whl/cpu`):

```bash
pip install -r requirements.txt
```

Edge-IIoTset is downloaded from Kaggle, so a Kaggle API token is needed in `~/.kaggle/kaggle.json`. The benchmark runs on a CPU; the full set takes several hours on a 32-thread workstation.

## Running

```bash
bash run.sh prepare    # downloads both datasets and builds data/processed/{edgeiiot,wustl}
bash run.sh bench      # full benchmark; results in results/bench/*.jsonl (resumable)
bash run.sh nodedup    # splits made without removing duplicates (forests and boosting)
bash run.sh audit      # environment, duplicates, ambiguous rows and confusion matrices
bash run.sh robust     # four more random splits and a temporal split
bash run.sh idletime   # WUSTL-IIoT-2021 with IdleTime kept, same rows, random and temporal split
bash run.sh checks     # shifted columns, drifting features and feature ablation (after robust), failing default settings
bash run.sh connections  # cross-validation with unseen connections, on both datasets
bash run.sh recommended  # recommended small models on every split, without suspicious fields, and bootstrap intervals (after robust)
bash run.sh figures    # tables in analysis/ and figures in analysis/figures/
```

Set `DATA_DIR` to store the data elsewhere and `NJOBS` to limit the number of threads.

## Reproduce the fixed-test control (Table 6)

This Edge-IIoTset experiment runs independently of the full benchmark and grouped cross-validation. Use the original `ML-EdgeIIoT-dataset.csv` in its original row order. From the repository root, use a fresh environment (tested with Python 3.10.11) and set `CSV` to the file on your machine. The control only needs the packages below. The full benchmark pins pandas 2.2.3 for compatibility with another machine. Use a separate environment for these checks.

```bash
python -m pip install numpy==2.2.6 pandas==2.3.3 scikit-learn==1.7.2 lightgbm==4.6.0 joblib threadpoolctl
CSV="/path/to/ML-EdgeIIoT-dataset.csv"
mkdir -p results
python 18_fixed_control.py --csv "$CSV" --split results/fold0_3.mask --freeze
python 18_fixed_control.py --csv "$CSV" --split results/fold0_3.mask --check
python 18_fixed_control.py --csv "$CSV" --split results/fold0_3.mask --out results/fixed --jobs 8
```

- **Freeze once.** Use scikit-learn 1.7.2 to recreate the fourth grouped fold for seed 0. The mask stores fold membership and a checksum. The script refuses to overwrite an existing mask.
- **Check before fitting.** This verifies the encoded input, group separation and fixed test composition. Keep the same mask for all runs. If verification fails, check the CSV, row order and package versions.
- **Fit.** Adjust `--jobs` to the available CPU threads. Each run needs a fresh output directory. Successful completion prints `A1_FIXED_OK` and writes `results/fixed/control.json`. All generated files stay local.

The smaller port-5900 group is excluded from every test. Each of five seeds uses the same test rows for four LightGBM fits.

| Condition | Training rows | Feature selection |
|---|---|---|
| `base` | Other four folds | Top ten ranked on those folds |
| `plus` | Base plus the smaller group | Same as base |
| `repeat` | Base plus an equal number of normal rows sampled from base with replacement | Same as base |
| `rerank` | Same as plus | Recomputed on the augmented training set |

Compare conditions within each seed. The repetitions share a test set. To obtain the table columns, run the following from the repository root.

```bash
python - <<'PY'
import json
from pathlib import Path

data = json.loads(Path("results/fixed/control.json").read_text())
print("seed arm group_FP total_FP FPR_percent missed_attacks")
for row in data["runs"]:
    fp = row["target_fp"] + row["other_fp"]
    print(row["seed"], row["arm"], row["target_fp"], fp,
          round(100 * fp / data["normal"], 2), row["missed_attacks"])
PY
```

Report each column's minimum and maximum across seeds for each condition. The denominators are `target` for the larger group, `normal` for all normal rows and `test - normal` for attacks. These counts refer to the fixed test only. Table 5 pools predictions from all five folds instead.

## TCP counter sensitivity and leaf assignments (Table 7)

Run the installation, freeze and check steps above first. Script 19 does not need the fitted models from script 18. Use the same CSV and mask for both commands. Use a fresh output path for the JSON file.

```bash
python 19_counter_control.py --csv "$CSV" --split results/fold0_3.mask --out results/counters.json --jobs 8
python 20_input_support.py --csv "$CSV" --split results/fold0_3.mask --counters results/counters.json --jobs 2
```

Script 19 runs five seeds. Within each seed it keeps both TCP counters, excludes each separately and excludes both. It filters the ranking computed on the baseline training folds and takes the first ten remaining features. Each feature set is held fixed across `base`, `plus` and `repeat`. The held-out group and the test rows stay fixed across all fits.

Script 20 refits the augmented model, checks the prediction counts against script 19 and prints aggregate JSON records after the split diagnostics. Add `--seeds 0` for a quick check. Omit that option to reproduce all seeds. Lines starting with `{` are JSON. The additional runs with nine or eight inputs drop fields without replacing them. Those runs correspond to the sensitivity check in the text.

### Reading the two outputs

Match records by seed and the set of fields in `removed` (script 19) or `excluded` (script 20). Use `k=10` in script 20 for Table 7. Summarize the minimum and maximum across seeds for each exclusion. The seeds reuse the same test and do not provide independent traffic samples.

| Table column | Source |
|---|---|
| Base, Added, Resampled | Script 19, `total_fp` for `base`, `plus`, `repeat` |
| Misses | Script 19, `missed_attacks` for `plus` |
| Rows, Vectors | Script 19, `corrected` and `corrected_vectors` for `plus`, restricted to the larger group |
| Tuples | Script 20, `corrected_leaf_tuples`, distinct ordered lists of terminal leaf indices across all trees |
| Matched | Script 20, `corrected_leaf_matches`, corrected rows whose entire leaf tuple also occurs among the added rows |

Compare leaf indices only within one fitted ensemble. The field `shared_corrected_tuples` counts distinct shared tuples. The field `shared_rows` instead counts rows of the larger group with an exact match on the selected input values, regardless of prediction. These checks do not require saving or sharing any packets or trained models.

## Scripts

| Script | Purpose |
|---|---|
| `00_environment.py` | Records CPU, RAM, operating system and package versions |
| `01_download_data.sh` | Downloads Edge-IIoTset (ML file, Kaggle) and WUSTL-IIoT-2021 (authors' page) |
| `02_prepare.py` | Removes misaligned rows and identifier columns, encodes, counts and drops exact duplicates, and splits 70/15/15 (random or temporal) |
| `03_smoke_test.py` | Quick check of the prepared data with a few models |
| `04_benchmark.py` | Benchmark of one model family: detection metrics, latency, size and training time per run |
| `05_analyze.py` | Summary tables and Pareto fronts, selected on the validation set |
| `06_audit_duplicates.py` | Duplicates, ambiguous rows and majority classifier for several cleaning versions |
| `07_figures.py` | Figures of the paper |
| `08_confusion.py` | Confusion matrices of the decision trees and LightGBM (500 rounds), five seeds |
| `09_robustness.py` | Tables of the five random splits and the temporal split, and of the effect of `IdleTime` |
| `11_check_alignment.py` | Checks, class by class, whether the columns of Edge-IIoTset hold the expected type of value |
| `12_check_drift.py` | Looks for the features that make a decision tree fail on the temporal split |
| `13_default_settings.py` | Default settings of LightGBM, XGBoost and int8 quantization that fail silently |
| `14_feature_ablation.py` | Macro-F1 without the TCP, ICMP, DNS and UDP fields (Edge-IIoTset) or the TTL (WUSTL-IIoT-2021) that may describe the session |
| `15_recommended_models.py` | The recommended models (depth-16 tree with five features, LightGBM with ten) on every split, without the TCP numbers or the TTL, and stratified bootstrap intervals of their differences |
| `16_connection_split.py` | Five-fold cross-validation in which no retained connection key is shared between training and test, against the same cross-validation by row, on both datasets (reads the original CSV files) |
| `17_normal_support.py` | Runs during `bash run.sh connections`. Reconstructs grouped splits and bounds false positives for the two dominant port groups (Table 5). Use scikit-learn 1.7.2 for the original assignments. |
| `18_fixed_control.py` | [Fixed-test comparison of four training conditions](#reproduce-the-fixed-test-control-table-6) on Edge-IIoTset (Table 6) |
| `19_counter_control.py` | [Fixed-test control with and without TCP counters](#tcp-counter-sensitivity-and-leaf-assignments-table-7) (Table 7) |
| `20_input_support.py` | Input overlap, terminal leaf assignments and deletion without replacement (Table 7 and accompanying text) |
| `21_iot23_packets.py` | Builds one row per packet from IoT-23 captures with the Edge-IIoTset fields |
| `22_iot23_support.py` | Share of normal rows held by the largest connections in IoT-23 (Table 8) |
| `23_iot23_control.py` | [Fixed test repeated on IoT-23](iot23_replication.md) (Table 9) |
| `24_iot23_pairs.py` | Exploratory check of which normal connection covers which held-out one |

Some code comments are in Spanish.

## Changes

- **December 2026 (second update):** each run also stores the validation macro-F1 (`f1_macro_val`), which selects the best configurations; `--keep-columns` compares the same rows with and without a column. Results without `f1_macro_val` must be computed again.
- **December 2026:** `IdleTime` (WUSTL-IIoT-2021) and the misaligned rows (Edge-IIoTset) are now removed. Results obtained with earlier versions of this code are not comparable. Use fresh data and output directories for new runs.

## Data

The datasets are not redistributed here. Please cite the original works when using them:

M. A. Ferrag, O. Friha, D. Hamouda, L. Maglaras and H. Janicke, "Edge-IIoTset: A new comprehensive realistic cyber security dataset of IoT and IIoT applications for centralized and federated learning," *IEEE Access*, vol. 10, pp. 40281–40306, 2022, doi:10.1109/ACCESS.2022.3165809.

M. Zolanvari, A. Ghubaish and R. Jain, "ADDAI: Anomaly detection using distributed AI," *2021 IEEE International Conference on Networking, Sensing and Control (ICNSC)*, 2021, doi:10.1109/ICNSC52481.2021.9702157. Dataset page: <https://www.cse.wustl.edu/~jain/iiot2/index.html>

## License

MIT (see `LICENSE`). If you use this code, please cite the paper (see `CITATION.cff`).

Historical results without validation scores use exploratory test rankings. Run in a fresh directory to select models by validation score.
