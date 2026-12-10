# Lightweight machine learning for IIoT intrusion detection

Code for the paper *Lightweight Machine Learning for Intrusion and Anomaly Detection in Cyber–Physical Manufacturing Systems: An Accuracy–Efficiency Trade-Off Analysis* (N. Soiza, D. García-Santos, D. Vasilev-Vasilev, F. Hernando-Gallego and D. Martín; submitted to *Electronics*).

The code compares 20 configurations from five model families (logistic regression, decision trees, forests, gradient boosting and small neural networks) on Edge-IIoTset and WUSTL-IIoT-2021, under a leakage-free protocol:

- identifier columns (addresses, timestamps, checksums, stream indices, ports) are removed and exact duplicates are dropped **before** the split;
- one stratified 70/15/15 split per dataset; feature ranking (mutual information), scaling and fitting use the training set only;
- 5 to all features, int8 dynamic quantization of the MLPs and five seeds per configuration;
- macro-F1 together with single-thread latency (one row and batch), serialized model size and training time;
- an audit of duplicates, rows with the same features and different labels, and the oracle bound with and without identifiers.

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
bash run.sh nodedup    # same splits without deduplication (forests and boosting)
bash run.sh audit      # environment, duplicates, oracle bound and confusion matrices
bash run.sh figures    # tables in analysis/ and figures in analysis/figures/
```

Set `DATA_DIR` to store the data elsewhere and `NJOBS` to limit the number of threads.

## Scripts

| Script | Purpose |
|---|---|
| `00_environment.py` | Records CPU, RAM, operating system and package versions |
| `01_download_data.sh` | Downloads Edge-IIoTset (ML file, Kaggle) and WUSTL-IIoT-2021 (authors' page) |
| `02_prepare.py` | Removes identifier columns, encodes, counts and drops exact duplicates, and splits 70/15/15 |
| `03_smoke_test.py` | Quick check of the prepared data with a few models |
| `04_benchmark.py` | Benchmark of one model family: detection metrics, latency, size and training time per run |
| `05_analyze.py` | Summary tables and Pareto fronts |
| `06_audit_duplicates.py` | Duplicates, ambiguous rows and oracle bound for several cleaning versions |
| `07_figures.py` | Figures of the paper |
| `08_confusion.py` | Confusion matrices of the decision trees and the best LightGBM, five seeds |

Code comments are in Spanish.

## Data

The datasets are not redistributed here. Please cite the original works when using them:

M. A. Ferrag, O. Friha, D. Hamouda, L. Maglaras and H. Janicke, "Edge-IIoTset: A new comprehensive realistic cyber security dataset of IoT and IIoT applications for centralized and federated learning," *IEEE Access*, vol. 10, pp. 40281–40306, 2022, doi:10.1109/ACCESS.2022.3165809.

M. Zolanvari, A. Ghubaish and R. Jain, "ADDAI: Anomaly detection using distributed AI," *2021 IEEE International Conference on Networking, Sensing and Control (ICNSC)*, 2021, doi:10.1109/ICNSC52481.2021.9702157. Dataset page: <https://www.cse.wustl.edu/~jain/iiot2/index.html>

## License

MIT (see `LICENSE`). If you use this code, please cite the paper (see `CITATION.cff`).
