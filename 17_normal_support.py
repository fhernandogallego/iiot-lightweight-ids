"""Audit benign support and recover bounds from the saved Edge-IIoTset CV matrices.

Place next to 02_prepare.py and 16_connection_split.py. After bash run.sh connections:
python 17_normal_support.py --csv /path/to/ML-EdgeIIoT-dataset.csv --out results/connections
The published fold reconstruction uses scikit-learn 1.7.2. No fitting or file writes.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="directory with the saved CV JSON files")
    args = parser.parse_args()
    base = Path(__file__).parent
    impl = runpy.run_path(str(base / "16_connection_split.py"))
    raw = impl["connections_edgeiiot"](args.csv)
    prep = runpy.run_path(str(base / "02_prepare.py"))
    _, labels, *_ = prep["load"](args.csv, prep["DATASETS"]["edgeiiot"], False)
    X, y, groups = impl["dataset"]("edgeiiot", args.csv)
    benign = y == "Normal"
    normal = pd.Series(groups[benign])
    for port in (1883, 5900):
        pattern = rf":{port}\b"
        before = raw[labels.eq("Normal")].str.contains(pattern).sum()
        print("TCP port", port, "normal rows before/after", before, normal.str.contains(pattern).sum())
    keys = normal[normal.str.contains(r":5900\b")].value_counts()
    print("Port 5900 group sizes", keys.to_list(), "both hosts zero",
          all(k.startswith("tcp|0:") and "|0:" in k for k in keys.index))
    if len(keys) != 2:
        raise ValueError("This audit expects two retained normal TCP groups on port 5900.")
    target = np.isin(groups, keys.index) & benign
    n, m = int(benign.sum()), int(target.sum())
    print("Normal rows", n, "including", m, "on port 5900")
    classes, codes = np.unique(y, return_inverse=True)
    j = list(classes).index("Normal")
    for seed in range(5):
        saved = json.loads((args.out / f"edgeiiot_cv_seed{seed}.json").read_text())
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        folds = list(cv.split(X, codes, groups))
        if (saved["seed"] != seed or saved["classes"] != list(classes)
                or saved["groups"] != len(np.unique(groups))
                or saved["train_rows_connections"] != [len(tr) for tr, _ in folds]):
            raise ValueError("Fold metadata mismatch. Check CSV, code and scikit-learn version.")
        sizes = [(int(target[te].sum()), int(benign[tr].sum())) for tr, te in folds if target[te].any()]
        print("Seed", seed, "(test port 5900, train normal)", sorted(sizes, reverse=True))
        for run in saved["runs"]:
            if run["model"] != "lgbm50x15_k10" or run["without_counters"]:
                continue
            c = np.array(run["confusion"])
            np.testing.assert_array_equal(c.sum(axis=1), np.bincount(codes))
            fp = int(c[j].sum() - c[j, j])
            # At most n-m false positives can come from the complement of the port subset.
            lo, hi = max(0, fp - (n - m)), min(m, fp)
            print(run["scheme"], fp, f"FPR {fp/n:.4%}", "port 5900 FP bounds", lo, hi)


if __name__ == "__main__":
    main()
