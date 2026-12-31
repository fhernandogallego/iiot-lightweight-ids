"""Repeat the fixed-test control of 18_fixed_control.py with and without TCP counters.

    python 19_counter_control.py --csv ML-EdgeIIoT-dataset.csv --split fold0_3.mask --out counters.json --jobs 8

Create the mask first with 18_fixed_control.py --freeze. For each seed, filter the baseline training
ranking before selecting the top ten features. The three arms use the same test and feature set
within each exclusion. Use a fresh JSON output path.
"""
import argparse
import json
import runpy
import tempfile
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REMOVED = ((), ("tcp.ack",), ("tcp.seq",), ("tcp.seq", "tcp.ack"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Output already exists. Choose a new --out path.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bench = runpy.run_path(str(HERE / "04_benchmark.py"))
    split = runpy.run_path(str(HERE / "18_fixed_control.py"))["split_data"]
    X, y, names, normal, target, tr, te, added = split(args.csv, args.split, False)
    feats, X, benign = list(X.columns), X.to_numpy(), normal[te]
    j, more, runs = names.tolist().index("Normal"), np.sort(np.r_[tr, added]), []

    def vectors(rows, cols):
        return [r.tobytes() for r in X[np.ix_(rows, cols)]]

    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(5):
            rank = bench["feature_ranking"](X[tr], y[tr], seed, Path(tmp) / f"{seed}.json")
            repeat = np.sort(np.r_[tr, np.random.default_rng(seed).choice(tr[normal[tr]], len(added))])
            for removed in REMOVED:
                cols, base = [i for i in rank if feats[i] not in removed][:10], None
                for arm, rows in (("base", tr), ("plus", more), ("repeat", repeat)):
                    model = bench["build_sklearn"]("lgbm", {"n_estimators": 50, "num_leaves": 15}, seed, args.jobs)
                    flag = model.fit(X[np.ix_(rows, cols)], y[rows]).predict(X[np.ix_(te, cols)]) != j
                    base = flag if base is None else base
                    fixed = [v for v, ok in zip(vectors(te[target], cols), (base & ~flag)[target]) if ok]
                    runs.append(dict(seed=seed, removed=removed, arm=arm, features=[feats[i] for i in cols],
                                     target_fp=int(flag[target].sum()), total_fp=int(flag[benign].sum()),
                                     missed_attacks=int((~benign & ~flag).sum()), corrected=len(fixed),
                                     corrected_vectors=len(set(fixed)),
                                     corrected_equal_to_added=sum(v in set(vectors(added, cols)) for v in set(fixed))))
                    print(seed, removed or "none", arm, *(runs[-1][k] for k in ("target_fp", "total_fp", "missed_attacks",
                          "corrected", "corrected_vectors", "corrected_equal_to_added")), flush=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(runs, stream, indent=1)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    main()
