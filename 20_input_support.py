"""Check fixed-test input overlap, compare leaf assignments and repeat deletion without replacement.

Run 19_counter_control.py first. Use the same CSV and mask, passing the JSON output as --counters.
Each line beginning with '{' is an aggregate JSON record. No row-level inputs are written."""
import argparse
import json
from pathlib import Path
import runpy
import warnings

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def leaf_counts(model, V, cols, large, added, fixed):
    """Match complete terminal-leaf tuples within one augmented classifier."""
    idx = np.r_[large, added]
    leaves = model.booster_.predict(V[np.ix_(idx, cols)], pred_leaf=True, num_threads=1)
    if leaves.ndim != 2 or leaves.shape[1] != model.booster_.num_trees():
        raise ValueError("Unexpected leaf index shape")
    # Row bytes compare one integer leaf index per tree in the same order.
    paths = [row.tobytes() for row in leaves]
    seen = set(paths[len(large):])
    target = paths[:len(large)]
    corrected = [path for path, ok in zip(target, fixed) if ok]
    return dict(trees=leaves.shape[1], large_leaf_tuples=len(set(target)),
                added_leaf_tuples=len(seen), corrected_leaf_tuples=len(set(corrected)),
                corrected_leaf_matches=sum(path in seen for path in corrected),
                shared_corrected_tuples=len(set(corrected) & seen))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("csv", "split", "counters"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    args = parser.parse_args()
    runs = json.loads(args.counters.read_text())
    bench = runpy.run_path(str(HERE / "04_benchmark.py"))
    split = runpy.run_path(str(HERE / "18_fixed_control.py"))["split_data"]
    X, y, names, normal, target, tr, te, added = split(args.csv, args.split, False)
    V, rows = X.to_numpy(), np.sort(np.r_[tr, added])
    j = names.tolist().index("Normal")
    for seed in args.seeds:
        def record(arm, remove):
            result, = [r for r in runs if r["seed"] == seed and r["arm"] == arm
                       and set(r["removed"]) == set(remove)]
            return result

        original = record("base", [])["features"]
        both = ["tcp.ack", "tcp.seq"]
        if not set(both).issubset(original):
            raise ValueError("Check input ranking and package versions")
        # Count matches on the full ten inputs for each representation.
        for remove in ([], both[:1], both[1:], both):
            base, plus = record("base", remove), record("plus", remove)
            if base["target_fp"] != int(target.sum()) or base["features"] != plus["features"]:
                raise ValueError("Expected all large-group rows flagged at baseline with identical columns")
            fields = plus["features"]
            if len(set(fields)) != 10 or set(remove).intersection(fields):
                raise ValueError("Invalid feature list for this exclusion")
            keys = pd.MultiIndex.from_frame(X[fields])
            large, small = keys[te[target]], keys[added]
            cols = X.columns.get_indexer(fields)
            model = bench["build_sklearn"]("lgbm", {"n_estimators": 50, "num_leaves": 15}, seed, args.jobs)
            flag = model.fit(V[np.ix_(rows, cols)], y[rows]).predict(V[np.ix_(te, cols)]) != j
            corrected = large[~flag[target]]
            if (int(flag[normal[te]].sum()), len(corrected), len(corrected.unique())) != (
                    plus["total_fp"], plus["corrected"], plus["corrected_vectors"]):
                raise ValueError("Prediction counts differ from the supplied counter control")
            paths = leaf_counts(model, V, cols, te[target], added, ~flag[target])
            print(json.dumps(dict(seed=seed, excluded=remove, k=len(cols), fp=plus["total_fp"], **paths,
                large_unique=len(large.unique()), added_unique=len(small.unique()),
                shared_rows=int(large.isin(small).sum()), corrected=len(corrected),
                corrected_unique=len(corrected.unique()), unmatched_corrected=int((~corrected.isin(small)).sum()),
                added_matches=int(small.isin(corrected).sum()), training_matches=int(keys[tr].isin(corrected).sum()),
                test_attack_matches=int(keys[te[~normal[te]]].isin(corrected).sum()))))
        # Deletion only, retaining the order of the surviving original inputs.
        for remove in (both[:1], both[1:], both):
            cols = X.columns.get_indexer([f for f in original if f not in remove])
            model = bench["build_sklearn"]("lgbm", {"n_estimators": 50, "num_leaves": 15}, seed, args.jobs)
            flag = model.fit(V[np.ix_(rows, cols)], y[rows]).predict(V[np.ix_(te, cols)]) != j
            print(json.dumps(dict(seed=seed, excluded=remove, k=len(cols), fp=int(flag[normal[te]].sum()),
                                  missed=int((~flag & ~normal[te]).sum()))))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    main()
