"""Exploratory: which large normal connection in training covers which held-out one (IoT-23, one device).

    python 24_iot23_pairs.py --packets iot23_packets --set Somfy --out pairs.json --jobs 4

The five largest normal keys of the device leave the training set. The detector of 23_iot23_control.py is then
trained without them and with each one added. Repetition i uses fold i of the grouped split and seed i.
"""
import argparse
import json
from pathlib import Path
import runpy
import tempfile
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent


def main():
    sets = runpy.run_path(str(HERE / "23_iot23_control.py"))["SETS"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packets", type=Path, required=True)
    ap.add_argument("--set", choices=[s for s in sets if sets[s]], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    support = runpy.run_path(str(HERE / "22_iot23_support.py"))
    bench = runpy.run_path(str(HERE / "04_benchmark.py"))
    d, _ = support["load"](args.packets)
    d = d[(d.label != "Normal") | (d.scenario == sets[args.set])].reset_index(drop=True)
    X, keep = support["clean"](d)
    X, d = X[keep], d[keep].reset_index(drop=True)
    feats, X = list(X.columns), X.to_numpy()
    labels, groups = d.label.to_numpy(), d.key.to_numpy()
    names, y = np.unique(labels, return_inverse=True)
    normal, j = labels == "Normal", names.tolist().index("Normal")
    top = pd.Series(groups[normal]).value_counts().index[:5]
    large = [np.flatnonzero(groups == k) for k in top]
    if any(not normal[i].all() for i in large):
        raise SystemExit("A large key also carries attack rows")
    rest = np.flatnonzero(~np.isin(groups, top))
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        for rep, (a, b) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(rest, y[rest], groups[rest])):
            tr, other = rest[a], rest[b]
            rank = bench["feature_ranking"](X[tr], y[tr], rep, Path(tmp) / f"{rep}.json")
            for removed in ((), ("tcp.seq", "tcp.ack")):
                cols = [i for i in rank if feats[i] not in removed][:10]
                for k in range(-1, 5):
                    rows = tr if k < 0 else np.sort(np.r_[tr, large[k]])
                    # LightGBM needs consecutive class codes, and a small class can miss a fold
                    have, code = np.unique(y[rows], return_inverse=True)
                    model = bench["build_sklearn"]("lgbm", {"n_estimators": 50, "num_leaves": 15}, rep, args.jobs)
                    model.fit(X[np.ix_(rows, cols)], code)
                    flag = lambda i: have[model.predict(X[np.ix_(i, cols)])] != j if len(i) else np.zeros(0, bool)
                    runs.append(dict(rep=rep, removed=removed, added=k, normal_train=int(normal[rows].sum()),
                                     fp=[None if m == k else int(flag(large[m]).sum()) for m in range(5)],
                                     other_fp=int(flag(other[normal[other]]).sum()), other_normal=int(normal[other].sum()),
                                     missed_attacks=int((~flag(other[~normal[other]])).sum()), attacks=int((~normal[other]).sum())))
    args.out.write_text(json.dumps(dict(set=args.set, keys=list(top), rows=[len(i) for i in large], runs=runs), indent=1))
    for i, k in enumerate(top):
        print(args.set, i + 1, k.split(" ", 1)[1], len(large[i]))
    for removed in ((), ("tcp.seq", "tcp.ack")):
        print("FLAGGED % (mean of 5). Rows: key added to training. Columns: held-out key.", "without SEQ and ACK" if removed else "all features")
        for k in range(-1, 5):
            r = [x for x in runs if tuple(x["removed"]) == removed and x["added"] == k]
            print("  none" if k < 0 else f"  +{k + 1}  ", *("    --" if m == k else f"{100 * np.mean([x['fp'][m] for x in r]) / len(large[m]):6.1f}" for m in range(5)),
                  "| normal train", sorted({x["normal_train"] for x in r}), "missed", round(float(np.mean([x["missed_attacks"] for x in r])), 1))


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
