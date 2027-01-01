"""Fixed-test control of 18 and 19 repeated on IoT-23 packets, with leaf counts.

    python 23_iot23_control.py --packets iot23_packets --set Echo --out echo.json --jobs 4

Sets: All (three largest normal keys held out of training) or one benign device, Hue, Echo or Somfy (largest keys
that reach 95% of its normal rows, at least two). The largest key is the test target and the second is the one
added. Attacks always come from the six malware captures. Fold 0 of a grouped split is the rest of the test. Use --fold 1 to 4 for the
sensitivity check with the other folds.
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
SETS = {"All": None, "Hue": "CTU-Honeypot-Capture-4-1", "Echo": "CTU-Honeypot-Capture-5-1", "Somfy": "CTU-Honeypot-Capture-7-1"}
REMOVED = ((), ("tcp.ack",), ("tcp.seq",), ("tcp.seq", "tcp.ack"))


def leaf_tuples(model, V):
    out = []
    for i in range(0, len(V), 50000):
        leaves = model.booster_.predict(V[i:i + 50000], pred_leaf=True).astype(np.uint8)
        out += [r.tobytes() for r in leaves]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packets", type=Path, required=True)
    ap.add_argument("--set", choices=SETS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--fold", type=int, choices=range(5), default=0)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Output already exists. Choose a new --out path.")
    support = runpy.run_path(str(HERE / "22_iot23_support.py"))
    bench = runpy.run_path(str(HERE / "04_benchmark.py"))
    d, _ = support["load"](args.packets)
    if SETS[args.set]:
        d = d[(d.label != "Normal") | (d.scenario == SETS[args.set])].reset_index(drop=True)
    X, keep = support["clean"](d)
    X, d = X[keep], d[keep].reset_index(drop=True)
    feats, X = list(X.columns), X.to_numpy()
    labels, groups = d.label.to_numpy(), d.key.to_numpy()
    names, y = np.unique(labels, return_inverse=True)
    normal, j = labels == "Normal", names.tolist().index("Normal")
    size = pd.Series(groups[normal]).value_counts()
    n_dom = 3 if args.set == "All" else max(2, int((size.cumsum() / size.sum() < 0.95).sum()) + 1)
    dominant = list(size.index[:n_dom])
    is_dom = normal & np.isin(groups, dominant)
    # A key may carry normal and attack rows, which the grouped split below keeps together
    if np.isin(groups[~normal], dominant).any():
        raise SystemExit("A dominant key also carries attack rows")
    target, added = np.flatnonzero(groups == dominant[0]), np.flatnonzero(groups == dominant[1])
    rest = np.flatnonzero(~is_dom)
    a, b = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(rest, y[rest], groups[rest]))[args.fold]
    tr, other = rest[a], rest[b]
    te = np.r_[target, other]
    hit = np.r_[np.ones(len(target), bool), np.zeros(len(other), bool)]
    benign = normal[te]
    assert not set(groups[te]) & set(groups[np.r_[tr, added]])
    missing = sorted(set(names) - set(names[y[tr]]))
    # LightGBM needs consecutive class codes, and a class with few keys can miss a fold
    have = np.unique(y[tr])
    info = dict(set=args.set, fold=args.fold, rows=len(y), normal=int(normal.sum()), dominant={k: int(size[k]) for k in dominant},
                train=len(tr), normal_train=int(normal[tr].sum()), test=len(te), normal_test=int(benign.sum()), target=len(target),
                added=len(added), labels=dict(zip(names.tolist(), np.bincount(y).tolist())), labels_missing_in_train=missing)
    print(json.dumps(info, indent=1), flush=True)
    runs, more = [], np.sort(np.r_[tr, added])
    with tempfile.TemporaryDirectory() as tmp:
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            rank = bench["feature_ranking"](X[tr], y[tr], seed, Path(tmp) / f"{seed}.json")
            arms = (("base", tr), ("plus", more), ("plus113", np.sort(np.r_[tr, rng.choice(added, min(113, len(added)), replace=False)])),
                    ("repeat", np.sort(np.r_[tr, rng.choice(tr[normal[tr]], len(added))])))
            for removed in REMOVED:
                cols, base = [i for i in rank if feats[i] not in removed][:10], None
                for arm, rows in arms:
                    model = bench["build_sklearn"]("lgbm", {"n_estimators": 50, "num_leaves": 15}, seed, args.jobs)
                    flag = have[model.fit(X[np.ix_(rows, cols)], np.searchsorted(have, y[rows])).predict(X[np.ix_(te, cols)])] != j
                    base = flag if base is None else base
                    r = dict(seed=seed, removed=removed, arm=arm, normal_train=int(normal[rows].sum()), features=[feats[i] for i in cols],
                             target_fp=int(flag[hit].sum()), other_fp=int(flag[benign & ~hit].sum()),
                             missed_attacks=int((~benign & ~flag).sum()))
                    if arm == "plus":
                        V = X[np.ix_(target, cols)]
                        fixed = (base & ~flag)[hit]
                        vec = pd.util.hash_pandas_object(pd.DataFrame(V), index=False).to_numpy()
                        path, seen = np.array(leaf_tuples(model, V), dtype=object), set(leaf_tuples(model, X[np.ix_(added, cols)]))
                        r.update(corrected=int(fixed.sum()), target_vectors=len(np.unique(vec)), corrected_vectors=len(np.unique(vec[fixed])),
                                 target_leaves=len(set(path)), corrected_leaves=len(set(path[fixed])), added_leaves=len(seen),
                                 corrected_sharing_leaves=int(sum(p in seen for p in path[fixed])))
                    runs.append(r)
                    print(seed, "+".join(removed) or "none", arm, *(f"{k}={v}" for k, v in r.items()
                          if k not in ("seed", "removed", "arm", "features", "normal_train")), flush=True)
    args.out.write_text(json.dumps(dict(info=info, runs=runs), indent=1))
    m = {a: np.mean([r["target_fp"] for r in runs if r["arm"] == a and not r["removed"]]) for a in ("base", "plus", "plus113", "repeat")}
    ok = m["base"] >= 0.5 * len(target) and m["plus"] <= 0.5 * m["base"] and m["repeat"] > 0.9 * m["base"]
    print("MEAN FALSE ALARMS ON TARGET", m, "of", len(target), "| EFFECT REPRODUCED:", bool(ok))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    main()
