"""Paired Edge-IIoTset control. Freeze with scikit-learn 1.7.2, then fit on SCAYLE.

Run --freeze once with --csv and --split. Omit --freeze and add --out for fitting.
The split contains membership bits and a checksum, never packets or predictions.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def split_data(csv, split, freeze):
    code = runpy.run_path(str(HERE / "16_connection_split.py"))
    X, labels, groups = code["dataset"]("edgeiiot", csv)
    names, y = np.unique(labels, return_inverse=True)
    normal = labels == "Normal"
    counts = pd.Series(groups[normal]).value_counts()
    big, small = counts.index[:2]
    check(counts.iloc[:2].tolist() == [3980, 113] and len(X) == 58595, "Unexpected support")
    check(all(":5900" in k for k in (big, small)), "Unexpected port keys")
    added = np.flatnonzero(groups == small)
    check(len(added) == 113 and normal[added].all(), "Mixed minor key")
    digest = hashlib.sha256()
    digest.update(X.to_numpy(dtype="<f4").tobytes())
    for col in (X.columns, labels, groups):
        digest.update("\n".join(col).encode())
    if freeze:
        check(sklearn.__version__ == "1.7.2", "Freeze under scikit-learn 1.7.2")
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, groups))
        check([len(tr) for tr, _ in folds] == [51197, 41999, 48708, 41393, 51083],
              "Original grouped run not reproduced")
        mask = np.zeros(len(y), dtype=bool)
        mask[folds[3][1]] = True
        with split.open("xb") as file:
            file.write(digest.digest() + np.packbits(mask).tobytes())
    blob = split.read_bytes()
    check(blob[:32] == digest.digest() and len(blob) == 32 + (len(y)+7)//8,
          "Data, encoding or group order differs from frozen split")
    mask = np.unpackbits(np.frombuffer(blob[32:], dtype=np.uint8))[:len(y)].astype(bool)
    tr = np.flatnonzero(~mask)
    te = np.flatnonzero(mask & (groups != small))
    check(mask[added].all() and len(tr) == 41393 and normal[tr].sum() == 59, "Unexpected base")
    check(len(te) == 17089 and normal[te].sum() == 3995 and (groups[te] == big).sum() == 3980,
          "Unexpected fixed test")
    check(not set(groups[te]).intersection(groups[~mask | (groups == small)]), "Key overlap")
    check(len(np.unique(y[tr])) == len(names), "Training label missing")
    print("Fixed train/test", len(tr), len(te), "normal train/test", normal[tr].sum(), normal[te].sum())
    print("Test distribution", dict(zip(*np.unique(labels[te], return_counts=True))), flush=True)
    return X, y, names, normal, groups[te] == big, tr, te, added


def run(args):
    X, y, names, normal, target, tr, te, added = split_data(args.csv, args.split, args.freeze)
    if args.freeze or args.check:
        return
    import lightgbm
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    bench = runpy.run_path(str(HERE / "04_benchmark.py"))
    features, X = list(X.columns), X.to_numpy()
    truth = y[te]
    benign = normal[te]
    j = names.tolist().index("Normal")
    summary = {"versions": [sys.version, sklearn.__version__, lightgbm.__version__,
                            pd.__version__, np.__version__], "classes": names.tolist(),
               "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
               "test": len(te), "normal": int(benign.sum()), "target": int(target.sum()), "runs": []}
    more = np.sort(np.r_[tr, added])
    for seed in range(5):
        common = bench["feature_ranking"](X[tr], y[tr], seed, out / f"base_{seed}.json")[:10]
        rerank = bench["feature_ranking"](X[more], y[more], seed, out / f"plus_{seed}.json")[:10]
        placebo = np.sort(np.r_[tr, np.random.default_rng(seed).choice(tr[normal[tr]], len(added))])
        ref = None
        for arm, index, cols in (("base", tr, common), ("plus", more, common),
                                 ("repeat", placebo, common), ("rerank", more, rerank)):
            check(not np.intersect1d(index, te).size, "Test row leakage")
            model = bench["build_sklearn"]("lgbm", {"n_estimators": 50, "num_leaves": 15},
                                           seed, args.jobs)
            model.fit(X[np.ix_(index, cols)], y[index])
            p = model.predict(X[np.ix_(te, cols)])
            flag = p != j
            if ref is None:
                ref = flag.copy()
            line = dict(seed=seed, arm=arm, train=len(index), normal_train=int(normal[index].sum()),
                        features=[features[c] for c in cols],
                        target_fp=int(flag[target].sum()), other_fp=int(flag[benign & ~target].sum()),
                        corrected=int((target & ref & ~flag).sum()), introduced=int((target & ~ref & flag).sum()),
                        missed_attacks=int((~benign & ~flag).sum()), macro_f1=f1_score(truth,p,average="macro"),
                        matrix=confusion_matrix(truth,p,labels=np.arange(len(names))).tolist())
            summary["runs"].append(line)
            print(seed,arm,line["target_fp"],line["other_fp"],line["missed_attacks"],flush=True)
        (out/"progress.json").write_text(json.dumps(summary,indent=2))
    (out/"progress.json").rename(out/"control.json")
    print("A1_FIXED_OK", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore",message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--freeze", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not (args.out or args.check or args.freeze):
        parser.error("--out required for training")
    run(args)
