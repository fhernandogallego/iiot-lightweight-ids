#!/usr/bin/env python3
"""Comprobaciones de los modelos que recomienda el artículo (árbol de 5 variables y LightGBM con 10).

    python 15_recommended_models.py --data DATA_DIR/processed/edgeiiot DATA_DIR/processed/edgeiiot_temporal \
                                    --rankings results/bench --out results/recommended

Para cada carpeta preparada escribe <out>/<carpeta>.json con:
  * F1 macro de cada modelo por semilla (la robustez de 04_benchmark.py solo cubre 10 y todas las variables);
  * F1 macro al quitar, antes de elegir las variables, los campos que pueden describir la sesión o la captura:
    tcp.seq y tcp.ack en Edge-IIoTset, sTtl y dTtl en WUSTL-IIoT-2021;
  * intervalos del 95 % (bootstrap de las filas de test, estratificado por clase, con la primera semilla) del F1
    macro y de las diferencias entre modelos. El remuestreo de cada clase se hace sobre los pares de
    predicciones, así que la comparación es emparejada.
El orden de las variables es el de 04_benchmark.py: usa <rankings>/ranking_<carpeta>_seed<s>.json o lo calcula.
"""
import argparse
import json
import runpy
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

warnings.filterwarnings("ignore", message="X does not have valid feature names")
bench = runpy.run_path(str(Path(__file__).with_name("04_benchmark.py")))

LGBM = {n: ("lgbm", {"n_estimators": t, "num_leaves": l}) for n, t, l in
        (("lgbm50x15", 50, 15), ("lgbm200x31", 200, 31), ("lgbm500x63", 500, 63))}
TREE = ("dtree", {"max_depth": 16})
MODELS = {"edgeiiot": {"tree16_k5": (*TREE, 5), "tree16_all": (*TREE, None), "lgbm50x15_k10": (*LGBM["lgbm50x15"], 10),
                       "lgbm500x63_k10": (*LGBM["lgbm500x63"], 10)},
          "wustl": {"tree16_k5": (*TREE, 5), "tree16_all": (*TREE, None), "lgbm50x15_k10": (*LGBM["lgbm50x15"], 10),
                    "lgbm200x31_k10": (*LGBM["lgbm200x31"], 10)}}
PAIRS = {"edgeiiot": [("lgbm50x15_k10", "tree16_k5"), ("lgbm500x63_k10", "lgbm50x15_k10")],
         "wustl": [("lgbm200x31_k10", "tree16_k5"), ("lgbm50x15_k10", "tree16_k5")]}
SUSPECT = {"edgeiiot": ("tcp.seq", "tcp.ack"), "wustl": ("sTtl", "dTtl")}


def macro_f1(conf):
    return float(np.mean(2 * np.diag(conf) / np.maximum(conf.sum(0) + conf.sum(1), 1)))


def bootstrap(y, pa, pb, n, seed=0):
    """IC del 95 % de F1(a), F1(b) y F1(a) - F1(b)."""
    c, rng = int(y.max()) + 1, np.random.default_rng(seed)
    rows = [np.where(y == k)[0] for k in range(c)]
    joint = [np.bincount(pa[i] * c + pb[i], minlength=c * c) / len(i) for i in rows]
    out = []
    for _ in range(n):
        t = np.array([rng.multinomial(len(i), p) for i, p in zip(rows, joint)]).reshape(c, c, c)
        a, b = macro_f1(t.sum(2)), macro_f1(t.sum(1))
        out.append((a, b, a - b))
    lo, hi = np.percentile(out, [2.5, 97.5], axis=0)
    return {k: [float(lo[i]), float(hi[i])] for i, k in enumerate(("a", "b", "diff"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="carpetas con train/test.parquet")
    ap.add_argument("--rankings", required=True, help="carpeta de resultados de 04_benchmark.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for d in map(Path, args.data):
        kind = d.name.split("_")[0]
        Xtr, ytr, feats = bench["load_split"](d, "train")
        Xte, yte, _ = bench["load_split"](d, "test")
        classes, y = np.unique(ytr, return_inverse=True)
        t = np.searchsorted(classes, yte)
        res = {"dataset": d.name, "seeds": args.seeds, "f1_macro": {}, "f1_macro_without": {},
               "removed": list(SUSPECT[kind]), "top5": {}, "top5_without": {}}
        first = {}
        for seed in args.seeds:
            rank = bench["feature_ranking"](Xtr, y, seed, Path(args.rankings) / f"ranking_{d.name}_seed{seed}.json")
            clean = [i for i in rank if feats[i] not in SUSPECT[kind]]
            res["top5"][seed], res["top5_without"][seed] = ([feats[i] for i in r[:5]] for r in (rank, clean))
            for name, (model, params, k) in MODELS[kind].items():
                for key, r in (("f1_macro", rank), ("f1_macro_without", clean)):
                    cols = r[:k] if k else r
                    m = bench["build_sklearn"](model, params, seed, args.n_jobs).fit(Xtr[:, cols], y)
                    pred = m.predict(Xte[:, cols])
                    res[key].setdefault(name, []).append(float(f1_score(t, pred, average="macro")))
                    if key == "f1_macro" and seed == args.seeds[0]:
                        first[name] = pred
        res["bootstrap_95"] = {f"{a} - {b}": bootstrap(t, first[a], first[b], args.resamples) for a, b in PAIRS[kind]}
        (out / f"{d.name}.json").write_text(json.dumps(res, indent=1))
        for name in MODELS[kind]:
            print(f"{d.name:<20} {name:<15} F1 macro {np.mean(res['f1_macro'][name]):.4f} | "
                  f"sin {'/'.join(SUSPECT[kind])} {np.mean(res['f1_macro_without'][name]):.4f}", flush=True)
        for pair, v in res["bootstrap_95"].items():
            print(f"{d.name:<20} IC95 {pair}: [{v['diff'][0]:+.4f}, {v['diff'][1]:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
