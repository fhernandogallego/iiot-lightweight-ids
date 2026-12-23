#!/usr/bin/env python3
"""Ajustes por defecto que fallan sin avisar (comprobación con una semilla; F1 macro en test).

  * LightGBM y XGBoost con su tasa de aprendizaje por defecto (y el min_child_weight de LightGBM).
  * MLP (256, 128) sin la transformación logarítmica ni el recorte de la entrada, en fp32 y en int8.

    python 13_default_settings.py --model lgbm --data "$PROC/wustl" --out results/defaults_wustl_lgbm.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bench", HERE / "04_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["lgbm", "xgb", "mlp"],
                    help="uno por proceso: en macOS, las tres librerías pueden bloquearse si se cargan juntas")
    ap.add_argument("--data", required=True, help="carpeta con train/val/test.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    (X_tr, y_tr, _), (X_va, y_va, _), (X_te, y_te, _) = (bench.load_split(args.data, s) for s in ("train", "val", "test"))
    le = LabelEncoder().fit(np.concatenate([y_tr, y_va, y_te]))
    y_tr, y_va, y_te = le.transform(y_tr), le.transform(y_va), le.transform(y_te)
    res = {}

    def score(name, pred):
        res[name] = float(f1_score(y_te, pred, average="macro"))
        print(f"{name:<34} F1 macro {res[name]:.4f}")

    common = {"random_state": args.seed, "n_jobs": args.n_jobs}
    if args.model == "lgbm":
        from lightgbm import LGBMClassifier
        params = {"n_estimators": 200, "num_leaves": 31}
        default = LGBMClassifier(verbose=-1, **params, **common)
    elif args.model == "xgb":
        from xgboost import XGBClassifier
        params = {"n_estimators": 200, "max_depth": 6}
        default = XGBClassifier(tree_method="hist", **params, **common)
    if args.model != "mlp":
        score(f"{args.model}, por defecto", default.fit(X_tr, y_tr).predict(X_te))
        score(f"{args.model}, ajustes del artículo",
              bench.build_sklearn(args.model, params, args.seed, args.n_jobs).fit(X_tr, y_tr).predict(X_te))
    else:
        for name, transform, limit in (("mlp, con log y recorte", bench.signed_log1p, bench.INPUT_CLIP),
                                       ("mlp, sin log ni recorte", lambda X: X.astype(np.float32), np.inf)):
            bench.signed_log1p, bench.INPUT_CLIP = transform, limit
            net = bench.TorchClassifier("mlp", {"hidden": [256, 128]}, X_tr.shape[1], len(le.classes_), args.seed)
            net.fit(X_tr, y_tr, X_va, y_va)
            score(name + ", fp32", net.predict(X_te))
            q = net.quantized()
            if q is not None:
                score(name + ", int8", q.predict(X_te))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"data": Path(args.data).name, "seed": args.seed, "f1_macro": res},
                                         indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
