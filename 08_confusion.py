#!/usr/bin/env python3
"""Matrices de confusión de las configuraciones que se discuten en el artículo 1.

Entrena con todas las variables, en las mismas particiones y con las mismas semillas que
04_benchmark.py, y SUMA las matrices de confusión de las 5 semillas (filas = clase real,
columnas = clase predicha). Sirve para decir qué clases se confunden entre sí.

    python 08_confusion.py --data "$PROC/edgeiiot" --out results/confusion_edgeiiot.json

Modelos: árbol sin límite de profundidad, árbol de profundidad 16 y LightGBM 500×63
(el mejor en los dos datasets).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bench", HERE / "04_benchmark.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

MODELS = [
    ("dtree", {"max_depth": None}),
    ("dtree", {"max_depth": 16}),
    ("lgbm", {"n_estimators": 500, "num_leaves": 63}),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con train/val/test.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    X_tr, y_tr, _ = bench.load_split(args.data, "train")
    X_va, y_va, _ = bench.load_split(args.data, "val")
    X_te, y_te, _ = bench.load_split(args.data, "test")
    le = LabelEncoder().fit(np.concatenate([y_tr, y_va, y_te]))
    classes = [str(c) for c in le.classes_]
    y_tr_enc, y_te_enc = le.transform(y_tr), le.transform(y_te)
    labels = list(range(len(classes)))

    report = {"dataset": Path(args.data).name, "classes": classes, "seeds": args.seeds,
              "n_test": int(len(y_te)), "models": {}}
    for model, params in MODELS:
        name = f"{model} {json.dumps(params, sort_keys=True)}"
        total = np.zeros((len(classes), len(classes)), dtype=np.int64)
        f1s = []
        for seed in args.seeds:
            m = bench.build_sklearn(model, params, seed, args.n_jobs).fit(X_tr, y_tr_enc)
            pred = m.predict(X_te)
            total += confusion_matrix(y_te_enc, pred, labels=labels)
            f1s.append(f1_score(y_te_enc, pred, average="macro"))
        report["models"][name] = {"confusion_sum": total.tolist(), "f1_macro_mean": float(np.mean(f1s))}
        print(f"\n== {report['dataset']} | {name} | F1 macro medio {np.mean(f1s):.4f}")
        # Las confusiones más frecuentes (fuera de la diagonal), en % de la clase real
        off = [(total[i, j] / total[i].sum(), classes[i], classes[j], total[i, j])
               for i in labels for j in labels if i != j and total[i, j] > 0]
        for share, real, pred_c, n in sorted(off, reverse=True)[:8]:
            print(f"  {real:<24} -> {pred_c:<24} {share:6.1%} ({n} filas en {len(args.seeds)} semillas)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nguardado en {args.out}")


if __name__ == "__main__":
    main()
