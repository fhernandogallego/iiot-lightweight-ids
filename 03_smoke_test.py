"""Prueba rápida de que datos y entorno funcionan, y primera línea base.

Entrena unos pocos modelos sobre los datos preparados y mide lo que necesitará
el artículo: F1 macro, recall por clase, tiempo de entrenamiento, latencia de
inferencia por muestra y tamaño del modelo serializado.

Uso:
    python 03_smoke_test.py --data DATA_DIR/processed/edgeiiot --out results/
    python 03_smoke_test.py --data ... --max-train 200000   # submuestra para ir rápido
"""

import argparse
import io
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def models(seed, n_jobs):
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "random_forest": RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=seed),
        # Sin lr bajo y min_child_weight=1 diverge en multiclase con clases separables
        "lightgbm": LGBMClassifier(n_estimators=300, learning_rate=0.05, min_child_weight=1.0,
                                   n_jobs=n_jobs, random_state=seed, verbose=-1),
    }


def split_xy(df):
    y = df["label_multi"].values
    X = df.drop(columns=["label_multi", "label_bin"])
    return X, y


def model_size_bytes(model):
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getbuffer().nbytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con train/test.parquet")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max-train", type=int, default=0, help="0 = usar todo train")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    data = Path(args.data)
    train = pd.read_parquet(data / "train.parquet")
    test = pd.read_parquet(data / "test.parquet")
    if args.max_train and len(train) > args.max_train:
        train, _ = train_test_split(train, train_size=args.max_train,
                                    stratify=train["label_multi"], random_state=args.seed)

    X_tr, y_tr = split_xy(train)
    X_te, y_te = split_xy(test)
    le = LabelEncoder().fit(np.concatenate([y_tr, y_te]))
    y_tr_enc, y_te_enc = le.transform(y_tr), le.transform(y_te)
    print(f"train {X_tr.shape} | test {X_te.shape} | clases {len(le.classes_)}")

    results = []
    for name, model in models(args.seed, args.n_jobs).items():
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr_enc)
        fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = model.predict(X_te)
        infer_s = time.perf_counter() - t0

        report = classification_report(y_te_enc, pred, target_names=le.classes_,
                                       output_dict=True, zero_division=0)
        res = {
            "model": name,
            "f1_macro": f1_score(y_te_enc, pred, average="macro"),
            "f1_weighted": f1_score(y_te_enc, pred, average="weighted"),
            "fit_seconds": fit_s,
            "inference_us_per_sample": 1e6 * infer_s / len(X_te),
            "model_size_kb": model_size_bytes(model) / 1024,
            "recall_per_class": {c: report[c]["recall"] for c in le.classes_},
        }
        results.append(res)
        print(f"{name:<14} F1-macro {res['f1_macro']:.4f} | fit {fit_s:7.1f}s | "
              f"inf {res['inference_us_per_sample']:7.2f} µs/muestra | {res['model_size_kb']:9.0f} KB")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fname = out / f"smoke_{data.name}.json"
    fname.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"resultados en {fname}")


if __name__ == "__main__":
    main()
