"""Benchmark precisión–coste del artículo 1.

Para cada familia de modelos recorre variantes de tamaño (el eje de «compresión»),
subconjuntos de variables (selección por información mutua) y semillas, y guarda una
línea JSON por ejecución con métricas de detección y de coste.

Uso:
    python 04_benchmark.py --data DATA_DIR/processed/edgeiiot --family forest --out results/bench
    python 04_benchmark.py --data ... --family nn --seeds 0 1 2 3 4 --max-train 200000

Familias: linear, tree, forest, boosting, nn (ver FAMILIES).

Decisiones de medida (van a la metodología):
  * Métricas de detección sobre test. val se usa para la parada temprana de las redes y para
    f1_macro_val, con el que 05_analyze.py elige la mejor configuración de cada familia (no con test).
  * Latencia medida en CPU con 1 hilo, para emular un nodo de borde: por lotes
    (µs/muestra) y muestra a muestra (mediana de 200 llamadas).
  * Tamaño = bytes del modelo serializado (joblib o state_dict de PyTorch), en KiB. El state_dict no
    incluye la media y la desviación de la entrada (2 valores por variable).
  * fit_seconds no incluye la cuantización: mlp_int8 lleva el tiempo del MLP del que sale.
  * El ranking de variables se calcula solo con train.
  * Si se repite el comando, salta las ejecuciones que ya estén en el .jsonl.
"""

import argparse
import io
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

FAMILIES = {
    "linear": [("logreg", {})],
    "tree": [("dtree", {"max_depth": d}) for d in (8, 16, None)],
    "forest": [("rf", {"n_estimators": n, "max_depth": d}) for n, d in ((10, 12), (50, None), (100, None))]
              + [("extratrees", {"n_estimators": 100})],
    "boosting": [("lgbm", {"n_estimators": n, "num_leaves": l}) for n, l in ((50, 15), (200, 31), (500, 63))]
                + [("xgb", {"n_estimators": 200, "max_depth": 6})],
    "nn": [("mlp", {"hidden": h}) for h in ((32,), (64, 32), (256, 128))]
          + [("cnn1d", {"channels": c}) for c in (16, 32)],
}
K_VALUES = [None, 20, 10, 5]   # None = todas las variables
MI_SUBSAMPLE = 50_000
LATENCY_BATCH = 20_000
LATENCY_SINGLE_CALLS = 200
INPUT_CLIP = 10.0              # recorte tras estandarizar, para las redes


# --------------------------------------------------------------------------- datos

def load_split(data_dir, name):
    df = pd.read_parquet(Path(data_dir) / f"{name}.parquet")
    y = df["label_multi"].to_numpy()
    X = df.drop(columns=["label_multi", "label_bin"])
    return X.to_numpy(dtype=np.float32), y, list(X.columns)


def stratified_subsample(X, y, n, seed):
    if not n or len(y) <= n:
        return X, y
    X_s, _, y_s, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X_s, y_s


def feature_ranking(X, y, seed, cache_path):
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    X_s, y_s = stratified_subsample(X, y, MI_SUBSAMPLE, seed)
    mi = mutual_info_classif(X_s, y_s, random_state=seed)
    ranking = [int(i) for i in np.argsort(-mi)]
    cache_path.write_text(json.dumps(ranking))
    return ranking


# --------------------------------------------------------------------------- modelos

def build_sklearn(model, params, seed, n_jobs):
    if model == "logreg":
        # Misma transformación de entrada que las redes (los modelos de árboles no la necesitan)
        return make_pipeline(FunctionTransformer(signed_log1p), StandardScaler(),
                             LogisticRegression(max_iter=2000))
    if model == "dtree":
        return DecisionTreeClassifier(random_state=seed, **params)
    if model == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **params)
    if model == "extratrees":
        return ExtraTreesClassifier(random_state=seed, n_jobs=n_jobs, **params)
    if model == "lgbm":
        from lightgbm import LGBMClassifier
        # Con los valores por defecto (lr=0.1, min_child_weight=1e-3) el softmax multiclase
        # diverge en estos datos: el hessiano se anula en clases separables y las hojas explotan
        # (F1 macro < 0,5 en WUSTL; 0,97 con estos dos ajustes)
        return LGBMClassifier(random_state=seed, n_jobs=n_jobs, verbose=-1,
                              learning_rate=0.05, min_child_weight=1.0, **params)
    if model == "xgb":
        from xgboost import XGBClassifier
        # Mismo problema que LightGBM con lr=0.3 por defecto (F1 macro 0,70 en WUSTL; 0,97 con lr=0.1)
        return XGBClassifier(random_state=seed, n_jobs=n_jobs, tree_method="hist",
                             learning_rate=0.1, **params)
    raise ValueError(model)


def sklearn_size_bytes(model):
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getbuffer().nbytes


def signed_log1p(X):
    """sign(x)·log(1+|x|). Los datos tienen variables de hasta ~4·10⁹ (bytes, tasas,
    números de secuencia); sin esto, la estandarización deja atípicos enormes que
    desestabilizan las redes y arruinan la cuantización int8 (F1 macro 0,02 en Edge-IIoTset)."""
    return np.sign(X) * np.log1p(np.abs(X))


class TorchClassifier:
    """MLP o CNN-1D sobre variables tabulares, con log con signo, estandarización y recorte internos."""

    def __init__(self, model, params, n_features, n_classes, seed,
                 epochs=30, batch_size=1024, lr=1e-3, patience=3):
        import torch
        from torch import nn
        self.torch, self.nn = torch, nn
        torch.manual_seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.epochs, self.batch_size, self.lr, self.patience = epochs, batch_size, lr, patience

        if model == "mlp":
            layers, d = [], n_features
            for h in params["hidden"]:
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.1)]
                d = h
            layers.append(nn.Linear(d, n_classes))
            self.net = nn.Sequential(*layers)
        elif model == "cnn1d":
            c = params["channels"]
            self.net = nn.Sequential(
                nn.Unflatten(1, (1, n_features)),
                nn.Conv1d(1, c, 3, padding=1), nn.ReLU(),
                nn.Conv1d(c, 2 * c, 3, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                nn.Linear(2 * c, n_classes),
            )
        else:
            raise ValueError(model)

    def _tensor(self, X):
        Z = (signed_log1p(X) - self.mu) / self.sigma
        return self.torch.from_numpy(np.clip(Z, -INPUT_CLIP, INPUT_CLIP).astype(np.float32))

    def fit(self, X, y, X_val, y_val):
        torch = self.torch
        L = signed_log1p(X)
        self.mu = L.mean(axis=0)
        self.sigma = L.std(axis=0) + 1e-6
        Xt, yt = self._tensor(X), torch.from_numpy(y.astype(np.int64))
        Xv, yv = self._tensor(X_val).to(self.device), torch.from_numpy(y_val.astype(np.int64)).to(self.device)
        self.net.to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = self.nn.CrossEntropyLoss()
        best, best_state, bad = np.inf, None, 0
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[idx].to(self.device)), yt[idx].to(self.device))
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.net(Xv), yv).item()
            if val_loss < best - 1e-4:
                best, bad = val_loss, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.to("cpu").eval()
        return self

    def predict(self, X):
        with self.torch.no_grad():
            return self.net(self._tensor(X)).argmax(1).numpy()

    def quantized(self):
        """Copia con cuantización dinámica int8 de las capas lineales (None si no hay motor)."""
        import copy
        import warnings
        torch = self.torch
        engines = [e for e in ("x86", "fbgemm", "qnnpack") if e in torch.backends.quantized.supported_engines]
        if not engines:
            print("[aviso] PyTorch sin motor de cuantización: se omite mlp_int8")
            return None
        torch.backends.quantized.engine = engines[0]
        q = copy.copy(self)
        n = self.n_params()
        q.n_params = lambda: n   # las capas cuantizadas no exponen parameters()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                q.net = torch.ao.quantization.quantize_dynamic(
                    copy.deepcopy(self.net), {self.nn.Linear}, dtype=torch.qint8)
            except (RuntimeError, AttributeError) as e:
                print(f"[aviso] cuantización int8 no disponible ({e}): se omite mlp_int8")
                return None
        return q

    def size_bytes(self):
        buf = io.BytesIO()
        self.torch.save(self.net.state_dict(), buf)
        return buf.getbuffer().nbytes

    def n_params(self):
        return int(sum(p.numel() for p in self.net.parameters()))


# --------------------------------------------------------------------------- medidas

def single_thread(model):
    """Pone a 1 hilo los modelos que tienen n_jobs (la latencia se mide como en un nodo de borde)."""
    if hasattr(model, "set_params") and "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    return model


def latency(predict, X, seed):
    rng = np.random.default_rng(seed)
    Xb = X[:LATENCY_BATCH]
    t0 = time.perf_counter()
    predict(Xb)
    batch_us = 1e6 * (time.perf_counter() - t0) / len(Xb)
    times = []
    for i in rng.integers(0, len(X), LATENCY_SINGLE_CALLS):
        row = X[i:i + 1]
        t0 = time.perf_counter()
        predict(row)
        times.append(time.perf_counter() - t0)
    return batch_us, 1e6 * float(np.median(times))


def detection_metrics(y_true, y_pred, classes):
    report = classification_report(y_true, y_pred, labels=range(len(classes)), target_names=classes,
                                   output_dict=True, zero_division=0)
    res = {
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "accuracy": accuracy_score(y_true, y_pred),
        "recall_per_class": {c: report[c]["recall"] for c in classes},
        "f1_per_class": {c: report[c]["f1-score"] for c in classes},
    }
    normal = [i for i, c in enumerate(classes) if c.lower() == "normal"]
    if normal:
        true_att, pred_att = y_true != normal[0], y_pred != normal[0]
        res["detection_rate"] = float((true_att & pred_att).sum() / max(true_att.sum(), 1))
        res["false_positive_rate"] = float((~true_att & pred_att).sum() / max((~true_att).sum(), 1))
    return res


# --------------------------------------------------------------------------- bucle

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con train/val/test.parquet")
    ap.add_argument("--family", required=True, choices=FAMILIES)
    ap.add_argument("--out", default="results/bench")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, nargs="+", default=None, help="tamaños de subconjunto (0 = todas)")
    ap.add_argument("--max-train", type=int, default=0, help="0 = usar todo train")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--models", nargs="+", default=None,
                    help="solo estos modelos de la familia (p. ej. --models mlp)")
    args = ap.parse_args()

    data_dir = Path(args.data)
    dataset = data_dir.name
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / f"{dataset}_{args.family}.jsonl"
    done = set()
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["variant"], r["k"], r["seed"]))

    X_tr_all, y_tr_all, features = load_split(data_dir, "train")
    X_va, y_va, _ = load_split(data_dir, "val")
    X_te, y_te, _ = load_split(data_dir, "test")
    le = LabelEncoder().fit(y_tr_all)
    classes = [str(c) for c in le.classes_]
    y_va_enc, y_te_enc = le.transform(y_va), le.transform(y_te)

    if args.family == "nn":
        import torch
        train_threads = args.n_jobs if args.n_jobs > 0 else torch.get_num_threads()
        torch.set_num_threads(train_threads)

    k_values = [None if k == 0 else k for k in args.k] if args.k else K_VALUES
    k_values = sorted({k if k is None or k < len(features) else None for k in k_values},
                      key=lambda k: -1 if k is None else k)

    for seed in args.seeds:
        X_tr, y_tr = stratified_subsample(X_tr_all, y_tr_all, args.max_train, seed)
        y_tr_enc = le.transform(y_tr)
        ranking = feature_ranking(X_tr, y_tr_enc, seed, out / f"ranking_{dataset}_seed{seed}.json")

        for model_name, params in FAMILIES[args.family]:
            if args.models and model_name not in args.models:
                continue
            for k in k_values:
                variant = json.dumps(params, sort_keys=True)
                cols = ranking if k is None else ranking[:k]
                k_label = len(features) if k is None else k
                names = [model_name] + (["mlp_int8"] if model_name == "mlp" else [])
                if all((n, variant, k_label, seed) in done for n in names):
                    continue

                Xtr, Xva, Xte = X_tr[:, cols], X_va[:, cols], X_te[:, cols]
                t0 = time.perf_counter()
                if args.family == "nn":
                    model = TorchClassifier(model_name, params, len(cols), len(classes), seed)
                    model.fit(Xtr, y_tr_enc, Xva, y_va_enc)
                else:
                    model = build_sklearn(model_name, params, seed, args.n_jobs).fit(Xtr, y_tr_enc)
                fit_s = time.perf_counter() - t0

                fitted = [(model_name, model)]
                if model_name == "mlp":
                    q = model.quantized()
                    if q is not None:
                        fitted.append(("mlp_int8", q))

                for name, m in fitted:
                    if (name, variant, k_label, seed) in done:
                        continue
                    pred = m.predict(Xte)
                    f1_val = float(f1_score(y_va_enc, m.predict(Xva), average="macro"))
                    if args.family == "nn":
                        torch.set_num_threads(1)
                        batch_us, single_us = latency(m.predict, Xte, seed)
                        size, n_params = m.size_bytes(), m.n_params()
                    else:
                        with threadpool_limits(1):
                            batch_us, single_us = latency(single_thread(m).predict, Xte, seed)
                        size, n_params = sklearn_size_bytes(m), None

                    row = {
                        "dataset": dataset, "family": args.family, "model": name, "variant": variant,
                        "k": k_label, "seed": seed, "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
                        **detection_metrics(y_te_enc, pred, classes),
                        "f1_macro_val": f1_val,
                        "fit_seconds": fit_s,
                        "latency_batch_us": batch_us, "latency_single_us": single_us,
                        "size_kb": size / 1024, "n_params": n_params,
                        "device_fit": getattr(m, "device", "cpu"),
                        "host": platform.node(), "timestamp": datetime.now().isoformat(timespec="seconds"),
                    }
                    with out_file.open("a") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(f"[{dataset}|seed {seed}] {name:<10} {variant:<38} k={k_label:<3} "
                          f"F1m {row['f1_macro']:.4f} | fit {fit_s:7.1f}s | "
                          f"{batch_us:8.2f} µs/m (lote) | {single_us:8.1f} µs (1) | {row['size_kb']:9.1f} KB",
                          flush=True)
                if args.family == "nn":
                    torch.set_num_threads(train_threads)

    print(f"resultados en {out_file}")


if __name__ == "__main__":
    main()
