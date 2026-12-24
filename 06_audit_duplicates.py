#!/usr/bin/env python3
"""Auditoría de duplicados y filas ambiguas (sección de datos del artículo 1).

Para cada versión de la limpieza mide, sobre el CSV original SIN deduplicar:
  * cuántas filas son copias exactas de otra (mismas variables y misma etiqueta);
  * cuántas filas son AMBIGUAS: su vector de variables aparece también con otra etiqueta,
    así que ningún modelo puede acertarlas todas;
  * el clasificador mayoritario: asigna a cada vector su etiqueta más frecuente. Su accuracy es el
    máximo que puede alcanzar cualquier modelo con esas variables. Su F1 macro NO es un máximo: al
    no ser aditivo, otra asignación puede dar un F1 macro algo mayor.

Versiones de la limpieza:
  v3           la del artículo (02_prepare.py)
  v2           la anterior: conserva IdleTime (WUSTL) y las filas desplazadas (Edge-IIoTset)
  v1           la primera: además conserva http.request.version, udp.stream, tcp.ack_raw y checksums
  v3_puertos   v3 conservando los puertos
  con_ids      sin quitar ninguna columna (identificadores incluidos, en crudo): es lo que
               «ve» un trabajo que no elimina identificadores; su clasificador mayoritario
               se compara con el de v3 en la discusión del artículo (también sin las filas desplazadas)

    python 06_audit_duplicates.py --dataset edgeiiot --csv "$EDGE_CSV" --out results/audit_edgeiiot.json
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("prep", HERE / "02_prepare.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)

V2_ONLY = ["http.request.version", "udp.stream", "tcp.ack_raw", "tcp.checksum", "icmp.checksum"]


def audit(X, y):
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    df = pd.DataFrame({"h": h, "y": y.to_numpy()})
    n = len(df)
    exact_dup = int(df.duplicated().sum())
    labels_per_vec = df.groupby("h")["y"].nunique()
    ambiguous = df["h"].map(labels_per_vec).to_numpy() > 1
    # Clasificador mayoritario: etiqueta mayoritaria de cada vector (empates: la primera en orden alfabético)
    counts = df.groupby(["h", "y"]).size().rename("c").reset_index()
    counts = counts.sort_values(["h", "c", "y"], ascending=[True, False, True])
    majority = counts.drop_duplicates("h").set_index("h")["y"]
    oracle = df["h"].map(majority).to_numpy()

    per_class = {}
    for c, g in df.groupby("y"):
        idx = g.index.to_numpy()
        per_class[c] = {
            "rows": int(len(g)),
            "unique_vectors": int(g["h"].nunique()),
            "ambiguous_share": float(ambiguous[idx].mean()),
            "majority_recall": float((oracle[idx] == c).mean()),
        }
    return {
        "rows": n,
        "n_features": int(X.shape[1]),
        "exact_duplicates": exact_dup,
        "exact_duplicates_share": exact_dup / n,
        "unique_vectors": int(df["h"].nunique()),
        "ambiguous_rows": int(ambiguous.sum()),
        "ambiguous_share": float(ambiguous.mean()),
        "majority_accuracy_upper_bound": float((oracle == df["y"].to_numpy()).mean()),
        "majority_f1_macro": float(f1_score(df["y"], oracle, average="macro")),
        "per_class": per_class,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=prep.DATASETS)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = prep.DATASETS[args.dataset]
    v2 = dict(base, drop=[c for c in base["drop"] if c != "IdleTime"], require_time=False)
    versions = {"v3": (base, False), "v3_puertos": (base, True), "v2": (v2, False)}
    if args.dataset == "edgeiiot":
        versions["v1"] = (dict(v2, drop=[c for c in v2["drop"] if c not in V2_ONLY]), False)
    versions["con_ids"] = (dict(base, drop=[]), True)

    if args.dataset == "edgeiiot":
        versions["con_ids_full"] = (dict(base, drop=[], require_time=False), True)
    report = {"dataset": args.dataset, "versions": {}}
    for name, (cfg, keep_ports) in versions.items():
        X, y, *_ = prep.load(args.csv, cfg, keep_ports)
        if name in {"con_ids", "con_ids_full"}:
            # Sin codificar: encode() quitaría las columnas de texto con muchos valores
            # (direcciones, marcas de tiempo), que son justo los identificadores
            for c in X.columns:
                if not pd.api.types.is_numeric_dtype(X[c]):
                    X[c] = X[c].astype(str)
        else:
            X, *_ = prep.encode(X)
        r = audit(X, y)
        report["versions"][name] = r
        print(f"\n== {args.dataset} / {name}: {r['rows']:,} filas, {r['n_features']} variables")
        print(f"duplicados exactos {r['exact_duplicates_share']:.1%} | filas ambiguas {r['ambiguous_share']:.1%} | "
              f"mayoritario: accuracy {r['majority_accuracy_upper_bound']:.3f} (máximo), F1 macro {r['majority_f1_macro']:.3f}")
        print(f"  {'clase':<24}{'filas':>9}{'únicos':>9}{'ambiguas':>10}{'recall mayorit.':>16}")
        for c, p in sorted(r["per_class"].items(), key=lambda kv: kv[1]["majority_recall"]):
            print(f"  {c:<24}{p['rows']:>9,}{p['unique_vectors']:>9,}{p['ambiguous_share']:>10.1%}"
                  f"{p['majority_recall']:>16.3f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nguardado en {args.out}")


if __name__ == "__main__":
    main()
