#!/usr/bin/env python3
"""F1 macro al quitar variables que pueden describir la sesión o la captura y no el ataque.

    python 14_feature_ablation.py --data DATA_DIR/processed_v3/edgeiiot DATA_DIR/processed_v3/edgeiiot_temporal \
                                  --out results/ablation_edgeiiot.json

Edge-IIoTset: número de secuencia TCP, número de confirmación TCP, secuencia ICMP y campos DNS/UDP,
por separado y todos a la vez. WUSTL-IIoT-2021: tiempo de vida (TTL) de origen y destino.
Entrena un árbol de profundidad 16 y LightGBM (200 árboles, 31 hojas) con 5 semillas, con los ajustes
de 04_benchmark.py. Las filas y las particiones son las mismas en todos los casos: no se vuelve a
deduplicar, así que al quitar variables aparecen filas repetidas y más filas ambiguas.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", message="X does not have valid feature names")

GROUPS = {
    "edgeiiot": {"none": [], "tcp.seq": ["tcp.seq"], "tcp.ack": ["tcp.ack"], "icmp.seq_le": ["icmp.seq_le"],
                 "dns+udp": ["dns.", "udp."],
                 "all": ["tcp.seq", "tcp.ack", "icmp.seq_le", "dns.", "udp."]},
    "wustl": {"none": [], "ttl": ["sTtl", "dTtl"]},
}


def models(seed, n_jobs):
    return {"dtree16": DecisionTreeClassifier(max_depth=16, random_state=seed),
            "lgbm200x31": LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05, min_child_weight=1.0,
                                         random_state=seed, n_jobs=n_jobs, verbose=-1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="carpetas con train/test.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()
    rows = []
    for d in map(Path, args.data):
        tr, te = (pd.read_parquet(d / f"{s}.parquet") for s in ("train", "test"))
        for group, prefixes in GROUPS[d.name.split("_")[0]].items():
            cols = [c for c in tr if not c.startswith("label_") and not c.startswith(tuple(prefixes))]
            f1 = {}
            for seed in args.seeds:
                for name, m in models(seed, args.n_jobs).items():
                    m.fit(tr[cols].to_numpy(np.float32), tr["label_multi"])
                    pred = m.predict(te[cols].to_numpy(np.float32))
                    f1.setdefault(name, []).append(float(f1_score(te["label_multi"], pred, average="macro")))
            for name, v in f1.items():
                rows.append({"dataset": d.name, "removed": group, "n_features": len(cols), "model": name,
                             "f1_macro_mean": float(np.mean(v)), "f1_macro": v})
                print(f"{d.name:<20} sin {group:<12} ({len(cols)} var.) {name:<11} F1 macro {np.mean(v):.4f}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))
    print(f"guardado en {out}")


if __name__ == "__main__":
    main()
