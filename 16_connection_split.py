#!/usr/bin/env python3
"""¿Cuánto baja el F1 cuando las conexiones de test no aparecen en entrenamiento?

    python 16_connection_split.py --dataset edgeiiot --csv ML-EdgeIIoT-dataset.csv --out results/connections
    python 16_connection_split.py --dataset wustl --csv wustl_iiot_2021.csv --out results/connections
    python 16_connection_split.py --out results/connections --latex analysis

Algunas clases tienen muy pocas conexiones (en Edge-IIoTset, Ransomware 4 y Backdoor 7), así que una única partición por
conexión dependería de cuál cae en test. En su lugar se hace validación cruzada de 5 bloques: cada fila se
predice una vez con un modelo que no ha visto ninguna fila de su conexión, y el F1 macro se calcula con todas
las predicciones juntas. Se compara con la misma validación cruzada por filas (mismas filas, mismo tamaño de
entrenamiento). Se repite con 5 repartos.
Conexión en Edge-IIoTset: las dos parejas dirección-puerto en TCP (sin importar el sentido), direcciones y puerto en UDP y
pareja de direcciones en ICMP; el resto de las filas va por separado. En WUSTL-IIoT-2021:
las dos parejas dirección-puerto y el protocolo. La clase no interviene.
Las filas son las de 02_prepare.py (sin filas desplazadas ni duplicados) y los modelos, los del artículo. El
orden de las variables se calcula en cada bloque solo con su entrenamiento. En Edge-IIoTset se repite sin
tcp.seq ni tcp.ack, para ver si ayudan en conexiones nuevas o solo identifican la conexión.
"""
import argparse
import json
import runpy
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

warnings.filterwarnings("ignore", message="X does not have valid feature names")
HERE = Path(__file__).parent
COUNTERS = ("tcp.seq", "tcp.ack")
TREE, SMALL = ("dtree", {"max_depth": 16}), ("lgbm", {"n_estimators": 50, "num_leaves": 15})
MODELS = {
    "edgeiiot": {"tree16_k5": (*TREE, 5), "tree16_all": (*TREE, None), "lgbm50x15_k10": (*SMALL, 10),
                 "lgbm500x63_all": ("lgbm", {"n_estimators": 500, "num_leaves": 63}, None),
                 "extratrees_all": ("extratrees", {"n_estimators": 100}, None), "logreg_all": ("logreg", {}, None)},
    "wustl": {"tree16_k5": (*TREE, 5), "tree16_all": (*TREE, None), "lgbm50x15_k10": (*SMALL, 10),
              "lgbm200x31_all": ("lgbm", {"n_estimators": 200, "num_leaves": 31}, None)}}
NAMES = {"lgbm500x63_all": r"LightGBM 500$\times$63", "lgbm200x31_all": r"LightGBM 200$\times$31", "lgbm50x15_k10": r"LightGBM 50$\times$15, $k=10$",
         "extratrees_all": "Extra trees, 100 trees", "tree16_all": "Decision tree, depth 16",
         "tree16_k5": "Decision tree, depth 16, $k=5$", "logreg_all": "Logistic regression"}


def connections_wustl(csv):
    r = pd.read_csv(csv, low_memory=False, usecols=lambda c: c.strip() in ("SrcAddr", "DstAddr", "Sport", "Dport", "Proto"))
    r.columns = r.columns.str.strip()
    r = r.astype(str)
    a, b = r["SrcAddr"] + ":" + r["Sport"], r["DstAddr"] + ":" + r["Dport"]
    return pd.Series(np.where(a < b, a + "|" + b, b + "|" + a)) + "|" + r["Proto"]


def connections_edgeiiot(csv):
    """Identificador de conexión de cada fila con hora válida, en el orden de 02_prepare.py."""
    cols = ["frame.time", "ip.src_host", "ip.dst_host", "tcp.srcport", "tcp.dstport", "udp.port", "icmp.seq_le"]
    r = pd.read_csv(csv, low_memory=False, usecols=lambda c: c.strip() in cols)
    r.columns = r.columns.str.strip()
    r = r[r["frame.time"].astype(str).str.contains(r"\d{1,2}:\d{2}:\d{2}")].reset_index(drop=True)
    num = {c: pd.to_numeric(r[c], errors="coerce").fillna(0).astype(np.int64) for c in cols[3:]}
    src, dst = (r[c].astype(str).str.strip() for c in ("ip.src_host", "ip.dst_host"))

    def pair(a, b):
        return pd.Series(np.where(a < b, a + "|" + b, b + "|" + a), index=r.index)

    tcp = (num["tcp.srcport"] > 0) | (num["tcp.dstport"] > 0)
    udp, icmp = ~tcp & (num["udp.port"] > 0), ~tcp & (num["icmp.seq_le"] > 0)
    g = "row|" + r.index.astype(str).to_series(index=r.index)
    g[icmp] = "icmp|" + pair(src, dst)[icmp]
    g[udp] = "udp|" + pair(src, dst)[udp] + "|" + num["udp.port"].astype(str)[udp]
    g[tcp] = "tcp|" + pair(src + ":" + num["tcp.srcport"].astype(str), dst + ":" + num["tcp.dstport"].astype(str))[tcp]
    return g


def dataset(name, csv):
    prep = runpy.run_path(str(HERE / "02_prepare.py"))
    X, y, _, _, _, _, _ = prep["load"](csv, prep["DATASETS"][name], False)
    group = globals()[f"connections_{name}"](csv)
    if len(group) != len(X):
        raise SystemExit("las filas de las conexiones no coinciden con las de 02_prepare.py")
    X, *_ = prep["encode"](X)
    keep = ~X.assign(label=y.values).duplicated()
    counts = y[keep.values].value_counts()
    keep &= ~y.isin(counts[counts < prep["MIN_PER_CLASS"]].index).values
    return X[keep.values].reset_index(drop=True), y[keep.values].to_numpy(), group[keep.values].to_numpy()


def compute(args):
    bench = runpy.run_path(str(HERE / "04_benchmark.py"))
    X, label, group = dataset(args.dataset, args.csv)
    classes, y = np.unique(label, return_inverse=True)
    feats, X = list(X.columns), X.to_numpy()
    out = Path(args.out)
    conn = pd.DataFrame({"label": label, "g": group})
    if args.dataset == "edgeiiot":
        conn = conn[conn["g"].str.startswith("tcp|")]
    info = conn.groupby("label")["g"].agg(rows="size", connections="nunique",
                                         rows_in_largest=lambda s: int(s.value_counts().iloc[0]),
                                         connections_for_90pct=lambda s: int((s.value_counts().cumsum() < 0.9 * len(s)).sum() + 1))
    info.to_csv(out / f"{args.dataset}_connections_per_class.csv")
    for seed in args.seeds:
        path = out / f"{args.dataset}_cv_seed{seed}.json"
        if path.exists():
            continue
        res = {"dataset": args.dataset, "seed": seed, "classes": list(classes), "rows": len(y), "groups": int(len(np.unique(group))), "runs": []}
        for scheme in ("rows", "connections"):
            cv = (StratifiedKFold if scheme == "rows" else StratifiedGroupKFold)(5, shuffle=True, random_state=seed)
            folds = list(cv.split(X, y, group))
            pred = {}
            for i, (tr, te) in enumerate(folds):
                if scheme == "connections" and set(group[tr]) & set(group[te]):
                    raise SystemExit("hay conexiones en los dos lados")
                rank = bench["feature_ranking"](X[tr], y[tr], seed, out / f"ranking_{args.dataset}_{scheme}_seed{seed}_fold{i}.json")
                for drop in (False, True) if args.dataset == "edgeiiot" else (False,):
                    order = [j for j in rank if not (drop and feats[j] in COUNTERS)]
                    for name, (model, params, k) in MODELS[args.dataset].items():
                        c = order[:k] if k else sorted(order)
                        m = bench["build_sklearn"](model, params, seed, args.n_jobs).fit(X[np.ix_(tr, c)], y[tr])
                        pred.setdefault((name, drop), np.zeros(len(y), int))[te] = m.predict(X[np.ix_(te, c)])
            for (name, drop), p in pred.items():
                res["runs"].append({"scheme": scheme, "model": name, "without_counters": drop,
                                    "f1_macro": float(f1_score(y, p, average="macro")),
                                    "f1_per_class": dict(zip(classes, f1_score(y, p, average=None).round(4).tolist())),
                                    "confusion": confusion_matrix(y, p).tolist()})
            res[f"train_rows_{scheme}"] = [len(tr) for tr, _ in folds]
        path.write_text(json.dumps(res))
        print(f"reparto {seed} hecho", flush=True)


def summary(args):
    rows = []
    for f in sorted(Path(args.out).glob("*_cv_seed*.json")):
        r = json.loads(f.read_text())
        normal = [c.lower() for c in r["classes"]].index("normal")
        for x in r["runs"]:
            c = np.array(x["confusion"])
            attacks = np.delete(c, normal, axis=0)
            rows.append({"dataset": r["dataset"], **{k: x[k] for k in ("scheme", "model", "without_counters", "f1_macro")}, "seed": r["seed"],
                         "attacks_as_normal": attacks[:, normal].sum() / attacks.sum(),
                         "normal_as_attack": 1 - c[normal, normal] / c[normal].sum(),
                         **{f"F1 {k}": v for k, v in x["f1_per_class"].items()}})
    d = pd.DataFrame(rows)
    dst = Path(args.latex)
    dst.mkdir(parents=True, exist_ok=True)
    keys = ["dataset", "model", "without_counters", "scheme"]
    d.groupby(keys).agg(["mean", "std"]).drop(columns="seed", level=0).to_csv(dst / "connection_split.csv")
    print(d.groupby(keys)[["f1_macro", "attacks_as_normal", "normal_as_attack"]].agg(["mean", "std"]).round(4).to_string())
    for ds, g in d[~d["without_counters"]].groupby("dataset"):
        g = g.dropna(axis=1, how="all")
        print(ds, g.groupby(["scheme", "model"])[[c for c in g if c.startswith("F1 ")]].mean().round(2).T.to_string(), sep="\n")
    s = d.groupby(keys)["f1_macro"].agg(["mean", "std"])

    def cell(*key):
        return f"{s.loc[key, 'mean']:.3f} $\\pm$ {s.loc[key, 'std']:.3f}" if key in s.index else "--"

    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{\textbf{All candidate features}} & \multicolumn{2}{c}{\textbf{Without TCP numbers}} \\",
             r"\textbf{Configuration}" + r" & \textbf{By row} & \textbf{By connection}" * 2 + r" \\"]
    for ds, title in (("edgeiiot", "Edge-IIoTset"), ("wustl", "WUSTL-IIoT-2021")):
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\emph{{{title}}}}} \\"]
        lines += [" & ".join([n] + [cell(ds, m, w, c) for w in (False, True) for c in ("rows", "connections")]) + r" \\"
                  for m, n in NAMES.items() if m in MODELS[ds]]
    (dst / "t_connections.tex").write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(MODELS), default="edgeiiot")
    ap.add_argument("--csv", help="CSV original del dataset")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="repartos de los bloques")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--latex", help="escribe la tabla y el CSV a partir de lo calculado")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.latex:
        return summary(args)
    if not args.csv:
        ap.error("falta --csv")
    compute(args)


if __name__ == "__main__":
    main()
