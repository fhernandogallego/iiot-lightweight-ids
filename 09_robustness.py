#!/usr/bin/env python3
"""Robustez del artículo 1 frente a la partición: 5 particiones aleatorias y partición temporal.

    python 09_robustness.py --results ../entrega_fran/articulo1_v5/bench --out analisis

Lee los .jsonl de 04_benchmark.py de la partición del artículo (<dataset>), de las cuatro
particiones aleatorias adicionales (<dataset>_seed1..4) y de la temporal (<dataset>_temporal).
Para cada configuración da el F1 macro:
  * Artículo: media de las 5 semillas de modelo sobre la partición del artículo (semilla 42).
  * 5 particiones: semilla de modelo 0 sobre la partición del artículo y sobre las cuatro nuevas;
    media ± desviación de esas 5 particiones (mide cuánto depende el resultado de la partición).
  * Temporal: media ± desviación de las 5 semillas de modelo sobre la partición temporal.
Escribe <out>/robustness.csv (todas las configuraciones) y <out>/t_robustness.tex (las del artículo).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Configuraciones que aparecen en el artículo (Tabla de familias y frente de Pareto). k=None: todas.
PAPER_CONFIGS = {
    "edgeiiot": [
        ("Boosting", "XGBoost, 200 trees, depth 6", "xgb", {"n_estimators": 200, "max_depth": 6}, None),
        ("Boosting", "LightGBM 500$\\times$63, $k=10$", "lgbm", {"n_estimators": 500, "num_leaves": 63}, 10),
        ("Boosting", "LightGBM 50$\\times$15, $k=10$", "lgbm", {"n_estimators": 50, "num_leaves": 15}, 10),
        ("Forest", "Random forest, 50 trees", "rf", {"n_estimators": 50, "max_depth": None}, None),
        ("Tree", "Decision tree, unlimited depth", "dtree", {"max_depth": None}, None),
        ("Tree", "Decision tree, depth 16", "dtree", {"max_depth": 16}, None),
        ("Neural", "MLP (256, 128)", "mlp", {"hidden": [256, 128]}, None),
        ("Linear", "Logistic regression", "logreg", {}, None),
    ],
    "wustl": [
        ("Boosting", "LightGBM 200$\\times$31", "lgbm", {"n_estimators": 200, "num_leaves": 31}, None),
        ("Boosting", "LightGBM 50$\\times$15, $k=10$", "lgbm", {"n_estimators": 50, "num_leaves": 15}, 10),
        ("Forest", "Random forest, 100 trees", "rf", {"n_estimators": 100, "max_depth": None}, None),
        ("Tree", "Decision tree, unlimited depth", "dtree", {"max_depth": None}, None),
        ("Tree", "Decision tree, depth 16", "dtree", {"max_depth": 16}, None),
        ("Neural", "MLP (256, 128), int8", "mlp_int8", {"hidden": [256, 128]}, None),
        ("Linear", "Logistic regression", "logreg", {}, None),
    ],
}
NAMES = {"edgeiiot": "Edge-IIoTset", "wustl": "WUSTL-IIoT-2021"}


def load(dirs):
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob("*.jsonl")):
            with open(f) as fh:
                rows += [json.loads(line) for line in fh if line.strip()]
    df = pd.DataFrame(rows)
    df = df[~df["dataset"].str.contains("_nodedup")]
    df["base"] = df["dataset"].str.replace(r"_(seed\d+|temporal)$", "", regex=True)
    df["partition"] = np.where(df["dataset"].str.endswith("_temporal"), "temporal",
                               np.where(df["dataset"].str.contains(r"_seed\d+$"), "other_split", "paper"))
    # Si se relanzó algo, se queda la última ejecución de cada clave
    return df.drop_duplicates(["dataset", "model", "variant", "k", "seed"], keep="last")


def summarize(df):
    out = []
    keys = ["base", "model", "variant", "k"]
    for key, g in df.groupby(keys):
        paper = g[g["partition"] == "paper"]
        splits = pd.concat([paper[paper["seed"] == 0], g[(g["partition"] == "other_split") & (g["seed"] == 0)]])
        temporal = g[g["partition"] == "temporal"]
        out.append({
            **dict(zip(keys, key)),
            "f1_paper": paper["f1_macro"].mean(), "n_paper": len(paper),
            "f1_splits_mean": splits["f1_macro"].mean(), "f1_splits_sd": splits["f1_macro"].std(ddof=1),
            "n_splits": len(splits),
            "f1_temporal_mean": temporal["f1_macro"].mean(), "f1_temporal_sd": temporal["f1_macro"].std(ddof=1),
            "n_temporal": len(temporal),
        })
    t = pd.DataFrame(out)
    t["drop_temporal"] = t["f1_paper"] - t["f1_temporal_mean"]
    return t


def fmt(m, s):
    if pd.isna(m):
        return "--"
    return f"{m:.3f}" if pd.isna(s) else f"{m:.3f} $\\pm$ {s:.3f}"


def latex(t, n_features):
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"\textbf{Family} & \textbf{Configuration} & \textbf{Paper split} & \textbf{5 random splits} & \textbf{Temporal split} \\",
             r"\midrule"]
    for ds, configs in PAPER_CONFIGS.items():
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{NAMES[ds]}}}}} \\")
        for fam, label, model, params, k in configs:
            k_label = n_features.get(ds) if k is None else k
            variant = json.dumps(params, sort_keys=True)
            r = t[(t["base"] == ds) & (t["model"] == model) & (t["variant"] == variant) & (t["k"] == k_label)]
            if r.empty:
                lines.append(f"{fam} & {label} & -- & -- & -- \\\\")
                continue
            r = r.iloc[0]
            lines.append(f"{fam} & {label} & {fmt(r['f1_paper'], np.nan)} & "
                         f"{fmt(r['f1_splits_mean'], r['f1_splits_sd'])} & "
                         f"{fmt(r['f1_temporal_mean'], r['f1_temporal_sd'])} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True, help="carpetas con los .jsonl")
    ap.add_argument("--out", default="analisis")
    args = ap.parse_args()
    df = load(args.results)
    n_features = df[df["partition"] == "paper"].groupby("base")["k"].max().to_dict()
    t = summarize(df)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t.sort_values(["base", "f1_paper"], ascending=[True, False]).to_csv(out / "robustness.csv", index=False)
    (out / "t_robustness.tex").write_text(latex(t, n_features))
    show = t[t["n_temporal"] > 0].sort_values(["base", "f1_paper"], ascending=[True, False])
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(show[["base", "model", "variant", "k", "f1_paper", "f1_splits_mean", "f1_splits_sd",
                    "n_splits", "f1_temporal_mean", "f1_temporal_sd", "drop_temporal"]].round(3).to_string(index=False))
    print(f"\nescrito {out / 'robustness.csv'} y {out / 't_robustness.tex'}")


if __name__ == "__main__":
    main()
