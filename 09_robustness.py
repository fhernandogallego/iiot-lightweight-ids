#!/usr/bin/env python3
"""Robustez del artículo 1 frente a la partición: 5 particiones aleatorias y partición temporal.

    python 09_robustness.py --results results/bench --recommended results/recommended --out analisis

Lee los .jsonl de 04_benchmark.py de la partición del artículo (<dataset>), de las cuatro
particiones aleatorias adicionales (<dataset>_seed1..4) y de la temporal (<dataset>_temporal).
Para cada configuración da el F1 macro:
  * Artículo: media de las 5 semillas de modelo sobre la partición del artículo (semilla 42).
  * 5 particiones: semilla de modelo 0 sobre la partición del artículo y sobre las cuatro nuevas;
    media ± desviación de esas 5 particiones (mide cuánto depende el resultado de la partición).
  * Temporal: media ± desviación de las 5 semillas de modelo sobre la partición temporal.
--recommended añade el árbol de 5 variables en las particiones que 04_benchmark.py no cubre (15_recommended_models.py).
Escribe <out>/robustness.csv (todas las configuraciones) y <out>/t_robustness.tex (las del artículo).
Si están los resultados de wustl_keepIdleTime y wustl_keepIdleTime_temporal, escribe también
<out>/t_idletime.tex: F1 macro con y sin IdleTime en las mismas filas (02_prepare.py --keep-columns).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Configuraciones que aparecen en el artículo: la elegida en validación para cada familia, el LightGBM pequeño
# (la mejor de todas en validación en Edge-IIoTset) y dos de referencia. k=None: todas las variables.
PAPER_CONFIGS = {
    "edgeiiot": [
        ("Boosting", "LightGBM 500$\\times$63", "lgbm", {"n_estimators": 500, "num_leaves": 63}, None),
        ("Boosting", "XGBoost, 200 rounds, depth 6", "xgb", {"n_estimators": 200, "max_depth": 6}, None),
        ("Boosting", "LightGBM 50$\\times$15, $k=10$", "lgbm", {"n_estimators": 50, "num_leaves": 15}, 10),
        ("Forest", "Extra trees, 100 trees", "extratrees", {"n_estimators": 100}, None),
        ("Tree", "Decision tree, unlimited depth", "dtree", {"max_depth": None}, None),
        ("Tree", "Decision tree, depth 16", "dtree", {"max_depth": 16}, None),
        ("Tree", "Decision tree, depth 16, $k=5$", "dtree", {"max_depth": 16}, 5),
        ("Neural", "MLP (256, 128)", "mlp", {"hidden": [256, 128]}, None),
        ("Linear", "Logistic regression", "logreg", {}, None),
    ],
    "wustl": [
        ("Boosting", "LightGBM 200$\\times$31", "lgbm", {"n_estimators": 200, "num_leaves": 31}, None),
        ("Boosting", "LightGBM 50$\\times$15, $k=10$", "lgbm", {"n_estimators": 50, "num_leaves": 15}, 10),
        ("Forest", "Random forest, 50 trees", "rf", {"n_estimators": 50, "max_depth": None}, None),
        ("Tree", "Decision tree, unlimited depth", "dtree", {"max_depth": None}, None),
        ("Tree", "Decision tree, depth 16", "dtree", {"max_depth": 16}, None),
        ("Tree", "Decision tree, depth 16, $k=5$", "dtree", {"max_depth": 16}, 5),
        ("Neural", "MLP (256, 128)", "mlp", {"hidden": [256, 128]}, None),
        ("Linear", "Logistic regression", "logreg", {}, None),
    ],
}
IDLE_CONFIGS = [
    ("LightGBM (200 rounds, 31 leaves)", "lgbm", {"n_estimators": 200, "num_leaves": 31}),
    ("LightGBM (50 rounds, 15 leaves)", "lgbm", {"n_estimators": 50, "num_leaves": 15}),
    ("XGBoost (200 rounds, depth 6)", "xgb", {"n_estimators": 200, "max_depth": 6}),
    ("Decision tree (depth 16)", "dtree", {"max_depth": 16}),
    ("Random forest (100 trees)", "rf", {"n_estimators": 100, "max_depth": None}),
    ("Extra trees (100 trees)", "extratrees", {"n_estimators": 100}),
    ("MLP (256, 128)", "mlp", {"hidden": [256, 128]}),
    ("Logistic regression", "logreg", {}),
]
NAMES = {"edgeiiot": "Edge-IIoTset", "wustl": "WUSTL-IIoT-2021"}


def load(dirs, recommended=None):
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob("*.jsonl")):
            with open(f) as fh:
                rows += [json.loads(line) for line in fh if line.strip()]
    done = {(r["dataset"], r["model"], r["variant"], r["k"]) for r in rows}
    tree = json.dumps({"max_depth": 16}, sort_keys=True)
    for f in sorted(Path(recommended).glob("*.json")) if recommended else []:
        r = json.loads(f.read_text())
        if (r["dataset"], "dtree", tree, 5) not in done:
            rows += [{"dataset": r["dataset"], "model": "dtree", "variant": tree, "k": 5, "seed": s, "f1_macro": v}
                     for s, v in zip(r["seeds"], r["f1_macro"]["tree16_k5"])]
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


def latex_idletime(df):
    """F1 macro (media de semillas) con IdleTime y sin él, en las particiones aleatoria y temporal."""
    cols = ["wustl_keepIdleTime", "wustl", "wustl_keepIdleTime_temporal", "wustl_temporal"]
    d = df[df["dataset"].isin(cols)]
    if set(d["dataset"]) != set(cols):
        return None
    n = d.dropna(subset=["n_test"]).groupby("dataset")["n_test"].unique()   # sin las filas de --recommended
    for a, b in (cols[:2], cols[2:]):
        if list(n[a]) != list(n[b]):
            raise SystemExit(f"{a} y {b} tienen distinto test ({n[a]} y {n[b]}): repite 02_prepare.py --keep-columns")
    d = d[d["k"] == d.groupby("dataset")["k"].transform("max")]
    m = d.groupby(["model", "variant", "dataset"])["f1_macro"].mean().unstack("dataset")
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{\textbf{Random split}} & \multicolumn{2}{c}{\textbf{Temporal split}} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"\textbf{Model} & \textbf{Kept} & \textbf{Removed} & \textbf{Kept} & \textbf{Removed} \\", r"\midrule"]
    for label, model, params in IDLE_CONFIGS:
        r = m.loc[(model, json.dumps(params, sort_keys=True))]
        lines.append(f"{label} & " + " & ".join(f"{r[c]:.3f}" for c in cols) + r" \\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"


def fmt(m, s):
    if pd.isna(m):
        return "--"
    return f"{m:.3f}" if pd.isna(s) else f"{m:.3f} $\\pm$ {s:.3f}"


def latex(t, n_features):
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"\textbf{Family} & \textbf{Configuration} & \textbf{Main split} & \textbf{5 random splits} & \textbf{Temporal split} \\",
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
    ap.add_argument("--recommended", help="carpeta con los .json de 15_recommended_models.py")
    ap.add_argument("--out", default="analisis")
    args = ap.parse_args()
    df = load(args.results, args.recommended)
    idle = latex_idletime(df)
    df = df[~df["dataset"].str.contains("_keep")]   # solo para la tabla de IdleTime
    n_features = df[df["partition"] == "paper"].groupby("base")["k"].max().to_dict()
    t = summarize(df)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t.sort_values(["base", "f1_paper"], ascending=[True, False]).to_csv(out / "robustness.csv", index=False)
    (out / "t_robustness.tex").write_text(latex(t, n_features))
    if idle:
        (out / "t_idletime.tex").write_text(idle)
        print(f"escrito {out / 't_idletime.tex'}\n{idle}")
    show = t[t["n_temporal"] > 0].sort_values(["base", "f1_paper"], ascending=[True, False])
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(show[["base", "model", "variant", "k", "f1_paper", "f1_splits_mean", "f1_splits_sd",
                    "n_splits", "f1_temporal_mean", "f1_temporal_sd", "drop_temporal"]].round(3).to_string(index=False))
    print(f"\nescrito {out / 'robustness.csv'} y {out / 't_robustness.tex'}")


if __name__ == "__main__":
    main()
