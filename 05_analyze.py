#!/usr/bin/env python3
"""Tablas del artículo 1 a partir de los .jsonl de 04_benchmark.py.

    python 05_analyze.py --results results/bench --out analisis

Escribe analisis/tablas.md (media ± desviación sobre 5 semillas) y analisis/configs.csv
(una fila por configuración, con la marca de si está en el frente de Pareto).
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def load(results):
    rows = []
    for f in sorted(Path(results).glob("*.jsonl")):
        with open(f) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    df = pd.DataFrame(rows)
    # Las particiones de robustez (_seedN, _temporal) van en 09_robustness.py
    df = df[~df["dataset"].str.contains(r"_(?:seed\d+|temporal)$")]
    df["base"] = df["dataset"].str.replace("_nodedup", "", regex=False)
    df["dedup"] = ~df["dataset"].str.endswith("_nodedup")
    df["config"] = df["model"] + " " + df["variant"].str.replace('"', "")
    return df


def pareto(t, cost):
    """True si ninguna otra configuración tiene F1 >= y coste <=, con alguna estricta."""
    keep = []
    for _, r in t.iterrows():
        dom = ((t["f1"] >= r["f1"]) & (t[cost] <= r[cost]) &
               ((t["f1"] > r["f1"]) | (t[cost] < r[cost]))).any()
        keep.append(not dom)
    return keep


def md(df, floatfmt=".3f"):
    return df.to_markdown(floatfmt=floatfmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="analisis")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(args.results)
    parts = ["# Artículo 1: tablas de resultados"]

    d = df[df["dedup"]]
    agg = (d.groupby(["base", "family", "config", "k"])
           .agg(f1=("f1_macro", "mean"), f1_std=("f1_macro", "std"),
                lat_us=("latency_single_us", "mean"), size_kb=("size_kb", "mean"),
                fit_s=("fit_seconds", "mean"), seeds=("seed", "nunique"))
           .reset_index())
    agg["pareto_lat"] = False
    agg["pareto_size"] = False
    for ds, g in agg.groupby("base"):
        agg.loc[g.index, "pareto_lat"] = pareto(g, "lat_us")
        agg.loc[g.index, "pareto_size"] = pareto(g, "size_kb")
    agg.to_csv(out / "configs.csv", index=False)

    for ds, g in agg.groupby("base"):
        n = int(d[d["base"] == ds]["n_test"].iloc[0])
        # T1: mejor configuración de cada familia con todas las variables
        full = g[g["k"] == g["k"].max()]
        best = full.loc[full.groupby("family")["f1"].idxmax()].sort_values("f1", ascending=False)
        parts.append(f"## T1 ({ds}, test = {n:,} filas). Mejor configuración de cada familia, todas las variables\n\n"
                     + md(best.set_index("family")[["config", "f1", "f1_std", "lat_us", "size_kb", "fit_s"]]))
        # T2: frente de Pareto F1 frente a latencia de una muestra
        pf = g[g["pareto_lat"]].sort_values("lat_us")
        parts.append(f"## T2 ({ds}). Frente de Pareto: F1 macro frente a latencia (1 hilo, 1 muestra)\n\n"
                     + md(pf.set_index("config")[["k", "f1", "f1_std", "lat_us", "size_kb"]]))
        pf = g[g["pareto_size"]].sort_values("size_kb")
        parts.append(f"## T3 ({ds}). Frente de Pareto: F1 macro frente a tamaño del modelo\n\n"
                     + md(pf.set_index("config")[["k", "f1", "f1_std", "lat_us", "size_kb"]]))
        # T4: efecto del número de variables en la mejor configuración de cada familia
        cfg = best.set_index("family")["config"]
        sel = g[g.apply(lambda r: cfg.get(r["family"]) == r["config"], axis=1)]
        t4 = sel.pivot_table(index="family", columns="k", values="f1")
        parts.append(f"## T4 ({ds}). F1 macro según el número de variables (mejor configuración de cada familia)\n\n"
                     + md(t4))
        # T5: F1 por clase del mejor modelo global
        top = best.iloc[0]
        rows = d[(d["base"] == ds) & (d["config"] == top["config"]) & (d["k"] == top["k"])]
        pc = pd.DataFrame(list(rows["f1_per_class"])).agg(["mean", "std"]).T.sort_values("mean")
        parts.append(f"## T5 ({ds}). F1 por clase de {top['config']} (k = {top['k']})\n\n" + md(pc))
        # int8 frente a fp32
        q = g[g["config"].str.startswith("mlp")]
        if not q.empty:
            parts.append(f"## T6 ({ds}). MLP fp32 frente a int8 (todas las variables)\n\n"
                         + md(q[q["k"] == q["k"].max()].set_index("config")[["f1", "f1_std", "lat_us", "size_kb"]]))

    # T7: con y sin deduplicar (mismas familias, todas las variables)
    nd = df[df["family"].isin(["forest", "boosting"])]
    nd = nd[nd["k"] == nd.groupby("dataset")["k"].transform("max")]
    t7 = (nd.groupby(["base", "config", "dedup"])["f1_macro"].mean().unstack("dedup")
          .rename(columns={True: "deduplicado", False: "sin_deduplicar"}).dropna())
    t7["inflado"] = t7["sin_deduplicar"] - t7["deduplicado"]
    parts.append("## T7. F1 macro con y sin deduplicar (antes de partir en train/test)\n\n" + md(t7))

    (out / "tablas.md").write_text("\n\n".join(parts) + "\n")
    print(f"escrito {out / 'tablas.md'}")


if __name__ == "__main__":
    main()
