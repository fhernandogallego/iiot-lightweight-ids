#!/usr/bin/env python3
"""Figuras del artículo 1 (PDF vectorial para LaTeX y PNG a 300 ppp).

    python 07_figures.py --results results/bench \
                         --meta results --out analisis/figuras [--confusion results/confusion_edgeiiot.json]

  fig_dedup             Edge-IIoTset: filas por clase antes y después de deduplicar
  fig_pareto_latency    F1 macro frente a latencia de una muestra (1 hilo), frente de Pareto
  fig_pareto_size       F1 macro frente a tamaño del modelo, frente de Pareto
  fig_features          F1 macro según el número de variables, por familia
  fig_per_class         Edge-IIoTset: F1 por clase de la mejor configuración de cada familia
  fig_confusion         Edge-IIoTset: matriz de confusión normalizada por fila (árbol y LightGBM),
                        solo si se pasa --confusion con results/confusion_edgeiiot.json (08_confusion.py)
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("analyze", HERE / "05_analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

# Paleta categórica de referencia (orden fijo, validada en orden adyacente para líneas y barras)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
FAMILY_COLOR = {"boosting": BLUE, "tree": ORANGE, "forest": AQUA, "nn": YELLOW, "linear": MAGENTA}
FAMILY_NAME = {"boosting": "Boosting", "tree": "Decision tree", "forest": "Forest",
               "nn": "MLP", "linear": "Logistic reg."}
DS_NAME = {"wustl": "WUSTL-IIoT-2021", "edgeiiot": "Edge-IIoTset"}
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#c8c8c8"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
FULL_W = 6.9   # ancho de texto de la plantilla MDPI, en pulgadas


def short(config):
    """'lgbm {n_estimators: 500, num_leaves: 63}' -> 'LGBM 500×63'."""
    model, _, rest = config.partition(" ")
    p = {k: v for k, v in re.findall(r"(\w+): (\[[^\]]*\]|[^,}]+)", rest)}
    p = {k: (None if v == "null" else json.loads(v)) for k, v in p.items()}
    if model == "lgbm":
        return f"LGBM {p['n_estimators']}×{p['num_leaves']}"
    if model == "xgb":
        return f"XGB {p['n_estimators']}, d{p['max_depth']}"
    if model == "dtree":
        return "DT d" + ("∞" if p["max_depth"] is None else str(p["max_depth"]))
    if model == "rf":
        return f"RF {p['n_estimators']}" + ("" if p["max_depth"] is None else f", d{p['max_depth']}")
    if model == "extratrees":
        return f"ET {p['n_estimators']}"
    if model.startswith("mlp"):
        h = "-".join(str(x) for x in p["hidden"])
        return f"MLP {h}" + (" int8" if model.endswith("int8") else "")
    return {"logreg": "LogReg"}.get(model, model)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}")


def fig_dedup(meta_dir, out):
    raw = json.loads((meta_dir / "meta_edgeiiot_nodedup.json").read_text())["class_counts"]
    ded = json.loads((meta_dir / "meta_edgeiiot.json").read_text())["class_counts"]
    classes = sorted(raw, key=lambda c: raw[c])
    y = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(FULL_W * 0.62, 3.4))
    h = 0.38
    ax.barh(y + h / 2, [raw[c] for c in classes], height=h - 0.04, color=MUTED, label="Original")
    ax.barh(y - h / 2, [ded.get(c, 0) for c in classes], height=h - 0.04, color=BLUE,
            label="After removing exact duplicates")
    x0 = 30
    for yi, c in zip(y, classes):
        r, d = raw[c], ded.get(c, 0)
        txt = "class dropped (<10 rows)" if d == 0 else f"{d:,} ({d / r:.0%})"
        ax.text(max(d, x0) * 1.15, yi - h / 2, txt, va="center", fontsize=6.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(x0, 1e5)
    ax.set_yticks(y, classes)
    ax.set_xlabel("Rows (log scale)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False)
    tot_r, tot_d = sum(raw.values()), sum(ded.values())
    ax.set_title(f"Edge-IIoTset rows per class: {tot_r:,} original, {tot_d:,} unique "
                 f"({1 - tot_d / tot_r:.0%} duplicates)", loc="left", pad=18)
    save(fig, out, "fig_dedup")


def fig_pareto(agg, cost, flag, xlabel, out, name):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.9))
    for ax, ds in zip(axes, ["wustl", "edgeiiot"]):
        g = agg[agg["base"] == ds]
        ax.scatter(g[cost], g["f1"], s=14, color=MUTED, edgecolor="none", label="All configurations")
        pf = g[g[flag]].sort_values(cost)
        ax.step(pf[cost], pf["f1"], where="post", color=BLUE, lw=1.2, zorder=3)
        ax.scatter(pf[cost], pf["f1"], s=22, color=BLUE, edgecolor="white", linewidth=0.8, zorder=4,
                   label="Pareto front")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(DS_NAME[ds], loc="left")
        lo = max(0.5, np.floor(g["f1"].min() * 20) / 20)
        ax.set_ylim(lo, 1.0)
        # Etiquetas solo en el frente, una por configuración (la de mayor F1 si se repite con otro
        # k), en una columna a la izquierda de cada punto y separadas en vertical para no pisarse
        lab = pf.sort_values("f1").drop_duplicates("config", keep="last").sort_values("f1", ascending=False)
        gap = (1.0 - lo) * 0.065
        y_prev = None
        for _, r in lab.iterrows():
            yl = r["f1"] - gap * 0.3 if y_prev is None else min(r["f1"] - gap * 0.3, y_prev - gap)
            y_prev = yl
            ax.annotate(f"{short(r['config'])}, k={int(r['k'])}", (r[cost], r["f1"]),
                        xytext=(r[cost] * 1.25, yl), fontsize=6, color=INK, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=0, shrinkB=3))
    axes[0].set_ylabel("Macro-F1 (mean of 5 seeds)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    save(fig, out, name)


def fig_features(agg, out):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.6), sharey=False)
    for ax, ds in zip(axes, ["wustl", "edgeiiot"]):
        g = agg[agg["base"] == ds]
        kmax = g["k"].max()
        full = g[g["k"] == kmax]
        best = full.loc[full.groupby("family")["f1"].idxmax()]
        ends = []
        for fam in ["boosting", "tree", "forest", "nn", "linear"]:
            cfg = best[best["family"] == fam]["config"].iloc[0]
            s = g[g["config"] == cfg].sort_values("k")
            ax.plot(s["k"], s["f1"], color=FAMILY_COLOR[fam], lw=1.5, marker="o", ms=4,
                    markeredgecolor="white", markeredgewidth=0.8)
            ends.append([s["f1"].iloc[-1], short(cfg)])
        # Etiquetas al final de cada línea, separadas para que no se pisen
        ends.sort()
        ys = [e[0] for e in ends]
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.075
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        for (y0, txt), yl in zip(ends, ys):
            ax.annotate(txt, (kmax, y0), xytext=(kmax * 1.12, yl), fontsize=6.3, color=INK,
                        va="center", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
        ax.set_xscale("log")
        ks = sorted(g["k"].unique())
        ax.set_xticks(ks, [str(int(k)) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("Number of features k (top-k by mutual information)")
        ax.set_title(DS_NAME[ds], loc="left")
    axes[0].set_ylabel("Macro-F1")
    fig.tight_layout(w_pad=6)
    save(fig, out, "fig_features")


def fig_per_class(df, agg, out, ds="edgeiiot"):
    g = agg[agg["base"] == ds]
    full = g[g["k"] == g["k"].max()]
    best = full.loc[full.groupby("family")["f1"].idxmax()].sort_values("f1", ascending=False)
    d = df[df["dedup"] & (df["base"] == ds) & (df["k"] == g["k"].max())]
    cols = {}
    for _, b in best.iterrows():
        rows = d[d["config"] == b["config"]]
        cols[short(b["config"])] = pd.DataFrame(list(rows["f1_per_class"])).mean()
    m = pd.DataFrame(cols)
    m = m.loc[m.mean(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(FULL_W * 0.6, 3.6))
    im = ax.imshow(m.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=30, ha="right")
    ax.set_yticks(range(m.shape[0]), m.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if v > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("F1 (mean of 5 seeds)")
    ax.set_title(f"{DS_NAME[ds]}: per-class F1, best configuration of each family", loc="left")
    save(fig, out, "fig_per_class")


def fig_confusion(path, out):
    rep = json.loads(Path(path).read_text())
    classes = rep["classes"]
    panels = [("dtree {\"max_depth\": null}", "Decision tree (no depth limit)"),
              ("lgbm {\"n_estimators\": 500, \"num_leaves\": 63}", "LightGBM 500×63")]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.6), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        cm = np.array(rep["models"][key]["confusion_sum"], dtype=float)
        cm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        n = len(classes)
        ax.set_xticks(range(n), classes, rotation=60, ha="right", fontsize=5.5)
        ax.set_yticks(range(n), classes, fontsize=5.5)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i in range(n):
            for j in range(n):
                v = cm[i, j]
                if i == j or v >= 0.05:   # etiquetas selectivas: diagonal y confusiones de al menos 5 %
                    ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=4.5,
                            color="white" if v > 0.6 else INK)
        f1 = rep["models"][key]["f1_macro_mean"]
        ax.set_title(f"{title}\nmacro-F1 {f1:.3f} (mean of 5 seeds)", loc="left")
        ax.set_xlabel("Predicted class")
    axes[0].set_ylabel("True class")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")
    cb.set_label("Rows of the true class (%), 5 seeds pooled")
    save(fig, out, "fig_confusion")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--meta", required=True, help="carpeta con meta_edgeiiot*.json")
    ap.add_argument("--out", default="analisis/figuras")
    ap.add_argument("--confusion", default=None, help="results/confusion_edgeiiot.json (opcional)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = an.load(args.results)
    d = df[df["dedup"]]
    agg = (d.groupby(["base", "family", "config", "k"])
           .agg(f1=("f1_macro", "mean"), lat_us=("latency_single_us", "mean"), size_kb=("size_kb", "mean"))
           .reset_index())
    agg["pareto_lat"] = False
    agg["pareto_size"] = False
    for _, g in agg.groupby("base"):
        agg.loc[g.index, "pareto_lat"] = an.pareto(g, "lat_us")
        agg.loc[g.index, "pareto_size"] = an.pareto(g, "size_kb")

    print(f"figuras en {out}:")
    fig_dedup(Path(args.meta), out)
    fig_pareto(agg, "lat_us", "pareto_lat", "Single-sample latency, 1 CPU thread (µs, log scale)",
               out, "fig_pareto_latency")
    fig_pareto(agg, "size_kb", "pareto_size", "Serialized model size (KB, log scale)", out, "fig_pareto_size")
    fig_features(agg, out)
    fig_per_class(df, agg, out)
    if args.confusion and Path(args.confusion).exists():
        fig_confusion(args.confusion, out)


if __name__ == "__main__":
    main()
