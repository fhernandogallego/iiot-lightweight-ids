"""¿Qué variable hace fallar a los árboles con la partición temporal?

Así se encontró IdleTime en WUSTL-IIoT-2021: con ella, el árbol de decisión no detecta ningún DoS del
tramo de prueba de la partición temporal, y sin ella los detecta todos. Este script busca la variable
responsable:
  1. Para cada clase, qué fracción de sus filas de prueba cae dentro del rango [mín, máx] que esa clase
     tiene en entrenamiento, variable a variable (deriva temporal).
  2. Entrena un árbol (profundidad 16), mira el recall de cada clase en prueba y, para las clases con
     recall < 0,5, quita la variable más importante y reentrena, hasta 6 veces, anotando el recall.
     La secuencia es acumulativa, así que además se quita cada una de esas variables POR SEPARADO.

Uso:
  python 12_check_drift.py --data "$PROC/wustl_temporal" --out results/drift_wustl.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score
from sklearn.tree import DecisionTreeClassifier

LABELS = ["label_multi", "label_bin"]


def fit_recall(train, test, feats, seed):
    tree = DecisionTreeClassifier(max_depth=16, random_state=seed)
    tree.fit(train[feats], train["label_multi"])
    pred = tree.predict(test[feats])
    classes = sorted(test["label_multi"].unique())
    rec = recall_score(test["label_multi"], pred, labels=classes, average=None, zero_division=0)
    imp = pd.Series(tree.feature_importances_, index=feats).sort_values(ascending=False)
    root = feats[tree.tree_.feature[0]] if tree.tree_.feature[0] >= 0 else None
    return dict(zip(classes, np.round(rec, 3).tolist())), imp, root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="carpeta con train/val/test.parquet de la partición temporal")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-drops", type=int, default=6)
    args = ap.parse_args()

    d = Path(args.data)
    train = pd.read_parquet(d / "train.parquet")
    test = pd.read_parquet(d / "test.parquet")
    feats = [c for c in train.columns if c not in LABELS]
    print(f"{d.name}: {len(train):,} filas de entrenamiento, {len(test):,} de prueba, {len(feats)} variables")
    print("filas por clase (entrenamiento / prueba):")
    for c in sorted(set(train.label_multi) | set(test.label_multi)):
        print(f"  {c:24s} {int((train.label_multi == c).sum()):>9,} / {int((test.label_multi == c).sum()):>9,}")

    report = {"data": str(d), "n_features": len(feats), "classes": {}}
    rec, imp, root = fit_recall(train, test, feats, args.seed)
    report["tree_all_features"] = {"recall": rec, "root_split": root,
                                   "top_importances": imp.head(8).round(4).to_dict()}
    print(f"\nárbol con todas las variables: raíz = {root}; recall en prueba = {rec}")

    for cls, r in rec.items():
        tr, te = train[train.label_multi == cls], test[test.label_multi == cls]
        inside = {}
        for f in feats:
            lo, hi = tr[f].min(), tr[f].max()
            inside[f] = round(float(((te[f] >= lo) & (te[f] <= hi)).mean()), 3) if len(te) and len(tr) else None
        worst = sorted((v, f) for f, v in inside.items() if v is not None)[:5]
        entry = {"recall_all_features": r, "test_rows_inside_train_range_worst": {f: v for v, f in worst}}
        if r < 0.5:
            steps, kept = [], list(feats)
            for _ in range(min(args.max_drops, len(feats) - 1)):
                top = imp.index[0]
                kept.remove(top)
                rec2, imp, _ = fit_recall(train, test, kept, args.seed)
                steps.append({"dropped": top, "recall_after": rec2.get(cls)})
                if rec2.get(cls, 0) >= 0.9:
                    break
            entry["ablation"] = steps   # acumulativa
            entry["drop_one"] = {s["dropped"]: fit_recall(train, test, [f for f in feats if f != s["dropped"]],
                                                          args.seed)[0].get(cls) for s in steps}
            rec_, imp, _ = fit_recall(train, test, feats, args.seed)  # restaura para la siguiente clase
        report["classes"][cls] = entry
        print(f"\n== {cls}: recall {r}")
        print("   variables con menos filas de prueba dentro del rango de entrenamiento:",
              ", ".join(f"{f} {v}" for v, f in worst))
        for s in entry.get("ablation", []):
            print(f"   sin {s['dropped']:20s} -> recall {s['recall_after']} (acumulado) | "
                  f"{entry['drop_one'][s['dropped']]} (quitando solo esta)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\nguardado en {args.out}")


if __name__ == "__main__":
    main()
