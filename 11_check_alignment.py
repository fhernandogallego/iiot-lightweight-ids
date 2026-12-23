"""Comprueba si las columnas del CSV original están desplazadas en alguna clase.

Para cada celda se deduce un tipo a partir del texto (IP, hora, hexadecimal, entero,
decimal, texto, cero o vacío). Para cada clase y columna se compara el tipo de los
valores no triviales (ni cero ni vacíos) con los tipos que tiene esa misma columna en
el resto de clases. Si una clase tiene sus valores desplazados k columnas, sus valores
encajan mejor con la columna j+k que con la j: la prueba de desplazamiento lo mide.

Además cuenta los campos de cada línea del CSV por clase y guarda líneas de ejemplo.

Uso:
  python 11_check_alignment.py --csv "$EDGE_CSV" --out results/alignment_edgeiiot.json
"""
import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pandas as pd

TRIVIAL = {"empty", "zero"}
PATTERNS = [  # en orden: gana el primero que encaja
    ("zero", r"^-?0+(\.0+)?$"),
    ("ip", r"^\d{1,3}(\.\d{1,3}){3}$"),
    ("time", r".*\d{1,2}:\d{2}:\d{2}.*"),
    ("hex", r"^0x[0-9a-fA-F]+$"),
    ("int", r"^-?\d+$"),
    ("float", r"^-?(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?$"),
]
MIN_VALUES = 20      # valores no triviales mínimos para juzgar una celda clase × columna
REF_SHARE = 0.02     # un tipo cuenta como «esperado» si es ≥ 2 % de la columna en el resto
FLAG_BELOW = 0.90    # se marca si menos del 90 % de los valores tiene un tipo esperado
SHIFTS = range(-4, 5)


def cell_types(s):
    s = s.fillna("").astype(str).str.strip()
    out = pd.Series("text", index=s.index)
    out[s.isin(["", "nan", "NaN", "None"])] = "empty"
    todo = out == "text"
    for name, pat in PATTERNS:
        hit = todo & s.str.match(pat)
        out[hit] = name
        todo &= ~hit
    return out


def model_columns(columns, label_cols):
    spec = importlib.util.spec_from_file_location("prep", Path(__file__).with_name("02_prepare.py"))
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    cfg = prep.DATASETS["edgeiiot"]
    out = set(cfg["drop"]) | set(cfg["ports"]) | set(label_cols)
    return [c for c in columns if c not in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="Attack_type")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype=str, keep_default_na=False, low_memory=False)
    df.columns = df.columns.str.strip()
    y = df[args.label].str.strip()
    label_cols = [args.label, "Attack_label"]
    cols = [c for c in df.columns if c not in label_cols]
    used = set(model_columns(cols, label_cols))
    print(f"filas: {len(df):,} | columnas: {len(cols)} | en el modelo: {len(used)}")

    types = pd.DataFrame({c: cell_types(df[c]) for c in cols})
    classes = sorted(y.unique())
    # counts[col] = tabla clase × tipo
    counts = {c: pd.crosstab(y, types[c]) for c in cols}

    def ref_types(col, cls):
        t = counts[col]
        rest = t.drop(index=cls, errors="ignore").sum()
        rest = rest[[k for k in rest.index if k not in TRIVIAL]]
        if rest.sum() == 0:
            return set()
        return set(rest[rest / rest.sum() >= REF_SHARE].index)

    def match_share(cls, col_vals, col_ref):
        t = counts[col_vals].loc[cls]
        t = t[[k for k in t.index if k not in TRIVIAL]]
        n = int(t.sum())
        if n < MIN_VALUES:
            return None, n
        ok = sum(int(t[k]) for k in t.index if k in ref_types(col_ref, cls))
        return ok / n, n

    report = {"csv": str(args.csv), "rows": len(df), "classes": {}}
    for cls in classes:
        flags = []
        for col in cols:
            share, n = match_share(cls, col, col)
            if share is not None and share < FLAG_BELOW:
                t = counts[col].loc[cls]
                flags.append({"column": col, "in_model": col in used, "n_nontrivial": n,
                              "share_expected_type": round(share, 3),
                              "types_here": {k: int(v) for k, v in t.items() if v},
                              "types_expected": sorted(ref_types(col, cls))})
        shift = {}
        for k in SHIFTS:
            vals = []
            for j, col in enumerate(cols):
                if 0 <= j + k < len(cols):
                    share, _ = match_share(cls, col, cols[j + k])
                    if share is not None:
                        vals.append(share)
            shift[k] = round(sum(vals) / len(vals), 3) if vals else None
        best = max((k for k in shift if shift[k] is not None), key=lambda k: shift[k], default=0)
        report["classes"][cls] = {"rows": int((y == cls).sum()), "flagged": flags,
                                  "shift_scores": shift, "best_shift": best}

    # Campos por línea y líneas de ejemplo, leyendo el CSV en crudo
    label_idx = list(pd.read_csv(args.csv, nrows=0).columns.str.strip()).index(args.label)
    n_header = len(df.columns)
    fields, examples = {}, {}
    with open(args.csv, newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        next(reader)
        raw = open(args.csv, encoding="utf-8", errors="replace")
        raw.readline()
        for row in reader:
            line = raw.readline()
            cls = row[label_idx].strip() if len(row) > label_idx else "?"
            fields.setdefault(cls, Counter())[len(row)] += 1
            ex = examples.setdefault(cls, [])
            if len(ex) < args.examples:
                ex.append(line.rstrip("\n")[:600])
        raw.close()
    for cls in report["classes"]:
        report["classes"][cls]["fields_per_line"] = {str(k): v for k, v in sorted(fields.get(cls, {}).items())}
        report["classes"][cls]["example_lines"] = examples.get(cls, [])
    report["header_fields"] = n_header
    report["header"] = list(df.columns)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False))

    print(f"\ncampos en la cabecera: {n_header}")
    for cls, r in report["classes"].items():
        odd = [f for f in r["flagged"] if f["types_expected"]]
        only = [f["column"] for f in r["flagged"] if not f["types_expected"]]
        f_model = [f["column"] for f in odd if f["in_model"]]
        f_other = [f["column"] for f in odd if not f["in_model"]]
        print(f"\n== {cls} ({r['rows']:,} filas) | campos por línea {r['fields_per_line']}")
        print(f"   desplazamiento: k=0 {r['shift_scores'][0]} | mejor k={r['best_shift']} "
              f"{r['shift_scores'][r['best_shift']]}")
        print(f"   columnas raras USADAS por el modelo: {f_model or 'ninguna'}")
        print(f"   columnas raras eliminadas antes del modelo: {f_other or 'ninguna'}")
        if only:
            print(f"   (solo esta clase tiene valores, no es desplazamiento por sí solo: {only})")
    print(f"\nguardado en {args.out}")


if __name__ == "__main__":
    main()
