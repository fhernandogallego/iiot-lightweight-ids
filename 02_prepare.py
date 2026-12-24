"""Limpieza y partición sin fugas de Edge-IIoTset y WUSTL-IIoT-2021.

Uso:
    python 02_prepare.py --dataset edgeiiot --csv RUTA.csv --out DATA_DIR/processed
    python 02_prepare.py --dataset wustl    --csv RUTA.csv --out DATA_DIR/processed
    python 02_prepare.py --dataset edgeiiot --csv RUTA.csv --out DATA_DIR/processed --seed 1     # otra partición
    python 02_prepare.py --dataset edgeiiot --csv RUTA.csv --out DATA_DIR/processed --split temporal

Genera en <out>/<dataset>/ (o <dataset>_seed<N> si --seed no es 42, <dataset>_temporal con --split temporal):
    train.parquet, val.parquet, test.parquet   (variables + label_multi + label_bin)
    meta.json                                  (columnas, clases, duplicados, etc.)

Decisiones de protocolo (van al apartado de metodología del artículo):
  * Se eliminan identificadores (IP, marcas de tiempo, puertos, payloads) para evitar
    que el modelo aprenda el escenario de captura en lugar del ataque.
  * Edge-IIoTset: se eliminan las filas sin hora válida en frame.time. Son TODAS las de DDoS_UDP y
    MITM: tienen las columnas desplazadas (puertos e índices de flujo caen en icmp.seq_le,
    dns.qry.name, tcp.len...) y sin esos valores cada clase se queda en un único vector.
  * WUSTL-IIoT-2021: IdleTime sigue el orden de captura sin coincidir en fecha con StartTime.
  * Se eliminan duplicados exactos ANTES de partir, para que una misma fila no
    aparezca en train y en test.
  * Partición estratificada 70/15/15 con semilla fija (--split random, la del artículo).
  * --split temporal: dentro de cada clase, las filas se ordenan por su marca de tiempo y el
    primer 70 % va a train, el 15 % siguiente a val y el último 15 % a test. Así ninguna fila
    de test es anterior a las de train de su clase. En Edge-IIoTset el orden es el de la hora del
    día, porque el CSV perdió la fecha. NO separa conexiones: las que cruzan un corte quedan a los
    dos lados. Se hace por clase porque cada ataque se capturó en una ventana de tiempo distinta.
  * --keep-columns: los duplicados se buscan sin las columnas conservadas, así que las filas y la
    partición son las mismas que sin ellas y las dos versiones se comparan sobre el mismo test.
  * El escalado NO se hace aquí: se ajusta solo con train dentro de cada modelo.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATASETS = {
    "edgeiiot": {
        "label_multi": "Attack_type",
        "label_bin": "Attack_label",
        "drop": [
            "frame.time", "ip.src_host", "ip.dst_host",
            "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
            "http.file_data", "http.request.full_uri", "http.request.uri.query",
            "icmp.transmit_timestamp", "tcp.options", "tcp.payload", "mqtt.msg",
            # Contiene fragmentos de payload (XSS, rutas) en lugar de la versión HTTP
            "http.request.version",
            # Identificadores de captura o de sesión, no comportamiento de red:
            # índice de flujo UDP en el pcap, ACK absoluto (depende del ISN aleatorio)
            # y checksums (dependen de IP, puertos y payload)
            "udp.stream", "tcp.ack_raw", "tcp.checksum", "icmp.checksum",
        ],
        "ports": ["tcp.srcport", "tcp.dstport", "udp.port"],
        "time": "frame.time",
        "require_time": True,   # sin hora válida = columnas desplazadas
    },
    "wustl": {
        "label_multi": "Traffic",
        "label_bin": "Target",
        # IdleTime: proxy del orden de captura (Spearman 0,999 con StartTime)
        "drop": ["StartTime", "LastTime", "IdleTime", "SrcAddr", "DstAddr", "sIpId", "dIpId"],
        "ports": ["Sport", "Dport"],
        "time": "StartTime",
    },
}

MAX_ONEHOT_LEVELS = 50
MIN_PER_CLASS = 10


def load(csv_path, cfg, keep_ports):
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = df.columns.str.strip()
    n_raw = len(df)

    for col in (cfg["label_multi"], cfg["label_bin"]):
        if col not in df.columns:
            raise SystemExit(f"Falta la columna de etiqueta '{col}'. Columnas: {list(df.columns)}")

    misaligned = {}
    if cfg.get("require_time"):
        ok = df[cfg["time"]].astype(str).str.contains(r"\d{1,2}:\d{2}:\d{2}")
        misaligned = {str(k).strip(): int(v) for k, v in df.loc[~ok, cfg["label_multi"]].value_counts().items()}
        df = df[ok].reset_index(drop=True)
        if misaligned:
            print(f"[aviso] filas sin hora válida (columnas desplazadas) eliminadas: {misaligned}")

    raw_time = df[cfg["time"]].copy() if cfg["time"] in df.columns else pd.Series([None] * len(df))
    to_drop = cfg["drop"] + ([] if keep_ports else cfg["ports"])
    missing = [c for c in to_drop if c not in df.columns]
    if missing:
        print(f"[aviso] columnas a eliminar que no existen (se ignoran): {missing}")
    df = df.drop(columns=[c for c in to_drop if c in df.columns])

    y_multi = df.pop(cfg["label_multi"]).astype(str).str.strip()
    y_bin = pd.to_numeric(df.pop(cfg["label_bin"]), errors="coerce").fillna(0).astype(int)
    return df, y_multi, y_bin, n_raw, [c for c in to_drop if c not in missing], raw_time, misaligned


def encode(df):
    """Convierte a numérico; one-hot para categóricas de baja cardinalidad."""
    onehot, dropped_high_card = [], []
    for col in list(df.columns):
        # is_numeric_dtype y no "== object": con pandas 3 el texto llega como dtype str
        if not pd.api.types.is_numeric_dtype(df[col]):
            as_num = pd.to_numeric(df[col], errors="coerce")
            if as_num.notna().mean() > 0.99:
                df[col] = as_num
            elif df[col].nunique(dropna=True) <= MAX_ONEHOT_LEVELS:
                onehot.append(col)
            else:
                dropped_high_card.append(col)
    if dropped_high_card:
        print(f"[aviso] categóricas con >{MAX_ONEHOT_LEVELS} niveles eliminadas: {dropped_high_card}")
        df = df.drop(columns=dropped_high_card)
    if onehot:
        for col in onehot:
            # En Edge-IIoTset el valor ausente aparece como "0" y como "0.0"
            df[col] = df[col].astype(str).str.strip().replace({"0.0": "0"})
        df = pd.get_dummies(df, columns=onehot, dummy_na=False, dtype=np.uint8)

    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    constant = [c for c in df.columns if df[c].nunique() <= 1]
    df = df.drop(columns=constant)
    df.columns = safe_names(df.columns)
    return df.astype(np.float32), onehot, dropped_high_card, constant


def safe_names(columns):
    """Nombres sin caracteres especiales (LightGBM rechaza los de JSON) y sin repetidos."""
    names, seen = [], {}
    for c in columns:
        name = re.sub(r"[^0-9A-Za-z_.\-]+", "_", str(c)).strip("_") or "col"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        names.append(name)
    return names


TIME_OF_DAY = re.compile(r"(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)")


def parse_time(raw):
    """Marca de tiempo -> segundos (float). Prueba, por este orden: número (época Unix),
    fecha completa y solo la hora del día. En Edge-IIoTset la columna frame.time perdió el mes
    y el día al partir el CSV por comas (queda «2021 11:44:10.081753000»), así que se usa la hora
    del día; dentro de una clase basta para ordenar si la captura no cruza la medianoche.
    Devuelve (segundos, método)."""
    s = raw.astype(str).str.strip()
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.95 and num.median() > 1e8:
        return num.to_numpy(dtype=float), "epoch"
    # «2021 11:44:10.081753000» (año y hora, sin mes ni día) no se interpreta como fecha: solo vale la hora
    year_and_time = s.str.match(r"^\d{4}\s+\d{1,2}:\d{2}:").mean() > 0.95
    if not year_and_time:
        dt = pd.to_datetime(s, errors="coerce", format="mixed")
        if dt.notna().mean() > 0.95:
            return (dt - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(), "datetime"
    parts = s.str.extract(TIME_OF_DAY)
    sec = (pd.to_numeric(parts[0], errors="coerce") * 3600 + pd.to_numeric(parts[1], errors="coerce") * 60
           + pd.to_numeric(parts[2], errors="coerce"))
    return sec.to_numpy(dtype=float), "time_of_day"


def temporal_split(full, time_s):
    """70/15/15 por clase en orden temporal (las filas sin hora válida van al final, a test)."""
    parts = {"train": [], "val": [], "test": []}
    for _, idx in full.groupby("label_multi").indices.items():
        order = idx[np.argsort(np.nan_to_num(time_s[idx], nan=np.inf), kind="stable")]
        n = len(order)
        n_tr, n_va = int(round(0.70 * n)), int(round(0.15 * n))
        parts["train"].append(order[:n_tr])
        parts["val"].append(order[n_tr:n_tr + n_va])
        parts["test"].append(order[n_tr + n_va:])
    return [full.iloc[np.sort(np.concatenate(parts[k]))] for k in ("train", "val", "test")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-ports", action="store_true", help="no eliminar los puertos")
    ap.add_argument("--seed", type=int, default=42,
                    help="semilla de la partición aleatoria (42 = la del artículo; otra -> <dataset>_seed<N>)")
    ap.add_argument("--split", choices=["random", "temporal"], default="random",
                    help="temporal = 70/15/15 por clase en orden de captura (-> <dataset>_temporal)")
    ap.add_argument("--keep-columns", nargs="+", default=[], metavar="COL",
                    help="conservar columnas que se eliminan por defecto, para medir su efecto (-> <dataset>_keep<COL>)")
    ap.add_argument("--no-dedup", action="store_true",
                    help="no eliminar duplicados (solo para medir su efecto; guarda en <dataset>_nodedup)")
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    name = args.dataset + ("_nodedup" if args.no_dedup else "")
    if args.keep_columns:
        unknown = [c for c in args.keep_columns if c not in cfg["drop"]]
        if unknown:
            raise SystemExit(f"--keep-columns: no se eliminan por defecto: {unknown}")
        cfg = dict(cfg, drop=[c for c in cfg["drop"] if c not in args.keep_columns])
        name += "_keep" + "_".join(args.keep_columns)
    if args.split == "temporal":
        name += "_temporal"
    elif args.seed != 42:
        name += f"_seed{args.seed}"
    out = Path(args.out) / name
    out.mkdir(parents=True, exist_ok=True)

    X, y_multi, y_bin, n_raw, dropped, raw_time, misaligned = load(args.csv, cfg, args.keep_ports)
    X, onehot, high_card, constant = encode(X)
    time_info = {}
    if args.split == "temporal":
        time_s, method = parse_time(raw_time)
        examples = raw_time.astype(str).head(5).tolist()
        time_info = {"time_column": cfg["time"], "time_parse_method": method,
                     "time_parsed_fraction": float(np.isfinite(time_s).mean()), "time_examples": examples}
        print(f"marca de tiempo '{cfg['time']}': método {method}, "
              f"{100 * time_info['time_parsed_fraction']:.1f} % leída; ejemplos {examples}")
        if time_info["time_parsed_fraction"] < 0.95:
            print("[AVISO] menos del 95 % de las marcas de tiempo se han podido leer: revisa el formato de la columna")
        # Orden temporal antes de quitar duplicados: se conserva la primera aparición de cada fila
        order = np.argsort(np.nan_to_num(time_s, nan=np.inf), kind="stable")
        X, y_multi, y_bin = X.iloc[order].reset_index(drop=True), y_multi.iloc[order], y_bin.iloc[order]
        time_s = time_s[order]

    # Duplicados exactos (variables + etiqueta) y filas contradictorias (mismas variables, distinta etiqueta)
    full = X.assign(label_multi=y_multi.values, label_bin=y_bin.values)
    if args.split == "temporal":
        full["_time"] = time_s
    feat_cols = list(X.columns)
    kept_extra = safe_names(args.keep_columns)
    dedup_cols = [c for c in feat_cols if c not in kept_extra]   # mismas filas con y sin --keep-columns
    if len(dedup_cols) != len(feat_cols) - len(kept_extra):
        raise SystemExit(f"--keep-columns: columna constante o codificada, no se puede comparar: {args.keep_columns}")
    dup_mask = full.duplicated(subset=dedup_cols + ["label_multi", "label_bin"])
    n_dups = int(dup_mask.sum())
    contradictory = int(full[~dup_mask].duplicated(subset=dedup_cols, keep=False).sum())
    if not args.no_dedup:
        full = full[~dup_mask]

    # Clases muy pequeñas no se pueden estratificar en 3 particiones
    counts = full["label_multi"].value_counts()
    rare = counts[counts < MIN_PER_CLASS].index.tolist()
    if rare:
        print(f"[aviso] clases con <{MIN_PER_CLASS} filas eliminadas: {rare}")
        full = full[~full["label_multi"].isin(rare)]

    if args.split == "temporal":
        train, val, test = temporal_split(full, full.pop("_time").to_numpy())
    else:
        train, tmp = train_test_split(full, test_size=0.30, stratify=full["label_multi"], random_state=args.seed)
        val, test = train_test_split(tmp, test_size=0.50, stratify=tmp["label_multi"], random_state=args.seed)
    for part_name, part in (("train", train), ("val", val), ("test", test)):
        part.reset_index(drop=True).to_parquet(out / f"{part_name}.parquet", index=False)

    meta = {
        "dataset": args.dataset,
        "source_csv": str(args.csv),
        "seed": args.seed,
        "split": args.split,
        **time_info,
        "rows_raw": n_raw,
        "misaligned_rows_removed": misaligned,
        "dedup": not args.no_dedup,
        "rows_after_dedup": int(len(full)),
        "exact_duplicates": int(n_dups),
        "contradictory_rows": contradictory,
        "kept_columns_ignored_in_dedup": kept_extra,
        "dropped_identifier_cols": dropped,
        "onehot_cols": onehot,
        "dropped_high_cardinality_cols": high_card,
        "dropped_constant_cols": constant,
        "n_features": len(feat_cols),
        "features": feat_cols,
        "class_counts": {k: int(v) for k, v in full["label_multi"].value_counts().items()},
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    print(f"\n== {out.name} ==")
    print(f"filas originales: {n_raw:,} | duplicados exactos: {n_dups:,} "
          f"({'conservados' if args.no_dedup else 'eliminados'}) | contradictorias: {contradictory:,}")
    print(f"variables finales: {len(feat_cols)} | train/val/test: {len(train):,}/{len(val):,}/{len(test):,}")
    print("clases:")
    for k, v in meta["class_counts"].items():
        print(f"  {k:<28}{v:>10,}")
    print(f"guardado en {out}")


if __name__ == "__main__":
    main()
