"""Share of normal rows held by the largest connections in IoT-23, before and after deduplication.

    python 22_iot23_support.py --packets iot23_packets --out iot23_support.json

Same cleaning as 02_prepare.py: no identifiers, one-hot HTTP method, constant columns dropped and one row per
feature vector and label. Rule fixed before the data were read: the three largest keys must hold at least half of
the normal rows after deduplication in the benign captures, and a larger share than before it.
"""
import argparse
import json
from pathlib import Path
import runpy

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = ["capture", "time", "proto", "label", "key"]
DEVICES = {"4-1": "Philips Hue", "5-1": "Amazon Echo", "7-1": "Somfy"}


def load(folder):
    files = sorted(folder.glob("*.parquet"))
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    lost = int(d.label.isna().sum())
    d = d[d.label.notna()].reset_index(drop=True)
    # A connection may continue in the next daily file of the same scenario
    d["scenario"] = d.capture.str.split("/").str[0]
    d["key"] = d.scenario + " " + d.key
    return d, lost


def clean(d, drop=()):
    encode = runpy.run_path(str(HERE / "02_prepare.py"))["encode"]
    X = encode(d.drop(columns=OUT + ["scenario", *drop]).copy())[0]
    keep = ~X.assign(label_=d.label.to_numpy()).duplicated()
    return X, keep.to_numpy()


def share(keys):
    c = keys.value_counts()
    return dict(rows=int(c.sum()), keys=int(len(c)), **{f"top{k}": round(float(c.iloc[:k].sum() / c.sum()), 6) for k in (1, 2, 3, 10)},
                largest={k: int(v) for k, v in c.iloc[:5].items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    d, lost = load(args.packets)
    print("packets", len(d), "unlabelled", lost, d.label.value_counts().to_dict())
    benign = d.scenario.str.contains("Honeypot")
    sets = {"benign captures": benign}
    sets.update({v: d.scenario.str.endswith("Capture-" + k) & benign for k, v in DEVICES.items()})
    sets["all captures, normal"] = d.label == "Normal"
    result = {}
    for drop, tag in (((), "all features"), (("tcp.seq", "tcp.ack"), "without SEQ and ACK")):
        for name, m in sets.items():
            part = d[m].reset_index(drop=True)
            keep = clean(part, drop)[1]
            r = dict(before=share(part.key), after=share(part.key[keep]))
            result[f"{name} | {tag}"] = r
            print(f"\n{name} | {tag}")
            for k in ("before", "after"):
                print(f"  {k:6s}", {a: b for a, b in r[k].items() if a != "largest"})
            print("  largest after", r["after"]["largest"])
    main_r = result["benign captures | all features"]
    met = main_r["after"]["top3"] >= 0.5 and main_r["after"]["top3"] > main_r["before"]["top3"]
    result["rule met"] = bool(met)
    print("\nRULE MET:", met, main_r["before"]["top3"], "->", main_r["after"]["top3"])
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
