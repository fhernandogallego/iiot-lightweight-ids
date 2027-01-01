"""Packet table with the Edge-IIoTset fields from IoT-23 captures (no payloads are written).

    python 21_iot23_packets.py --data iot23 --out iot23_packets

Needs the individual scenarios as published, pcap files plus bro/conn.log.labeled for malware captures.
One row per packet. Relative TCP numbers follow the Wireshark rules and continue across the files of a scenario.
Packets outside the time window of a labelled flow are counted and dropped. Only numeric header fields, a connection key and the label are kept.
"""
import argparse
import bisect
import collections
import ipaddress
import itertools
import json
import lzma
import re
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = ["arp.opcode", "arp.hw.size", "icmp.seq_le", "http.content_length", "http.response", "tcp.ack",
          "tcp.connection.fin", "tcp.connection.rst", "tcp.connection.syn", "tcp.connection.synack", "tcp.flags",
          "tcp.flags.ack", "tcp.len", "tcp.seq", "dns.qry.name.len", "dns.qry.type", "dns.qry.qu"]
POS = {n: i for i, n in enumerate(FIELDS)}
METHOD = re.compile(rb"^(GET|POST|HEAD|PUT|DELETE|OPTIONS|TRACE|PATCH|CONNECT|M-SEARCH|NOTIFY|SUBSCRIBE|UNSUBSCRIBE) \S")
TOLERANCE = 1e-3  # seconds
LENGTH = re.compile(rb"\r\ncontent-length: *(\d{1,9})", re.I)


def packets(path):
    """Yield (time, link-layer bytes, link type) from a classic pcap file."""
    with (lzma.open(path) if path.suffix == ".xz" else open(path, "rb")) as f:
        head = f.read(24)
        magic = head[:4]
        order = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
        if magic not in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            raise ValueError(f"Not a classic pcap: {path}")
        scale = 1e-9 if b"\x3c" in magic else 1e-6
        link = struct.unpack(order + "I", head[20:24])[0] & 0xFFFF
        rec = struct.Struct(order + "IIII")
        while len(h := f.read(16)) == 16:
            sec, frac, size, _ = rec.unpack(h)
            data = f.read(size)
            if len(data) < size:
                return
            yield sec + frac * scale, data, link


def http(payload, row):
    m = METHOD.match(payload)
    if not m and not payload.startswith(b"HTTP/1."):
        return "0"
    if n := LENGTH.search(payload[:4096]):
        row[POS["http.content_length"]] = int(n[1])
    if not m:
        row[POS["http.response"]] = 1
    return m[1].decode() if m else "0"


def dns(data, row):
    if len(data) < 17 or struct.unpack(">H", data[4:6])[0] == 0:
        return
    i, size = 12, 0
    while i < len(data) and data[i] and data[i] < 64:
        size += data[i] + 1
        i += data[i] + 1
    if i + 5 <= len(data) and data[i] == 0:
        kind, cls = struct.unpack(">HH", data[i + 1:i + 5])
        row[POS["dns.qry.name.len"]], row[POS["dns.qry.type"]] = max(size - 1, 0), kind
        row[POS["dns.qry.qu"]] = cls >> 15


def read(path, base=None):
    """Pass the same dictionary as base to keep TCP numbering across consecutive files."""
    base, rows, meta = {} if base is None else base, [], []
    for t, b, link in packets(path):
        row, method, proto, src, dst, sp, dp = [0] * len(FIELDS), "0", "other", "", "", 0, 0
        if link == 1:
            et, o = struct.unpack(">H", b[12:14])[0] if len(b) >= 14 else 0, 14
            while et in (0x8100, 0x88A8) and len(b) >= o + 4:
                et, o = struct.unpack(">H", b[o + 2:o + 4])[0], o + 4
        elif link == 113:
            et, o = struct.unpack(">H", b[14:16])[0] if len(b) >= 16 else 0, 16
        else:
            raise ValueError(f"Unsupported link type {link}")
        nxt, end = None, len(b)
        if et == 0x0806 and len(b) >= o + 28:
            proto, src, dst = "arp", b[o + 14:o + 18].hex(), b[o + 24:o + 28].hex()
            row[POS["arp.hw.size"]], row[POS["arp.opcode"]] = b[o + 4], struct.unpack(">H", b[o + 6:o + 8])[0]
        elif et == 0x0800 and len(b) >= o + 20:
            total, frag = struct.unpack(">H", b[o + 2:o + 4])[0], struct.unpack(">H", b[o + 6:o + 8])[0] & 0x1FFF
            src, dst, end = ".".join(map(str, b[o + 12:o + 16])), ".".join(map(str, b[o + 16:o + 20])), o + total
            nxt, o, proto = (None if frag else b[o + 9]), o + (b[o] & 15) * 4, "ip"
        elif et == 0x86DD and len(b) >= o + 40:
            src, dst, nxt = str(ipaddress.ip_address(b[o + 8:o + 24])), str(ipaddress.ip_address(b[o + 24:o + 40])), b[o + 6]
            end, o, proto = o + 40 + struct.unpack(">H", b[o + 4:o + 6])[0], o + 40, "ip6"
        if nxt == 6 and len(b) >= o + 20:
            proto = "tcp"
            sp, dp, seq, ack, off, fl = struct.unpack(">HHIIBB", b[o:o + 14])
            flags = ((off & 1) << 8) | fl
            size = max(end - o - (off >> 4) * 4, 0)
            me, other = (src, sp, dst, dp), (dst, dp, src, sp)
            syn, isack = fl & 2, fl & 16
            if syn:
                if not isack and base.get(me) != seq:
                    base.pop(other, None)
                base[me] = seq
            elif me not in base:
                base[me] = (seq - 1) % 2**32
            if isack and other not in base:
                base[other] = (ack - 1) % 2**32
            vals = {"tcp.seq": (seq - base[me]) % 2**32, "tcp.ack": (ack - base[other]) % 2**32 if isack else 0,
                    "tcp.len": size, "tcp.flags": flags, "tcp.flags.ack": int(isack > 0),
                    "tcp.connection.syn": int(syn > 0 and not isack), "tcp.connection.synack": int(syn > 0 and isack > 0),
                    "tcp.connection.fin": fl & 1, "tcp.connection.rst": int(fl & 4 > 0)}
            for k, v in vals.items():
                row[POS[k]] = v
            if size:
                method = http(b[o + (off >> 4) * 4:end], row)
        elif nxt == 17 and len(b) >= o + 8:
            proto = "udp"
            sp, dp = struct.unpack(">HH", b[o:o + 4])
            if {sp, dp} & {53, 5353, 5355}:
                dns(b[o + 8:end], row)
            elif 1900 in (sp, dp):
                method = http(b[o + 8:end], row)
        elif nxt == 1 and len(b) >= o + 8:
            proto = "icmp"
            if b[o] in (0, 8):
                row[POS["icmp.seq_le"]] = struct.unpack("<H", b[o + 6:o + 8])[0]
        elif nxt == 58:
            proto = "icmp"
        rows.append(row)
        meta.append((t, proto, src, sp, dst, dp, method))
    X = pd.DataFrame(np.array(rows, dtype=np.int64), columns=FIELDS)
    return X.join(pd.DataFrame(meta, columns=["time", "proto", "src", "sport", "dst", "dport", "http.request.method"]))


def key(r):
    proto, src, sp, dst, dp = r
    if proto == "tcp":
        return "tcp " + " ".join(sorted((f"{src}:{sp}", f"{dst}:{dp}")))
    return f"{proto} " + " ".join(sorted((src, dst))) + (f" {min(sp, dp)}" if proto == "udp" else "")


def label(d, log):
    """Label each packet with the Zeek flow that contains it."""
    flows = collections.defaultdict(list)
    with open(log, encoding="utf8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                names = line.split("\t")[1:] if line.startswith("#fields") else None
                if names:
                    names = re.split(r"\s+", line.strip())[1:]
                    ix = {n: i for i, n in enumerate(names)}
                continue
            v = re.split(r"\t|   +", line.strip())
            t0 = float(v[ix["ts"]])
            dur = v[ix["duration"]]
            tag = v[-1] if v[-2].lower() != "benign" and v[-1] not in ("-", "") else v[-2]
            # Zeek stores the ICMP type and code in the port fields
            a, b = (0, 0) if v[ix["proto"]] == "icmp" else (int(v[ix["id.orig_p"]]), int(v[ix["id.resp_p"]]))
            ends = sorted(((v[ix["id.orig_h"]], a), (v[ix["id.resp_h"]], b)))
            flows[(v[ix["proto"]], *ends)].append((t0, t0 + (0 if dur == "-" else float(dur)), tag))
    for k, v in flows.items():
        v.sort()
        flows[k] = v, np.maximum.accumulate([x[1] for x in v])
    out = []
    for t, p, s, sp, e, dp in d[["time", "proto", "src", "sport", "dst", "dport"]].itertuples(index=False):
        c, last = flows.get((p, *sorted(((s, sp), (e, dp)))), ((), ()))
        # Latest flow with these endpoints whose window holds the packet, within TOLERANCE
        i, tag = bisect.bisect_right(c, (t + TOLERANCE, np.inf, "")) - 1, None
        while i >= 0 and last[i] >= t - TOLERANCE:
            if c[i][1] >= t - TOLERANCE:
                tag = "Normal" if c[i][2].lower() == "benign" else c[i][2]
                break
            i -= 1
        out.append(tag)
    return out


def capture(job):
    """All files of one scenario, in time order."""
    out, base = [], {}
    for path, name, log in job:
        d = read(path, base)
        d["label"] = label(d, log) if log else "Normal"
        d.insert(0, "capture", name)
        d["key"] = [key(r) for r in d[["proto", "src", "sport", "dst", "dport"]].itertuples(index=False, name=None)]
        out.append(d.drop(columns=["src", "dst", "sport", "dport"]))
    if any(a.time.iloc[-1] > b.time.iloc[0] for a, b in zip(out, out[1:])):
        raise ValueError("Files of a scenario overlap in time")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = collections.defaultdict(list)
    for p in sorted(p for p in args.data.rglob("*") if p.name.endswith((".pcap", ".pcap.xz"))):
        scenario = next(x for x in p.parts if x.startswith("CTU-"))
        log = p.parent / "bro/conn.log.labeled"
        if "Malware" in scenario and not log.exists():
            raise SystemExit(f"Missing labels: {log}")
        jobs[scenario].append((p, scenario + ("/" + p.parent.name if "Somfy" in p.parent.name else ""), log if "Malware" in scenario else None))
    info = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for d in itertools.chain.from_iterable(pool.map(capture, jobs.values())):
            name = d.capture.iloc[0]
            info[name] = dict(packets=len(d), unlabelled=int(d.label.isna().sum()),
                              labels=d.label.value_counts().to_dict(), protocols=d.proto.value_counts().to_dict())
            print(name, json.dumps(info[name]), flush=True)
            d.to_parquet(args.out / (name.replace("/", "_") + ".parquet"), index=False)
    (args.out / "captures.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
