#!/usr/bin/env python3
"""Per-layer comparison of two checkpoints written by HloCheckTool --write-state.

usage: compare_state.py PACKAGE_DIR A-state.bin B-state.bin [--buckets 0,32,512,2048]

The blobs are in the Java model's checkpoint codec layout (Qwen4: Qwen4ExpCheckpointCodec):
  for each attention layer in layer order (the draft block last): K [P, kv] f16, V [P, kv] f16,
  and for a QSA layer the indexer rows [P, 2*width] f16; cell_position [P, 3] i32;
  for each recurrent layer: recurrent state f32, conv state f32; ple_history f32; mtp_hidden f32;
  the PLE window i32; rope_delta i32.
The slot shapes come from PACKAGE_DIR/manifest.json, P from the file size.

Per attention layer it prints the relative error |a-b|/|b| of the K and V rows (and the raw
indexer keys) by position bucket: K/V rows are the layer's input projected at every position, so
the error by depth and position shows where the two sides part. Per recurrent layer the relative
error of the delta state and of the conv history (the last rows of the layer's qkv projection).
"""
import json
import re
import sys

import numpy as np


def shape(t):
    m = re.match(r"tensor<(.*)x(\w+)>", t)
    dims = [int(d) for d in m.group(1).split("x")]
    return dims, m.group(2)


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    buckets = [0, 32, 512, 2048]
    if "--buckets" in argv:
        buckets = [int(x) for x in argv[argv.index("--buckets") + 1].split(",")]
        args.remove(argv[argv.index("--buckets") + 1])
    pkg, fa, fb = args[:3]
    slots = {s["name"]: shape(s["type"]) for s in json.load(open(pkg + "/manifest.json"))["state"]}
    layers = sorted({int(n.split(".")[1]) for n in slots if n.startswith("blk.")})
    attn = [l for l in layers if f"blk.{l}.key_cache" in slots]
    rec = [l for l in layers if f"blk.{l}.recurrent_state" in slots]

    def size(name):
        return int(np.prod(slots[name][0])) if name in slots else 0

    per_pos = 3 * 4
    for l in attn:
        per_pos += 2 * 2 * slots[f"blk.{l}.key_cache"][0][1]
        if f"blk.{l}.index_cache" in slots:
            per_pos += 2 * slots[f"blk.{l}.index_cache"][0][1]
    residue = 4 * sum(size(f"blk.{l}.recurrent_state") + size(f"blk.{l}.conv_state") for l in rec)
    residue += 4 * (size("ple_history") + size("mtp_hidden") + size("ple_window") + 1)

    blobs = []
    for f in (fa, fb):
        b = np.fromfile(f, dtype=np.uint8)
        P, r = divmod(len(b) - residue, per_pos)
        if r:
            raise SystemExit(f"{f}: {len(b)} bytes do not fit the layout ({per_pos}/position, residue {residue})")
        blobs.append((b, P))
    if blobs[0][1] != blobs[1][1]:
        raise SystemExit(f"positions differ: {blobs[0][1]} vs {blobs[1][1]}")
    P = blobs[0][1]
    edges = [x for x in buckets if x < P] + [P]

    class Reader:
        def __init__(self, b):
            self.b, self.o = b, 0

        def take(self, count, dtype):
            n = count * np.dtype(dtype).itemsize
            v = self.b[self.o:self.o + n].view(dtype)
            self.o += n
            return v

    ra, rb = Reader(blobs[0][0]), Reader(blobs[1][0])

    def rel_rows(a, b):
        a, b = a.astype(np.float64), b.astype(np.float64)
        return np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-30)

    def by_bucket(r):
        return " ".join(f"{np.mean(r[s:e]):8.2e}" for s, e in zip(edges, edges[1:]))

    head = " ".join(f"{f'[{s},{e})':>8s}" for s, e in zip(edges, edges[1:]))
    print(f"positions {P}; relative error |a-b|/|b| per row, mean by position bucket")
    print(f"{'slot':28s} {head}   {'max row':>8s} {'at':>5s}")
    for l in attn:
        kv = slots[f"blk.{l}.key_cache"][0][1]
        for part in ("K", "V"):
            r = rel_rows(ra.take(P * kv, "<f2").reshape(P, kv), rb.take(P * kv, "<f2").reshape(P, kv))
            print(f"blk.{l}.{part:24s} {by_bucket(r)}   {r.max():8.2e} {r.argmax():5d}")
        if f"blk.{l}.index_cache" in slots:
            w2 = slots[f"blk.{l}.index_cache"][0][1]
            a = ra.take(P * w2, "<f2").reshape(P, w2)
            b = rb.take(P * w2, "<f2").reshape(P, w2)
            r = rel_rows(a[:, : w2 // 2], b[:, : w2 // 2])
            print(f"blk.{l}.{'index raw':24s} {by_bucket(r)}   {r.max():8.2e} {r.argmax():5d}")
    ca, cb = ra.take(P * 3, "<i4"), rb.take(P * 3, "<i4")
    print(f"cell_position equal: {np.array_equal(ca, cb)}")
    print(f"{'slot':28s} {'rel err':>8s} {'max |a-b|':>10s} {'max |b|':>9s}")

    def whole(name, n):
        a = ra.take(n, "<f4").astype(np.float64)
        b = rb.take(n, "<f4").astype(np.float64)
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)
        print(f"{name:28s} {rel:8.2e} {np.abs(a - b).max():10.3e} {np.abs(b).max():9.3e}")

    for l in rec:
        whole(f"blk.{l}.recurrent_state", size(f"blk.{l}.recurrent_state"))
        whole(f"blk.{l}.conv_state", size(f"blk.{l}.conv_state"))
    if "ple_history" in slots:
        whole("ple_history", size("ple_history"))
    if "mtp_hidden" in slots:
        whole("mtp_hidden", size("mtp_hidden"))
    wa, wb = ra.take(size("ple_window") + 1, "<i4"), rb.take(size("ple_window") + 1, "<i4")
    print(f"window + rope_delta equal: {np.array_equal(wa, wb)} ({wa.tolist()} / {wb.tolist()})")
    if ra.o != len(blobs[0][0]):
        raise SystemExit(f"read {ra.o} of {len(blobs[0][0])} bytes")


if __name__ == "__main__":
    main(sys.argv[1:])
