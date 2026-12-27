#!/usr/bin/env python3
"""INK-059 layer-0 substage comparator.

Reference layout (produced by tests/inkling_pass0_reference.ps1):
    REF/layer0/index.txt   one line per stage:
        <name> <nd> <n0> <n1> <n2> <n_tokens> <n_floats>
    REF/layer0/<name>.f32  little-endian f32, the LAST prompt token slice,
                           shaped [n0, n1, n2] (n0*n1*n2 floats).

The engine writes the same <name>.f32 files (same last-token slice) and this
tool reports max abs / relative error per stage. Names carry the layer index:
`attn_in_q-0.f32`, `ffn_moe_situ-0.f32`, etc.

Usage:
    python compare_layer0.py REF/layer0 OURS [--tol 2e-3] [--list]

Exit: 0 all stages PASS (or --list), 1 any mismatch/missing, 2 bad arguments.
"""
import os
import struct
import sys

DEFAULT_TOL = 2e-3


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    if len(b) % 4:
        raise ValueError("not f32: %s" % path)
    return struct.unpack("<%df" % (len(b) // 4), b)


def read_index(path):
    stages = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) < 7:
                continue
            stages.append({"name": p[0], "nd": int(p[1]),
                           "shape": tuple(int(x) for x in p[2:5]),
                           "n_tokens": int(p[5]), "n_floats": int(p[6])})
    return stages


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        return 2
    ref, ours = args
    tol = DEFAULT_TOL
    for a in flags:
        if a.startswith("--tol="):
            tol = float(a.split("=", 1)[1])
    index = os.path.join(ref, "index.txt")
    if not os.path.exists(index):
        print("SKIP: missing %s" % index)
        return 2
    stages = read_index(index)
    if not stages:
        print("SKIP: empty index %s" % index)
        return 2
    if "--list" in flags:
        for s in stages:
            print("%-28s shape=%s tokens=%d floats=%d" %
                  (s["name"], s["shape"], s["n_tokens"], s["n_floats"]))
        return 0

    ok = True
    missing = 0
    for s in stages:
        rp = os.path.join(ref, s["name"] + ".f32")
        op = os.path.join(ours, s["name"] + ".f32")
        if not os.path.exists(rp):
            print("%-28s FAIL (missing reference file %s)" % (s["name"], rp))
            ok = False
            continue
        if not os.path.exists(op):
            print("%-28s SKIP (missing engine dump %s)" % (s["name"], op))
            missing += 1
            continue
        a, b = load(rp), load(op)
        n = min(len(a), len(b))
        max_abs = 0.0
        num = den = 0.0
        bad = 0
        for i in range(n):
            d = a[i] - b[i]
            ad = abs(d)
            max_abs = max(max_abs, ad)
            num += d * d
            den += a[i] * a[i]
            if ad > tol:
                bad += 1
        rel = (num / den) ** 0.5 if den > 0.0 else 0.0
        status = "PASS" if (bad == 0 and len(a) == len(b)) else "FAIL"
        if status == "FAIL":
            ok = False
        print("%-28s n=%-6d max_abs=%.6g rel=%.3g bad=%-4d -> %s" %
              (s["name"], len(a), max_abs, rel, bad, status))

    if missing:
        print("MISSING: %d stage(s) had no engine dump" % missing)
        ok = False
    print("LAYER0: %s" % ("PASS" if ok else "DIVERGE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
