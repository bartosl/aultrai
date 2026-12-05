#!/usr/bin/env python3
"""INK-060 loop-stage comparator.

Reference: P*/loop/index.txt + <stage>.f32 (last prompt token, f32).
Engine:    the same <stage>.f32 names in an output directory.

Usage:
    python compare_loops.py REF/P1/loop OURS [--tol=2e-3] [--list]

Exit: 0 all stages PASS, 1 mismatch/missing, 2 bad arguments.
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
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 7:
                out.append({"name": p[0], "shape": tuple(int(x) for x in p[2:5]),
                            "n_tokens": int(p[5]), "n_floats": int(p[6])})
    return out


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
    idx = os.path.join(ref, "index.txt")
    if not os.path.exists(idx):
        print("SKIP: missing %s" % idx)
        return 2
    stages = read_index(idx)
    if "--list" in flags:
        for s in stages:
            print("%-40s shape=%s tokens=%d floats=%d" %
                  (s["name"], s["shape"], s["n_tokens"], s["n_floats"]))
        return 0

    ok = True
    for s in stages:
        rp = os.path.join(ref, s["name"] + ".f32")
        op = os.path.join(ours, s["name"] + ".f32")
        if not os.path.exists(rp):
            print("%-40s FAIL (missing reference)" % s["name"])
            ok = False
            continue
        if not os.path.exists(op):
            print("%-40s SKIP (missing engine dump)" % s["name"])
            ok = False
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
        print("%-40s n=%-6d max_abs=%.6g rel=%.3g bad=%-4d -> %s" %
              (s["name"], len(a), max_abs, rel, bad, status))
    print("LOOPS: %s" % ("PASS" if ok else "DIVERGE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
