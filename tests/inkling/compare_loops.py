#!/usr/bin/env python3
"""INK-060 loop pass-1/2 stage comparator (INK-031 consumer).

Compares the engine's env-gated dump (AULTRAI_INK_LOOP_DUMP) with the pinned
llama.cpp loop reference. Stage names/layout follow the INK-060 schema:

  loop_p{1,2}_l{6,11,17}_msg_query.f32     [4][E] (query index fastest)
  loop_p{1,2}_l{6,11,17}_bank_out.f32      [E]
  loop_p{1,2}_l{6,11,17}_bank_in_0.f32     [E]
  loop_p{1,2}_l{6,11,17}_ctrl_{Q,K,V,FFN}_out.f32  [E]

Usage: compare_loops.py <ref_dir> <engine_dir> [--tol 2e-3]
Exit 0 only when every stage is within the absolute tolerance.
"""
import argparse
import os
import struct
import sys

PASSES = (1, 2)
LAYERS = (6, 11, 17)
STAGES = ("msg_query", "bank_out", "bank_in_0", "ctrl_Q_out", "ctrl_K_out",
          "ctrl_V_out", "ctrl_FFN_out")


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    return struct.unpack("<%df" % (len(b) // 4), b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("ours")
    ap.add_argument("--tol", type=float, default=2e-3)
    a = ap.parse_args()
    ok = True
    missing = 0
    worst = 0.0
    for p in PASSES:
        for l in LAYERS:
            for s in STAGES:
                name = "loop_p%d_l%d_%s.f32" % (p, l, s)
                rp, op = os.path.join(a.ref, name), os.path.join(a.ours, name)
                if not os.path.exists(rp) or not os.path.exists(op):
                    print("%-34s SKIP (missing %s)" %
                          (name, "ref" if not os.path.exists(rp) else "engine"))
                    missing += 1
                    ok = False
                    continue
                x, y = load(rp), load(op)
                n = min(len(x), len(y))
                mx = 0.0
                num = den = 0.0
                bad = 0
                for i in range(n):
                    d = x[i] - y[i]
                    mx = max(mx, abs(d))
                    num += d * d
                    den += x[i] * x[i]
                    if abs(d) > a.tol:
                        bad += 1
                rel = (num / den) ** 0.5 if den > 0 else 0.0
                worst = max(worst, rel)
                status = "PASS" if (bad == 0 and len(x) == len(y)) else "FAIL"
                if status == "FAIL":
                    ok = False
                print("%-34s n=%-6d max %.4g rel %.4g bad=%-5d -> %s" %
                      (name, len(x), mx, rel, bad, status))
    print("LOOPS: %s (worst rel %.4g%s)" %
          ("PASS" if ok else "DIVERGE", worst,
           ", %d missing" % missing if missing else ""))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
