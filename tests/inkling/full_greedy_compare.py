#!/usr/bin/env python3
"""Full 3-pass greedy parity check for Inkling (INK-031).

Runs the engine with AU_GEN_IDS + AU_GEN_TOPK and compares each step against
the INK-058 full-model reference (greedy-prompts.json):

  * exact: the generated id equals the reference chosen id;
  * near-tie: it differs, but the reference id is in the engine top-10 and its
    engine logit is within Q8_NEAR (1.0) of the engine top-1. This is the same
    q8 numerical contract used by the pass-0 gate;
  * hard mismatch otherwise.

Exit 0 when every step is exact or a near-tie, 1 otherwise.
"""
import argparse
import json
import os
import re
import subprocess
import sys

Q8_NEAR = 1.0
TOPK = 10

TOPK_RE = re.compile(r"\[topk\] step=(\d+)((?: \d+=-?\d+(?:\.\d+)?)*)")
PAIR_RE = re.compile(r"(\d+)=(-?\d+(?:\.\d+)?)")


def run_engine(engine, model, prompt, n):
    env = dict(os.environ)
    env["AU_GEN_IDS"] = "1"
    env["AU_GEN_TOPK"] = str(TOPK)
    cp = subprocess.run(
        [engine, "--gen-raw", prompt, "-n", str(n), "--temp", "0", "--model", model],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace")
    ids = []
    topk = {}
    for line in cp.stdout.splitlines():
        if "genids:" in line:
            tail = line.split("genids:", 1)[1]
            ids = [int(x) for x in tail.split()]
    for m in TOPK_RE.finditer(cp.stdout):
        step = int(m.group(1))
        pairs = [(int(a), float(b)) for a, b in PAIR_RE.findall(m.group(2))]
        topk[step] = pairs
    return ids, topk, cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", default=os.path.join("tests", "reference", "inkling"))
    ap.add_argument("--n", type=int, default=16)
    a = ap.parse_args()

    g = json.load(open(os.path.join(a.ref, "greedy-prompts.json"), encoding="utf-8"))
    by_id = {r["id"]: r for r in g["results"]}
    ok_all = True
    for pid in ("P1", "P2", "P3"):
        r = by_id[pid]
        ref = r["tokens"][: a.n]
        ids, topk, cp = run_engine(a.engine, a.model, r["prompt"], a.n)
        exact = 0
        first = None
        delta = None
        got_first = None
        for step, want in enumerate(ref):
            got = ids[step] if step < len(ids) else None
            if got == want:
                exact += 1
                continue
            first = step
            got_first = got
            delta = dict(topk.get(step, [])).get(want)
            break
        near = (first is not None and delta is not None and -Q8_NEAR <= delta <= 0.0)
        ok = (first is None) or near
        ok_all &= ok
        if first is None:
            print("%s: exact=%d/%d -> PASS" % (pid, exact, len(ref)))
        else:
            ds = "n/a" if delta is None else "%.4f" % delta
            gs = "?" if got_first is None else "%d" % got_first
            print("%s: exact until step %d (%d/%d), first divergence ref=%d engine=%s "
                  "engine_delta=%s -> %s" %
                  (pid, first, exact, len(ref), ref[first], gs, ds,
                   "PASS (q8 near-tie)" if near else "FAIL (hard)"))
            # Show whether the branch rejoins the reference continuation.
            for s in range(first + 1, len(ref)):
                tail = ref[s:]
                if ids[1:1 + len(tail)] == tail:
                    print("  resync: engine[1:] == ref[%d:] (%d tokens)" % (s, len(tail)))
                    break
        if not ids:
            print("  (no genids parsed; rc=%d)" % cp.returncode)
    print("FULL GREEDY: %s" % ("PASS" if ok_all else "FAIL"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
