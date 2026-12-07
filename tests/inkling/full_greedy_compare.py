#!/usr/bin/env python3
"""Strict full-model parity for Inkling (INK-031).

Two independent checks per prompt:

1. Teacher-forced per-step logits (the gate), approved M1 contract:
       |delta logprob| at the reference CHOSEN token <= TOL (0.6)
       the reference chosen id is in the engine top-10
       teacher-forced argmax agreement >= MIN_ARGMAX (14/16)
   The max over the reference top-10 tail is printed as a diagnostic only.
   This is valid even when the greedy branch diverges because the context is
   always the reference prefix.

2. Greedy generation report (diagnostic only). Runs the real greedy trajectory
   and lists *every* step where the generated id differs from the reference.
   No resync/skip logic is applied and it does not gate.

PASS requires check 1 for P1-P3; the generated-id report never masks a failing
chosen-token logit.

Reference: tests/reference/inkling/greedy-prompts.json + logits/P*.json
(per-step chosen id and top-10 logprobs from the external reference run).
"""
import argparse
import heapq
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

TOL = 0.6
MIN_ARGMAX = 14
TOPK = 10


def load_logits(path):
    with open(path, "rb") as f:
        b = f.read()
    return struct.unpack("<%df" % (len(b) // 4), b)


def logprobs(lg):
    mx = max(lg)
    s = 0.0
    for v in lg:
        s += math.exp(v - mx)
    return [v - (mx + math.log(s)) for v in lg]


def topk_ids(lg, k):
    return heapq.nlargest(k, range(len(lg)), key=lambda j: lg[j])


def run(cmd, env):
    return subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, encoding="utf-8", errors="replace")


def tokenize_ids(engine, model, prompt):
    env = dict(os.environ)
    cp = run([engine, "--tokenize", prompt, "--model", model], env)
    for line in cp.stdout.splitlines():
        s = line.strip()
        if s.startswith("ids:"):
            return [int(x) for x in s.split("ids:", 1)[1].split()]
    return []


def gen_ids(engine, model, prompt, n):
    env = dict(os.environ)
    env["AU_GEN_IDS"] = "1"
    cp = run([engine, "--gen-raw", prompt, "-n", str(n), "--temp", "0", "--model", model], env)
    for line in cp.stdout.splitlines():
        if "genids:" in line:
            return [int(x) for x in line.split("genids:", 1)[1].split()]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", default=os.path.join("tests", "reference", "inkling"))
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--tol", type=float, default=TOL)
    a = ap.parse_args()

    greedy = json.load(open(os.path.join(a.ref, "greedy-prompts.json"), encoding="utf-8"))
    by_id = {r["id"]: r for r in greedy["results"]}
    ok_all = True
    tmp_root = tempfile.mkdtemp(prefix="ink_parity_")
    try:
        for pid in ("P1", "P2", "P3"):
            g = by_id[pid]
            prompt_ids = g["prompt_ids"]
            ref_tokens = g["tokens"][: a.n]
            logits_doc = json.load(open(os.path.join(a.ref, "logits", pid + ".json"),
                                        encoding="utf-8"))
            steps = logits_doc["steps"][: a.n]
            if len(steps) != a.n or len(ref_tokens) != a.n:
                print("%s: reference has %d/%d steps, expected %d -> FAIL" %
                      (pid, len(steps), len(ref_tokens), a.n))
                ok_all = False
                continue

            out_dir = os.path.join(tmp_root, pid)
            os.makedirs(out_dir, exist_ok=True)
            # Verify the engine tokenizes the stored prompt exactly like the
            # reference before attributing any divergence to the model.
            tok = tokenize_ids(a.engine, a.model, g["prompt"])
            tok_ok = tok == list(prompt_ids)
            if not tok_ok:
                print("%s: PROMPT IDS MISMATCH engine=%s ref=%s" %
                      (pid, tok, prompt_ids))
            else:
                print("%s: prompt ids OK (%d)" % (pid, len(prompt_ids)))
            # n steps need prompt + the first n-1 reference tokens.
            ids = list(prompt_ids) + list(ref_tokens[: a.n - 1])
            env = dict(os.environ)
            cp = run([a.engine, "--logits-ids", ",".join(str(x) for x in ids),
                      "--logits-prompt", str(len(prompt_ids)), "--logits-dir", out_dir,
                      "--model", a.model], env)
            if cp.returncode != 0:
                print("%s: engine logits-ids failed rc=%d\n%s" %
                      (pid, cp.returncode, cp.stderr[-400:]))
                ok_all = False
                continue

            gate_ok = tok_ok
            exact_argmax = 0
            max_chosen = 0.0
            max_tail = 0.0
            step_bad = []
            print("%s: teacher-forced per-step gate (chosen |dlogprob| <= %.3g, "
                  "rank <= %d, argmax >= %d/%d)" %
                  (pid, a.tol, TOPK, MIN_ARGMAX, a.n))
            for step, ref in enumerate(steps):
                path = os.path.join(out_dir, "step_%02d.f32" % step)
                if not os.path.exists(path):
                    print("  step %2d: MISSING engine logits -> FAIL" % step)
                    gate_ok = False
                    step_bad.append(step)
                    continue
                lg = load_logits(path)
                lp = logprobs(lg)
                eng_top = topk_ids(lg, TOPK)
                ref_chosen = int(ref["chosen"]["id"])
                ref_top = [(int(t["id"]), float(t["logprob"])) for t in ref["top"][:TOPK]]
                ref_lp = dict(ref_top)
                rank = 1 + sum(1 for v in lg if v > lg[ref_chosen])
                chosen_delta = abs(lp[ref_chosen] - ref_lp[ref_chosen])
                tail_delta = max(abs(lp[i] - ref_lp[i]) for i, _ in ref_top)
                max_chosen = max(max_chosen, chosen_delta)
                max_tail = max(max_tail, tail_delta)
                in_top10 = rank <= TOPK
                argmax_ok = eng_top[0] == ref_chosen
                if argmax_ok:
                    exact_argmax += 1
                step_ok = (chosen_delta <= a.tol) and in_top10
                gate_ok &= step_ok
                if not step_ok or not argmax_ok:
                    step_bad.append(step)
                    print("  step %2d %-4s argmax engine=%d ref=%d rank=%d "
                          "chosen|dlogprob|=%.4f tail_max=%.4f ref_margin=%.4f" %
                          (step, "PASS" if step_ok else "FAIL", eng_top[0], ref_chosen,
                           rank, chosen_delta, tail_delta,
                           ref_top[0][1] - ref_lp.get(ref_chosen, ref_top[0][1])))
            argmax_ok_all = exact_argmax >= MIN_ARGMAX
            gate_ok &= argmax_ok_all
            print("%s: per-step gate=%s exact_argmax=%d/%d (min %d) "
                  "max chosen|dlogprob|=%.4f max tail|dlogprob|=%.4f (diagnostic)" %
                  (pid, "PASS" if gate_ok else "FAIL", exact_argmax, a.n, MIN_ARGMAX,
                   max_chosen, max_tail))
            if not argmax_ok_all:
                print("%s: argmax agreement %d/%d < %d -> FAIL" %
                      (pid, exact_argmax, a.n, MIN_ARGMAX))

            ids_gen = gen_ids(a.engine, a.model, g["prompt"], a.n)
            diffs = [i for i in range(min(len(ids_gen), a.n)) if ids_gen[i] != ref_tokens[i]]
            print("%s: generated ids (diagnostic): %s" % (pid, " ".join(str(x) for x in ids_gen)))
            if diffs:
                print("%s: generated divergences at steps %s (all reported, not gated)" %
                      (pid, ",".join(str(i) for i in diffs)))
                for i in diffs[:8]:
                    print("  gen step %2d ref=%d engine=%d" %
                          (i, ref_tokens[i], ids_gen[i]))
            else:
                print("%s: generated ids exact %d/%d" % (pid, a.n, a.n))
            ok_all &= gate_ok
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    print("FULL PARITY: %s" % ("PASS" if ok_all else "FAIL"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
