#!/usr/bin/env python3
"""INK-030 pass-0 comparator: ours vs the INK-058 llama.cpp reference.

Stages are defined explicitly so both sides cannot drift:
  x_l1/x_l2      final X after output mix + output_norm, layers 0..0 / 0..1
  bank0          our rmsnorm(inpSA layer 0) vs rmsnorm(ref_layer_00)
                 (ref_layer_00 is the layer-0 input, i.e. inpSA)
  logits         our post-softcap logits inverted through cap=30 vs ref_logits_pre

Gate modes:
  --gate=q8      (default, architect-approved) top-1 exact, top-10 overlap 10/10
                 and max |delta logit| <= 1.0. The strict 2e-3 tensor / 0.5
                 logit limits are printed as diagnostics only.
  --gate=strict  legacy gate: every x/bank element within 2e-3 and every logit
                 within 0.5 (diagnostic now; kept for reference bisection).

Missing reference or missing dump prints REFERENCE PENDING and exits 2 (a
missing fixture is never a pass).

Exit codes: 0 = PASS, 1 = DIVERGE, 2 = reference/dump missing.
"""
import math
import os
import struct
import sys

CAP = 30.0
TOL_X_ABS = 2e-3
TOL_BANK_ABS = 2e-3
TOL_LOGIT_ABS = 0.5
Q8_LOGIT_ABS = 1.0
Q8_TOPK = 10
EPS = 1e-6


def load(path):
    with open(path, "rb") as f:
        b = f.read()
    return list(struct.unpack("<%df" % (len(b) // 4), b))


def cmp_tensor(label, a, b, tol):
    if len(a) != len(b):
        print("%s: FAIL length ours=%d ref=%d" % (label, len(a), len(b)))
        return False, float("inf"), 0
    mx = 0.0
    bad = 0
    first = -1
    for i, (x, y) in enumerate(zip(a, b)):
        d = abs(x - y)
        mx = max(mx, d)
        if not math.isfinite(x) or d > tol:
            bad += 1
            if first < 0:
                first = i
    extra = ""
    if first >= 0:
        extra = " first=%d ours=%.6g ref=%.6g" % (first, a[first], b[first])
    print("%s: n=%d max_abs=%.6g bad=%d tol=%.4g%s -> %s" %
          (label, len(a), mx, bad, tol, extra, "PASS" if not bad else "FAIL"))
    return bad == 0, mx, bad


def rms(x):
    ss = sum(v * v for v in x) / max(1, len(x))
    inv = 1.0 / math.sqrt(ss + EPS)
    return [v * inv for v in x]


def pre_softcap(y):
    z = max(-0.999999, min(0.999999, y / CAP))
    return CAP * 0.5 * math.log((1.0 + z) / (1.0 - z))


def topk(x, k):
    return sorted(range(len(x)), key=lambda i: (-x[i], i))[:k]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        return 2
    out, ref = args
    gate = "q8"
    for f in flags:
        if f in ("--strict", "--gate=strict"):
            gate = "strict"
        elif f in ("--q8", "--gate=q8"):
            gate = "q8"
    if gate not in ("q8", "strict"):
        print("unknown gate %r (use q8 or strict)" % gate)
        return 2

    required = ["ref_x_l1.f32", "ref_x_l2.f32", "ref_layer_00.f32", "ref_logits_pre.f32"]
    missing = [n for n in required if not os.path.exists(os.path.join(ref, n))]
    ours = ["ours_x_l1.f32", "ours_x_l2.f32", "ours_bank0.f32", "ours_logits.f32"]
    missing += ["ours/" + n for n in ours if not os.path.exists(os.path.join(out, n))]
    if missing:
        print("REFERENCE PENDING: missing %s" % ", ".join(missing))
        return 2

    strict_ok = True
    a1, r1 = load(os.path.join(out, "ours_x_l1.f32")), load(os.path.join(ref, "ref_x_l1.f32"))
    a2, r2 = load(os.path.join(out, "ours_x_l2.f32")), load(os.path.join(ref, "ref_x_l2.f32"))
    strict_ok &= cmp_tensor("x_l1", a1, r1, TOL_X_ABS)[0]
    strict_ok &= cmp_tensor("x_l2", a2, r2, TOL_X_ABS)[0]

    # Raw residual stream after N layers (before output mix/norm) vs ref_layer_0N
    # (reference "input to layer N": layer0 output == ref_layer_01).
    for n, refname in ((1, "ref_layer_01.f32"), (2, "ref_layer_02.f32")):
        op = os.path.join(out, "ours_raw_x%d.f32" % n)
        rp = os.path.join(ref, refname)
        if os.path.exists(op) and os.path.exists(rp):
            strict_ok &= cmp_tensor("raw_x%d vs %s" % (n, refname), load(op), load(rp),
                                    TOL_X_ABS)[0]
        else:
            print("SKIP raw_x%d (missing dump)" % n)

    bank = load(os.path.join(out, "ours_bank0.f32"))
    r0 = load(os.path.join(ref, "ref_layer_00.f32"))
    ok_bank, mx_bank, _ = cmp_tensor("bank0 vs rms(ref_layer_00)", bank, rms(r0), TOL_BANK_ABS)
    if not ok_bank:
        # diagnostic only: is it the extra norm or a different state?
        cmp_tensor("bank0 vs ref_layer_00(raw)", bank, r0, TOL_BANK_ABS)
    strict_ok &= ok_bank

    pre = [pre_softcap(v) for v in load(os.path.join(out, "ours_logits.f32"))]
    refp = load(os.path.join(ref, "ref_logits_pre.f32"))
    ok_l, mx_l, _ = cmp_tensor("logits_pre", pre, refp, TOL_LOGIT_ABS)
    top1_ok = top10_ok = False
    max_delta = float("inf")
    if len(pre) == len(refp):
        max_delta = max(abs(x - y) for x, y in zip(pre, refp))
        top_a = max(range(len(pre)), key=lambda i: pre[i])
        top_r = max(range(len(refp)), key=lambda i: refp[i])
        top1_ok = top_a == top_r
        ka, kr = set(topk(pre, Q8_TOPK)), set(topk(refp, Q8_TOPK))
        overlap = len(ka & kr)
        top10_ok = overlap == Q8_TOPK
        print("logits_top1: ours=%d ref=%d -> %s" %
              (top_a, top_r, "PASS" if top1_ok else "FAIL"))
        print("logits_top10_overlap: %d/%d -> %s" %
              (overlap, Q8_TOPK, "PASS" if top10_ok else "FAIL"))
        print("logits_max_delta: %.6g (q8 limit %.4g) -> %s" %
              (max_delta, Q8_LOGIT_ABS, "PASS" if max_delta <= Q8_LOGIT_ABS else "FAIL"))
    strict_ok &= ok_l

    if gate == "strict":
        ok = strict_ok
        print("GATE: strict (2e-3 tensors, %.3g logits)" % TOL_LOGIT_ABS)
    else:
        # q8 gate: token agreement, not bit-level tensor parity. The strict
        # results above stay visible for bisection but do not fail the gate.
        ok = top1_ok and top10_ok and max_delta <= Q8_LOGIT_ABS and len(pre) == len(refp)
        print("GATE: q8 (top1 exact, top10 %d/%d, max|dlogit| <= %.3g); "
              "strict diagnostics %s" % (Q8_TOPK, Q8_TOPK, Q8_LOGIT_ABS,
                                         "clean" if strict_ok else "failing (expected)"))

    print("PASS0: %s" % ("PASS" if ok else "DIVERGE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
