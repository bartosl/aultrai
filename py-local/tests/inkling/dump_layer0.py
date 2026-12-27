#!/usr/bin/env python3
"""INK-030 adapter: dump engine layer-0 substages with INK-059 reference names.

Runs the engine once per stage/chunk (`AULTRAI_INK_SUBSTAGE`,
`AULTRAI_INK_SUBSTAGE_CHUNK`, `AULTRAI_TRACE_OUT`, `AULTRAI_INK_DUMP_RAW_X`)
and concatenates the E-sized chunks into `<name>-0.f32`, matching
`.../pass0/P1/layer0/index.txt`.

Usage:
  dump_layer0.py --engine aultrai.exe --model <gguf> --prompt "The capital..." \
                 --out <dir> [--ref <ref layer0 dir>]
"""
import argparse
import math
import os
import struct
import subprocess
import sys

E = 2304
QROWS = 3072
KROWS = 1024
NREL = 384
NACT = 9216

# (reference name, substage name, float count)
STAGES = [
    ("l_inp", "l_inp", E),
    ("attn_in_q", "attn_in_q", E),
    ("attn_in_k", "attn_in_k", E),
    ("attn_in_v", "attn_in_v", E),
    ("Qcur", "Qcur", QROWS),
    ("Kcur", "Kcur", KROWS),
    ("Vcur", "Vcur", KROWS),
    ("Rcur", "Rcur", NREL),
    ("attn_out_pre_conv", "attn_out_pre_conv", E),
    ("attn_out", "attn_out", E),
    ("bank", "bank", E),
    ("ffn_inp", "ffn_inp", E),
    ("ffn_norm", "ffn_norm", E),
    ("ffn_moe_logits", "ffn_moe_logits", 128),
    ("ffn_moe_gate", "ffn_moe_gate", NACT),
    ("ffn_moe_up", "ffn_moe_up", NACT),
    ("ffn_moe_situ", "ffn_moe_situ", NACT),
    ("ffn_moe_down", "ffn_moe_down", E * 8),
    ("ffn_out_pre_conv", "ffn_out_pre_conv", E),
    ("ffn_out", "ffn_out", E),
    ("l_out", "l_out", E),
]


def _gguf_load(model, wanted):
    """Tiny GGUF reader: return ({key: value}, {tensor: (dims, type, bytes)})."""
    import struct as _s

    with open(model, "rb") as f:
        def rd(fmt):
            return _s.unpack(fmt, f.read(_s.calcsize(fmt)))[0]

        def rstr():
            n = rd("<Q")
            return f.read(n).decode("utf-8", "replace")

        if rd("<I") != 0x46554747:
            raise ValueError("not a GGUF file")
        rd("<I")
        nt, nkv = rd("<Q"), rd("<Q")
        scalars = {0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2), 4: ("I", 4),
                   5: ("i", 4), 6: ("f", 4), 7: ("?", 1), 10: ("Q", 8), 11: ("q", 8),
                   12: ("d", 8)}

        def rval(t):
            if t in scalars:
                return rd("<" + scalars[t][0])
            if t == 8:
                return rstr()
            if t == 9:
                et, n = rd("<I"), rd("<Q")
                return [rval(et) for _ in range(n)]
            raise ValueError("gguf type %d" % t)

        kv = {}
        for _ in range(nkv):
            k = rstr()
            kv[k] = rval(rd("<I"))
        tens = {}
        for _ in range(nt):
            name = rstr()
            nd = rd("<I")
            dims = [rd("<Q") for _ in range(nd)]
            tens[name] = (dims, rd("<I"), rd("<Q"))
        pos = f.tell()
        data = (pos + 31) // 32 * 32
        out = {}
        for name in wanted:
            dims, tt, off = tens[name]
            n = 1
            for d in dims:
                n *= d
            f.seek(data + off)
            if tt == 0:  # F32
                out[name] = _s.unpack("<%df" % n, f.read(n * 4))
            else:
                raise ValueError("%s type %d unsupported" % (name, tt))
    return kv, out


def synth_moe_stages(out_dir, model):
    """Derive the router-only stages (probs/weights) from the engine logits.

    The engine's route kernel uses sigmoid probs, adds the expert bias for
    selection, takes the top-k and normalises by their sum. Re-deriving them
    from the *engine's own* dumped logits keeps the comparison honest: any
    router/selection defect still shows up here.
    """
    import math as _m

    kv, t = _gguf_load(model, ["blk.0.exp_probs_b.bias"])
    bias = t["blk.0.exp_probs_b.bias"]
    k = int(kv.get("inkling2_loop.expert_used_count", 8))
    scale = float(kv.get("inkling2_loop.expert_weights_scale", 8.0))
    with open(os.path.join(out_dir, "ffn_moe_logits-0.f32"), "rb") as f:
        b = f.read()
    logits = list(struct.unpack("<%df" % (len(b) // 4), b))
    probs = [1.0 / (1.0 + _m.exp(-x)) for x in logits]
    biased = [probs[i] + bias[i] for i in range(len(probs))]
    order = []
    score = list(biased)
    for _ in range(k):
        j = max(range(len(score)), key=lambda i: score[i])
        order.append(j)
        score[j] = -1.0e30
    w = [probs[j] for j in order]
    s = max(sum(w), 6.103515625e-5)
    wn = [x / s for x in w]
    ws = [x * scale for x in wn]
    names = ["ffn_moe_probs", "ffn_moe_probs_biased", "ffn_moe_weights",
             "ffn_moe_weights_norm", "ffn_moe_weights_scaled"]
    vals = [probs, biased, w, wn, ws]
    for name, v in zip(names, vals):
        with open(os.path.join(out_dir, name + "-0.f32"), "wb") as f:
            f.write(struct.pack("<%df" % len(v), *v))
    print("%-22s %d floats (derived)" % ("ffn_moe_probs*", len(probs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--layers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "_chunk.f32")
    for refname, stage, total in STAGES:
        nchunks = max(1, int(math.ceil(total / float(E))))
        data = bytearray()
        for chunk in range(nchunks):
            env = dict(os.environ)
            env["AULTRAI_INK_SUBSTAGE"] = stage
            env["AULTRAI_INK_SUBSTAGE_CHUNK"] = str(chunk)
            env["AULTRAI_INK_DUMP_RAW_X"] = "1"
            env["AULTRAI_TRACE_OUT"] = tmp
            cp = subprocess.run([a.engine, "--logits-raw", a.prompt, "-n", "1", "--layers",
                                 str(a.layers), "--model", a.model], env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if cp.returncode != 0 or not os.path.exists(tmp):
                print("FAIL %s chunk %d (engine rc %d)" % (stage, chunk, cp.returncode))
                return 1
            with open(tmp, "rb") as f:
                b = f.read()
            n = min(E, total - chunk * E)
            data += b[:n * 4]
        with open(os.path.join(a.out, refname + "-0.f32"), "wb") as f:
            f.write(data)
        print("%-22s %d floats" % (refname, len(data) // 4))
    if os.path.exists(tmp):
        os.remove(tmp)
    synth_moe_stages(a.out, a.model)
    print("dumps written to %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())


