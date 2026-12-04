#!/usr/bin/env python3
"""INK-059 aliasing test for the layer-0 substage snapshots.

Every stage is a true copy; only the graph-construction pairs in
`layer0_aliases.json` may be byte-identical. Any other identical pair means the
capture is still aliased (buffer reuse / shared tensor) and must fail.

Usage:
    python test_layer0_aliases.py <pass0/P1/layer0> [layer0_aliases.json]

Exit: 0 PASS, 1 aliasing failure, 2 bad path.
"""
import hashlib
import json
import os
import sys


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_stages(layer0):
    names = []
    index = os.path.join(layer0, "index.txt")
    if os.path.exists(index):
        with open(index, "r", encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if p:
                    names.append(p[0])
        return names
    return sorted(n[:-4] for n in os.listdir(layer0) if n.endswith(".f32"))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    layer0 = sys.argv[1]
    if not os.path.isdir(layer0):
        print("SKIP: not a directory: %s" % layer0)
        return 2
    aliases_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(layer0))),
        "layer0_aliases.json")
    if not os.path.exists(aliases_path):
        # also accept the file two levels up (P1/layer0 -> pass0)
        aliases_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(layer0))),
                                    "layer0_aliases.json")
    if not os.path.exists(aliases_path):
        print("FAIL: aliases file not found (pass it explicitly)")
        return 1
    with open(aliases_path, "r", encoding="utf-8") as f:
        aliases = json.load(f)

    expected = [tuple(sorted(g)) for g in aliases.get("expected_equal", [])]
    names = read_stages(layer0)
    by_hash = {}
    for n in names:
        p = os.path.join(layer0, n + ".f32")
        if not os.path.exists(p):
            print("FAIL: missing stage file %s" % p)
            return 1
        by_hash.setdefault(sha(p), []).append(n)

    ok = True
    for h, group in by_hash.items():
        if len(group) < 2:
            continue
        g = tuple(sorted(group))
        if g not in expected:
            print("FAIL: identical stages not declared expected-equal: %s" % (", ".join(g)))
            ok = False

    for g in expected:
        missing = [n for n in g if n not in names]
        if missing:
            print("FAIL: expected-equal group missing stages: %s" % ", ".join(missing))
            ok = False
            continue
        hashes = {sha(os.path.join(layer0, n + ".f32")) for n in g}
        if len(hashes) != 1:
            print("FAIL: expected-equal group differs: %s" % ", ".join(g))
            ok = False

    # the concrete post-FFN check that caught the original bug
    l_out = os.path.join(layer0, "l_out-0.f32")
    aout = os.path.join(layer0, "attn_out-0.f32")
    if os.path.exists(l_out) and os.path.exists(aout) and sha(l_out) == sha(aout):
        print("FAIL: l_out-0 == attn_out-0 (layer output is still pre-FFN)")
        ok = False

    print("LAYER0 ALIASING: %s (%d stages, %d expected-equal groups)" %
          ("PASS" if ok else "FAIL", len(names), len(expected)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
