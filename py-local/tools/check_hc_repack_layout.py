#!/usr/bin/env python3
"""Quick pre-flight inspector for HC Q8_0 -> Q4_K repack on a scratch .v3.hnl copy."""
import argparse, hashlib, struct, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hnl_copy", help="Scratch copy of .v3.hnl (never run on master)")
    ap.add_argument("--sample-bytes", type=int, default=1024 * 1024)
    args = ap.parse_args()

    h = hashlib.sha256()
    with open(args.hnl_copy, "rb") as f:
        magic = f.read(8)
        f.seek(0)
        total = 0
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)

    print(f"File: {args.hnl_copy}")
    print(f"Size: {total:,} bytes")
    print(f"Magic/header bytes: {magic!r}")
    print(f"SHA-256: {h.hexdigest()}")
    print("Note: Both qwen4hnl_hc_down_act.comp and qwen4hnl_hc_up_mix_m1.comp currently")
    print("      decode Q8_0 (uvec4 + fp16 scale) directly; do NOT overwrite HC bytes")
    print("      with Q4_K blocks until both shaders have a verified fmt==1 path.")

if __name__ == "__main__":
    main()
