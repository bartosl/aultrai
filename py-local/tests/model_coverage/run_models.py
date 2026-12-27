#!/usr/bin/env python3
"""Per-model smoke coverage runner for Aultrai.

Cases are separated by family, model and quantization:

    tests/model_coverage/cases/<family>/<model>/<quant>.json
    e.g. qwen2.5/qwen2.5-0.5b/q4_k_m.json, qwen2.5/qwen2.5-0.5b/iq4_xs.json
         qwen3/qwen3-4b/q4_k_m.json,        qwen3.5/qwen3.5-4b/q4_k_m.json

Every file is self-contained and independent: adding, changing or removing one
never touches another. Quantizations are tracked per model and family (Qwen2.5
cases never mix with Qwen3, etc.); the same GGUF may appear in multiple cases
(e.g. different args or verdicts). A missing model file reports SKIP.

Usage:
  python tests/model_coverage/run_models.py [--exe PATH] [--only id1,id2]
                                    [--family qwen2.5,qwen3] [--cases-dir DIR]
                                    [--json OUT] [--list] [--repeat N] [--perf]

  --only accepts full ids, family/model path prefixes or globs, e.g.
         --only qwen2.5  --only qwen2.5/qwen2.5-0.5b  --only qwen2.5-0.5b-q8_0

Case fields:
  id              unique case id (default: relative path without .json)
  family          model/architecture family ("qwen2.5", "qwen3", ...)
  model_name      model label ("Qwen2.5-0.5B-Instruct")
  arch            engine GGUF architecture ("qwen2", "qwen3", ...)
  quant           quantization label ("Q8_0", "Q4_K_M", ...)
  verdict         "pass" | "known_issue" | "refusal"
  model           GGUF path (relative to repo root, or absolute)
  optional        true -> missing file is SKIP (default true for placeholders)
  model_args      extra args passed to every aultrai invocation (e.g. --ple)
  ctx             context size (default 2048)
  checks          {info:{arch}, chat, prefill:{prompt,ok,mismatch},
                   gen_raw:{prompt,n,contains,args}, gen_chat:{...}}
  expect_error    substring expected for verdict "refusal"
  issue           short note for known_issue cases

Exit code: 0 if no "pass" case failed and no required model is missing.
"""

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ANSI = re.compile(r"\x1b\[[0-9;]*m")
RE_READY = re.compile(r"\[model\] ready in ([0-9.]+) ms \(gpu mem (\d+) MB\)")
RE_GEN = re.compile(
    r"prompt=(\d+) gen=(\d+) \| prefill ([0-9.]+) ms \(([0-9.]+) tok/s\) "
    r"\| decode ([0-9.]+) ms \(([0-9.]+) t/s, ([0-9.]+) ms/tok\) "
    r"\| gpu ([0-9.]+) ms cpu ([0-9.]+) ms"
)
RE_PREFILL = re.compile(
    r"prefill ([0-9.]+) ms / ([0-9.]+) t/s vs token-by-token ([0-9.]+) ms / ([0-9.]+) t/s"
)


def strip_ansi(s):
    return ANSI.sub("", s or "")


def run(cmd, timeout):
    t0 = time.time()
    try:
        p = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return p.returncode, strip_ansi(p.stdout), time.time() - t0
    except subprocess.TimeoutExpired as e:
        out = e.stdout or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        return 124, strip_ansi(out) + "\n[runner] TIMEOUT", time.time() - t0
    except OSError as e:
        return 127, "[runner] cannot start: %s" % e, time.time() - t0


def gen_text(out):
    """Generated text from a merged stdout/stderr stream.

    The engine flushes the first token on stdout right before writing the
    `[ttft ...]` line on stderr; later tokens stay buffered on stdout until
    exit, so in a pipe they appear after the final `---`/metric block. Collect
    both pieces without picking up log lines.
    """
    lines = out.splitlines()
    head = []
    for i, line in enumerate(lines):
        if line.strip().startswith("[ttft "):
            j = i - 1
            while j >= 0:
                s = lines[j].strip()
                if not s or s.startswith("["):
                    break
                head.insert(0, lines[j])
                j -= 1
            break
    sep = None
    for i, line in enumerate(lines):
        if line.strip() == "---":
            sep = i
    tail = []
    if sep is not None:
        for line in lines[sep + 1 :]:
            s = line.strip()
            if s.startswith("[") or s.startswith("prompt="):
                continue
            tail.append(line)
    return ("".join(head) + "\n".join(tail)).strip()


def parse_arch(out):
    m = re.search(r"(?m)^arch\s*:\s*(\S+)", out)
    return m.group(1) if m else ""


def parse_metrics(out):
    """Extract load and throughput numbers from one engine invocation."""
    m = {}
    r = RE_READY.search(out)
    if r:
        m["load_ms"] = float(r.group(1))
        m["gpu_mem_mb"] = int(r.group(2))
    g = RE_GEN.search(out)
    if g:
        m["prompt_tokens"] = int(g.group(1))
        m["gen_tokens"] = int(g.group(2))
        m["prefill_ms"] = float(g.group(3))
        m["prefill_tps"] = float(g.group(4))
        m["decode_ms"] = float(g.group(5))
        m["decode_tps"] = float(g.group(6))
        m["decode_ms_per_tok"] = float(g.group(7))
        m["gpu_ms"] = float(g.group(8))
        m["cpu_ms"] = float(g.group(9))
    p = RE_PREFILL.search(out)
    if p:
        m["parity_prefill_ms"] = float(p.group(1))
        m["parity_prefill_tps"] = float(p.group(2))
        m["parity_decode_ms"] = float(p.group(3))
        m["parity_decode_tps"] = float(p.group(4))
    return m


def median(values):
    s = sorted(values)
    if not s:
        return None
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def check_model(case, exe, timeout, default_ctx, repeat=1):
    cid = case.get("id", "?")
    model = case.get("model", "")
    model_abs = model if os.path.isabs(model) else os.path.join(ROOT, model)
    res = {
        "id": cid,
        "family": case.get("family", cid.split("/")[0] if "/" in cid else ""),
        "model_name": case.get("model_name", ""),
        "arch": case.get("arch", ""),
        "quant": case.get("quant", ""),
        "verdict": case.get("verdict", "pass"),
        "model": model,
        "status": "",
        "steps": [],
        "seconds": 0.0,
        "perf": {},
    }
    t_start = time.time()
    if not os.path.isfile(model_abs):
        res["status"] = "SKIP" if case.get("optional", True) else "FAIL"
        res["detail"] = "model file not found"
        return res

    model_args = case.get("model_args", [])
    ctx = str(case.get("ctx", default_ctx))
    base = [exe, "--model", model_abs] + list(model_args)

    def record(name, ok, detail="", metrics=None):
        step = {"name": name, "ok": ok, "detail": detail[:400]}
        if metrics:
            step["metrics"] = metrics
        res["steps"].append(step)

    # ---- refusal cases: expected to be rejected cleanly at load -----------
    if res["verdict"] == "refusal":
        want = case.get("expect_error", "")
        rc, out, _ = run(base + ["--info"], timeout)
        arch = parse_arch(out)
        info_ok = rc == 0 and "[not supported by the engine]" in out
        if case.get("checks", {}).get("info", {}).get("arch"):
            info_ok = info_ok and arch == case["checks"]["info"]["arch"]
        record("info", info_ok, "arch=%s rc=%d" % (arch, rc))
        rc, out, _ = run(base + ["--ctx", ctx, "--test-prefill", "The capital of France is"], timeout)
        refused = rc != 0 and (want in out if want else True)
        record("refusal", refused, "rc=%d" % rc)
        ok = info_ok and refused
        res["status"] = "PASS" if ok else "FAIL"
        res["seconds"] = round(time.time() - t_start, 1)
        return res

    checks = case.get("checks", {})
    all_ok = True

    # 1. info ---------------------------------------------------------------
    rc, out, _ = run(base + ["--info"], timeout)
    arch = parse_arch(out)
    want_arch = checks.get("info", {}).get("arch")
    ok = rc == 0 and (not want_arch or arch == want_arch)
    record("info", ok, "arch=%s rc=%d" % (arch, rc))
    all_ok &= ok

    # 2. chat template (tokenizer only) -------------------------------------
    if checks.get("chat", True):
        rc, out, _ = run(base + ["--chat", "Hello"], timeout)
        ok = rc == 0 and len(out.strip()) > 0
        record("chat", ok, "rc=%d" % rc)
        all_ok &= ok

    # 3. prefill parity ------------------------------------------------------
    pf = checks.get("prefill")
    if pf:
        prompt = pf.get("prompt", "The capital of France is")
        rc, out, _ = run(base + ["--ctx", ctx, "--test-prefill", prompt], timeout)
        n_ok = len(re.findall(r"\bOK\b", out))
        n_bad = len(re.findall(r"\bMISMATCH\b", out))
        want_ok = pf.get("ok", 2)
        want_bad = pf.get("mismatch", 0)
        ok = rc == 0 and n_ok >= want_ok and n_bad == want_bad
        metrics = parse_metrics(out)
        record("prefill", ok, "rc=%d OK=%d MISMATCH=%d (want %d/%d)" % (rc, n_ok, n_bad, want_ok, want_bad), metrics)
        if metrics:
            res["perf"].update({k: v for k, v in metrics.items() if k in ("load_ms", "gpu_mem_mb")})
            if "parity_prefill_tps" in metrics:
                res["perf"]["prefill_tps"] = metrics["parity_prefill_tps"]
        all_ok &= ok

    # 4. raw generation ------------------------------------------------------
    gr = checks.get("gen_raw")
    if gr:
        n = str(gr.get("n", 24))
        cmd = base + ["--ctx", ctx] + list(gr.get("args", [])) + [
            "--gen-raw", gr.get("prompt", "The capital of France is"),
            "-n", n, "--temp", "0", "--top-k", "1",
        ]
        rc, out, _ = run(cmd, timeout)
        text = gen_text(out)
        ok = rc == 0
        detail = "rc=%d text=%r" % (rc, text[:120])
        if gr.get("contains"):
            ok = ok and gr["contains"].lower() in text.lower()
        if gr.get("regex"):
            ok = ok and re.search(gr["regex"], text) is not None
        metrics = parse_metrics(out)
        # Optional repeated timing runs for performance comparisons. Only the
        # first run decides correctness; the rest only add throughput samples.
        decode_samples = []
        prefill_samples = []
        if metrics.get("decode_tps") is not None:
            decode_samples.append(metrics["decode_tps"])
        if metrics.get("prefill_tps") is not None:
            prefill_samples.append(metrics["prefill_tps"])
        for _ in range(max(0, repeat - 1)):
            if not ok:
                break
            rc2, out2, _ = run(cmd, timeout)
            m2 = parse_metrics(out2)
            if rc2 == 0 and m2.get("decode_tps") is not None:
                decode_samples.append(m2["decode_tps"])
            if rc2 == 0 and m2.get("prefill_tps") is not None:
                prefill_samples.append(m2["prefill_tps"])
        if metrics:
            res["perf"].update({k: v for k, v in metrics.items() if k in (
                "load_ms", "gpu_mem_mb", "prefill_ms", "prefill_tps", "ttft_ms",
                "gen_tokens", "decode_ms", "decode_tps", "decode_ms_per_tok",
                "gpu_ms", "cpu_ms")})
            if len(decode_samples) > 1:
                res["perf"]["decode_tps_samples"] = decode_samples
                res["perf"]["decode_tps_median"] = median(decode_samples)
                res["perf"]["decode_tps_min"] = min(decode_samples)
                res["perf"]["decode_tps_max"] = max(decode_samples)
            if len(prefill_samples) > 1:
                res["perf"]["prefill_tps_samples"] = prefill_samples
                res["perf"]["prefill_tps_median"] = median(prefill_samples)
        record("gen_raw", ok, detail, metrics)
        all_ok &= ok

    # 5. chat generation -----------------------------------------------------
    gc = checks.get("gen_chat")
    if gc:
        n = str(gc.get("n", 16))
        cmd = base + ["--ctx", ctx] + list(gc.get("args", [])) + [
            "--gen", gc.get("prompt", "Reply with one word: hello"),
            "-n", n, "--temp", "0", "--top-k", "1",
        ]
        rc, out, _ = run(cmd, timeout)
        text = gen_text(out)
        ok = rc == 0
        detail = "rc=%d text=%r" % (rc, text[:120])
        if gc.get("contains"):
            ok = ok and gc["contains"].lower() in text.lower()
        if gc.get("regex"):
            ok = ok and re.search(gc["regex"], text) is not None
        record("gen_chat", ok, detail, parse_metrics(out))
        all_ok &= ok

    verdict = res["verdict"]
    if verdict == "known_issue":
        res["status"] = "XPASS" if all_ok else "XFAIL"
        res["detail"] = case.get("issue", "")
    else:
        res["status"] = "PASS" if all_ok else "FAIL"
    res["seconds"] = round(time.time() - t_start, 1)
    return res


def main():
    # Model output can contain arbitrary UTF-8; do not crash on cp1252 consoles.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description="Run per-model smoke cases")
    ap.add_argument("--exe", default=os.path.join(ROOT, "aultrai.exe"))
    ap.add_argument("--cases-dir", default=os.path.join(ROOT, "tests", "model_coverage", "cases"))
    ap.add_argument("--only", default="",
                    help="comma-separated ids / family/model prefixes / globs")
    ap.add_argument("--family", default="",
                    help="comma-separated family names (e.g. qwen2.5,qwen3.5)")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--json", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--repeat", type=int, default=1,
                    help="repeat gen_raw N times for perf samples (median in --perf)")
    ap.add_argument("--perf", action="store_true",
                    help="print a per-model load/throughput table")
    args = ap.parse_args()

    only = {s.strip() for s in args.only.split(",") if s.strip()}
    families = {s.strip() for s in args.family.split(",") if s.strip()}

    def matches_id(cid, term):
        if cid == term or fnmatch.fnmatch(cid, term):
            return True
        parts = cid.split("/")
        if term in parts:
            return True
        if cid.startswith(term.rstrip("/") + "/"):
            return True
        # "qwen2.5-0.5b-q8_0" / "qwen2.5-qwen2.5-0.5b-q8_0" style shorthands
        return term == "-".join(parts) or term == "-".join(parts[1:])

    entries = []
    for dirpath, _dirnames, filenames in os.walk(args.cases_dir):
        for fn in sorted(filenames):
            if not fn.endswith(".json"):
                continue
            path = os.path.join(dirpath, fn)
            rel = os.path.relpath(path, args.cases_dir).replace("\\", "/")[:-5]
            with open(path, encoding="utf-8") as fh:
                case = json.load(fh)
            case.setdefault("id", rel)
            cid = case["id"]
            fam = case.get("family", cid.split("/")[0] if "/" in cid else "")
            if families and fam not in families and cid.split("/")[0] not in families:
                continue
            if only and not any(matches_id(cid, t) for t in only):
                continue
            entries.append((cid, rel, path, case))
    entries.sort(key=lambda e: e[0])

    if args.list:
        for cid, _rel, _path, c in entries:
            print("%-42s %-12s %-10s %-12s %s" % (
                cid, c.get("family", ""), c.get("quant", ""),
                c.get("verdict", "pass"), c.get("model", "")))
        return 0

    results = []
    counts = {}
    fam_counts = {}
    for cid, _rel, _path, case in entries:
        r = check_model(case, args.exe, args.timeout, args.ctx, args.repeat)
        results.append(r)
        counts[r["status"]] = counts.get(r["status"], 0) + 1
        fc = fam_counts.setdefault(r["family"] or "?", {})
        fc[r["status"]] = fc.get(r["status"], 0) + 1
        steps = " ".join("%s:%s" % (s["name"], "ok" if s["ok"] else "FAIL") for s in r["steps"])
        print("[%-5s] %-42s %-10s %5.1fs %s" % (r["status"], r["id"], r["quant"], r["seconds"], steps))
        if r["status"] in ("FAIL", "XPASS") or (r["status"] == "XFAIL" and not args.only and not families):
            for s in r["steps"]:
                if not s["ok"]:
                    print("         %s: %s" % (s["name"], s["detail"]))
        if r["status"] == "SKIP":
            print("         %s" % r.get("detail", ""))
    print("\nSummary: " + ", ".join("%s=%d" % kv for kv in sorted(counts.items())))
    if fam_counts:
        print("By family:")
        for fam in sorted(fam_counts):
            parts = ", ".join("%s=%d" % kv for kv in sorted(fam_counts[fam].items()))
            print("  %-14s %s" % (fam, parts))

    if args.perf or args.repeat > 1:
        print("\nPer-model performance (from the same run):")
        print("%-42s %-8s %8s %8s %9s %11s %11s %11s" % (
            "id", "status", "load_ms", "gpu_mb", "prefill", "decode", "dec_med", "dec_min"))
        def fmt(v, spec="%8.1f"):
            return (spec % v) if isinstance(v, (int, float)) else "-"
        for r in results:
            if r["status"] == "SKIP":
                continue
            p = r.get("perf", {})
            print("%-42s %-8s %8s %8s %9s %11s %11s %11s" % (
                r["id"], r["status"],
                fmt(p.get("load_ms")),
                str(p.get("gpu_mem_mb", "-")),
                fmt(p.get("prefill_tps")),
                fmt(p.get("decode_tps")),
                fmt(p.get("decode_tps_median")),
                fmt(p.get("decode_tps_min")),
            ))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)

    failed = counts.get("FAIL", 0) > 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
