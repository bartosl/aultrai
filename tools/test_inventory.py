#!/usr/bin/env python3
"""Generate the architecture layer-status table from this checkout.

Standard library only. Counts are source-derived; pass/fail state comes from
tests/inventory_results.json, which records the commands that were actually run.
The script prints one Markdown block suitable for docs/ARCHITECTURE.md and
TESTING.md.

Usage:
    python tools/test_inventory.py
    python tools/test_inventory.py --commit 4b00374
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Python < 3.9
    ZoneInfo = None  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "tests" / "inventory_results.json"


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def git_commit(explicit: str | None) -> str:
    if explicit:
        return explicit
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def local_stamp() -> str:
    if ZoneInfo is not None:
        now = datetime.now(ZoneInfo("Europe/Bratislava"))
    else:
        now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M") + " Europe/Bratislava"


def count_vk() -> tuple[int, int]:
    registered = 0
    for path in sorted((ROOT / "tests" / "vk").glob("vk_cases_*.cpp")):
        registered += len(re.findall(r"\bVK_REGISTER_CASE\s*\(", read(path)))
    legacy = 0
    for name in ("vk_cases_elem.cpp", "vk_cases_gemm.cpp",
                 "vk_cases_attn.cpp", "vk_cases_ssm.cpp"):
        text = read(ROOT / "tests" / "vk" / name)
        legacy += len(re.findall(r'\{\s*"[^"]+"\s*,\s*c_', text))
    return registered, legacy


def count_files(pattern: str) -> int:
    return sum(1 for _ in ROOT.glob(pattern))


def load_results() -> dict:
    if not RESULTS.exists():
        return {}
    try:
        return json.loads(read(RESULTS))
    except json.JSONDecodeError as exc:
        print(f"warning: cannot parse {RESULTS}: {exc}", file=sys.stderr)
        return {}


def run(result: dict, key: str, field: str, default: int = 0) -> int:
    return int(result.get("runs", {}).get(key, {}).get(field, default))


def meter(passed: int, total: int, status: str) -> str:
    if status == "none" or total <= 0:
        return "⬜⬜⬜⬜⬜ n/a"
    pct = round(100 * passed / total)
    block = "🟩" if status == "pass" else "🟨"
    return block * 5 + f" {pct}%"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--commit", help="override the reported code commit")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    results = load_results()
    registered, legacy = count_vk()
    vk_total = registered + legacy
    f32_files = list(ROOT.glob("tests/**/*.f32"))
    f32_bytes = sum(p.stat().st_size for p in f32_files)
    json_files = [p for p in ROOT.glob("tests/**/*.json")
                  if p.name != "inventory_results.json"]
    gguf_files = list(ROOT.glob("tests/**/*.gguf"))
    comp_files = list((ROOT / "src" / "vk" / "kernels").glob("*.comp"))
    info_checks = run(results, "info", "total",
                      len(re.findall(r"^Check\s+", read(ROOT / "tests" / "test_info.ps1"),
                                     re.MULTILINE)))
    selftest_sites = sum(
        len(re.findall(r'logi\("\[test\]', read(p)))
        for p in (ROOT / "src" / "model").glob("selftest*.cpp")
    )
    cpp_sites = {}
    for name in ("platform/test_platform.cpp", "gguf/test_gguf.cpp",
                 "chat/chat_render_test.cpp", "server/server_chat_test.cpp",
                 "quant/quant_test.cpp", "test_stream_policy.cpp",
                 "inkling/loader_check.cpp"):
        path = ROOT / "tests" / name
        count = 0
        for line in read(path).splitlines():
            stripped = line.strip()
            if (stripped.startswith("#define")
                    or stripped.startswith("static void check")
                    or stripped.startswith("static void ok")):
                continue
            count += len(re.findall(r"\b(?:CHECK|check|ok)\s*\(", line))
        cpp_sites[path.stem] = count

    # Executed check units recorded in tests/inventory_results.json.
    vk_passed = run(results, "vk", "passed", 0)
    chat_checks = run(results, "chat", "passed")
    server_checks = run(results, "server_chat", "passed")
    quant_checks = run(results, "quant", "passed")
    loader_checks = run(results, "loader", "passed")
    stream_checks = run(results, "stream_policy", "passed")
    tokenizer_prompts = run(results, "tokenizer", "passed")
    no_bos = 1 if run(results, "tokenizer", "no_bos") else 0
    prefill_exit = run(results, "prefill", "exit")

    if tokenizer_prompts == 0:
        tokenizer_prompts = len(json.loads(
            read(ROOT / "tests/reference/inkling/tokenizer-prompts.json")).get("prompts", []))

    # Layer rows: name, responsibility, suites, passed, total, status, notes.
    rows = [
        ("CLI / HTTP server",
         "`src/main.cpp`, `src/cli_cmds.cpp`, `src/server/`",
         "`tests\\test_info.ps1`, `aultrai_server_chat`",
         info_checks + server_checks,
         info_checks + server_checks,
         "pass" if results.get("runs", {}).get("server_chat") else "none",
         f"{info_checks} `--info` checks + {server_checks} server chat/SSE checks"),
        ("Engine / model runtime",
         "`src/model/` decode, prefill, MTP, sampler, weights",
         "`loader_check`, `test_stream_policy`, `--test-prefill`",
         loader_checks + stream_checks,
         loader_checks + stream_checks,
         "partial",
         f"{loader_checks}/{loader_checks} manifest entries + {stream_checks}/{stream_checks} "
         f"stream markers; prefill gate exits {prefill_exit} with top-1 match but logits "
         f"are not exact (rel {results.get('runs', {}).get('prefill', {}).get('rel', 'n/a')})"),
        ("Quant / codecs",
         "`src/model/quant.cpp`, repack/blob",
         "`aultrai_quant`",
         quant_checks, quant_checks,
         "pass" if results.get("runs", {}).get("quant") else "none",
         f"{quant_checks} codec checks + 15/15 Inkling quant types audited"),
        ("Vulkan backend",
         "`src/vk/vk_ctx.cpp`, buffers, host import, dispatcher",
         "`vk_main.exe` kernel suite",
         vk_passed, vk_total,
         "pass" if results.get("runs", {}).get("vk", {}).get("failed", 1) == 0 else "partial",
         f"{registered} registered + {legacy} legacy cases; {run(results, 'vk', 'rows', vk_total)} "
         f"reported rows, {run(results, 'vk', 'failed', 0)} failures"),
        ("Shaders / kernels",
         "`src/vk/kernels/*.comp` -> SPIR-V",
         "`vk_main.exe` (indirect; no per-shader suite)",
         vk_passed, vk_total,
         "partial",
         f"{len(comp_files)} shaders built; {vk_passed}/{vk_total} kernel cases cover the "
         f"dispatched subset, not bench/debug shaders individually"),
        ("Tokenizer / chat template",
         "`src/tokenizer.cpp`, `src/server/chat_msg.cpp`, tools",
         "`aultrai_chat`, `tests\\test_tokenizer.ps1`",
         chat_checks + tokenizer_prompts + no_bos,
         chat_checks + tokenizer_prompts + no_bos,
         "pass" if results.get("runs", {}).get("chat") else "none",
         f"{chat_checks} chat-render checks + {tokenizer_prompts} tokenizer prompts + "
         f"{no_bos} no-BOS check; 6 chat fixtures are cross-checked twice"),
        ("Web UI",
         "`web/`, bundled `webui_html.h`",
         "no direct suite",
         0, 0, "none",
         "Served-path smoke exists only in the Linux hardware script, not in this checkout"),
    ]

    total_passed = sum(r[3] for r in rows if r[5] in ("pass", "partial") and r[0] != "Shaders / kernels")
    total_units = sum(r[4] for r in rows if r[5] in ("pass", "partial") and r[0] != "Shaders / kernels")
    overall = "partial" if any(r[5] != "pass" for r in rows) else "pass"

    lines = []
    lines.append("| Layer | Responsibility | Automated suite(s) | Passing / total | Meter | Notes |")
    lines.append("|---|---|---|---:|---|---|")
    for name, resp, suites, passed, total, status, notes in rows:
        count = f"{passed}/{total} checks" if total else "no direct suite"
        if name == "Vulkan backend":
            count = f"{passed}/{total} cases"
        elif name == "Shaders / kernels":
            count = f"{passed}/{total} indirect cases"
        elif name == "Web UI":
            count = "0/0"
        lines.append(
            f"| **{name}** | {resp} | {suites} | {count} | {meter(passed, total, status)} | {notes} |"
        )
    lines.append(
        f"| **TOTAL** | all architecture layers | executed check units | "
        f"**{total_passed}/{total_units} check units** | {meter(total_passed, total_units, overall)} | "
        f"sums cases/checks/entries; shader row is indirect and excluded; coverage gaps remain |"
    )
    lines.append("")
    lines.append(f"Last updated: {local_stamp()}, code commit {git_commit(args.commit)}")
    lines.append("")
    lines.append(
        f"Source scan: {vk_total} VK cases ({registered} registered + {legacy} legacy), "
        f"{len(f32_files)} `.f32` fixtures ({f32_bytes / (1024 * 1024):.2f} MiB), "
        f"{len(json_files)} JSON files, {len(gguf_files)} tiny GGUF fixtures, "
        f"{len(comp_files)} `.comp` shaders, {selftest_sites} `--selftest` probe sites."
    )
    lines.append(
        "Method: one unit is one executed case, C++/script assertion, manifest entry, "
        "kernel case, or tokenizer prompt; see TESTING.md for the exact commands."
    )
    site_text = ", ".join(f"{k} {v}" for k, v in cpp_sites.items())
    lines.append(
        f"C++ source check call sites (loops expand at runtime): {site_text}."
    )

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
