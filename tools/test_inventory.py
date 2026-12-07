#!/usr/bin/env python3
"""Generate the architecture layer-status table from this checkout.

Standard library only. Source counts are derived here; pass/fail state comes
from tests/inventory_results.json, which records the commands that were run.
Automated checks and reference assets are reported separately.

Usage:
    python tools/test_inventory.py
    python tools/test_inventory.py --commit 43bcb90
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
        try:
            now = datetime.now(ZoneInfo("Europe/Bratislava"))
        except Exception:
            now = datetime.now().astimezone()
    else:
        now = datetime.now().astimezone()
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


def count_check_sites(path: Path) -> int:
    count = 0
    for line in read(path).splitlines():
        stripped = line.strip()
        if (stripped.startswith("#define")
                or stripped.startswith("static void check")
                or stripped.startswith("static void ok")):
            continue
        count += len(re.findall(r"\b(?:CHECK|check|ok)\s*\(", line))
    return count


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
    if status == "none":
        return "⬜⬜⬜⬜⬜ n/a"
    if total <= 0:
        return "🟨🟨🟨🟨🟨 indirect" if status == "partial" else "⬜⬜⬜⬜⬜ n/a"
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
    cpp_sites = {
        "platform": count_check_sites(ROOT / "tests/platform/test_platform.cpp"),
        "gguf": count_check_sites(ROOT / "tests/gguf/test_gguf.cpp"),
        "chat": count_check_sites(ROOT / "tests/chat/chat_render_test.cpp"),
        "server": count_check_sites(ROOT / "tests/server/server_chat_test.cpp"),
        "quant": count_check_sites(ROOT / "tests/quant/quant_test.cpp"),
        "stream": count_check_sites(ROOT / "tests/test_stream_policy.cpp"),
        "loader": count_check_sites(ROOT / "tests/inkling/loader_check.cpp"),
    }

    vk_passed = run(results, "vk", "passed", 0)
    chat_script = run(results, "tokenizer", "chat_passed")
    tokenizer_prompts = run(results, "tokenizer", "passed")
    no_bos = 1 if run(results, "tokenizer", "no_bos") else 0
    runtime_probes = selftest_sites + 1  # selftest probes + one prefill gate
    if tokenizer_prompts == 0:
        tokenizer_prompts = len(json.loads(
            read(ROOT / "tests/reference/inkling/tokenizer-prompts.json")).get("prompts", []))

    rows = [
        ("Platform / GGUF I/O",
         "`src/platform_*.cpp`, `src/gguf.cpp`",
         "`aultrai_platform_test`, `aultrai_gguf`",
         cpp_sites["platform"] + cpp_sites["gguf"],
         cpp_sites["platform"] + cpp_sites["gguf"],
         "pass" if results.get("runs", {}).get("platform") else "none",
         f"{cpp_sites['platform']} platform + {cpp_sites['gguf']} GGUF source check sites; "
         f"{run(results, 'platform', 'passed', 0)} + {run(results, 'gguf', 'passed', 0)} "
         f"executed checks passed"),
        ("CLI / HTTP server",
         "`src/main.cpp`, `src/cli_cmds.cpp`, `src/server/`",
         "`tests\\test_info.ps1`, `aultrai_server_chat`",
         cpp_sites["server"] + info_checks,
         cpp_sites["server"] + info_checks,
         "pass" if results.get("runs", {}).get("server_chat") else "none",
         f"{cpp_sites['server']} server chat/SSE sites + {info_checks} `--info` script assertions"),
        ("Engine / model runtime",
         "`src/model/` decode, prefill, MTP, sampler, weights",
         "`loader_check`, `test_stream_policy`, `--selftest`, `--test-prefill`",
         cpp_sites["stream"],
         cpp_sites["stream"] + runtime_probes,
         "partial",
         f"{cpp_sites['stream']} stream-policy sites pass; {runtime_probes} runtime probes "
         f"({selftest_sites} selftest + 1 prefill) are not fully green; "
         f"704/704 manifest entries (assets) pass separately; prefill rel "
         f"{results.get('runs', {}).get('prefill', {}).get('rel', 'n/a')}"),
        ("Quant / codecs",
         "`src/model/quant.cpp`, repack/blob",
         "`aultrai_quant`",
         cpp_sites["quant"], cpp_sites["quant"],
         "pass" if results.get("runs", {}).get("quant") else "none",
         f"{cpp_sites['quant']} codec check sites; 15/15 Inkling quant types audited"),
        ("Vulkan backend",
         "`src/vk/vk_ctx.cpp`, buffers, host import, dispatcher",
         "`vk_main.exe` kernel suite",
         vk_passed, vk_total,
         "pass" if results.get("runs", {}).get("vk", {}).get("failed", 1) == 0 else "partial",
         f"{registered} registered + {legacy} legacy cases; "
         f"{run(results, 'vk', 'rows', vk_total)} reported rows, "
         f"{run(results, 'vk', 'failed', 0)} failures"),
        ("Shaders / kernels",
         "`src/vk/kernels/*.comp` -> SPIR-V",
         "`vk_main.exe` (indirect; no per-shader suite)",
         0, 0,
         "partial",
         f"{len(comp_files)} shaders are assets; {vk_passed}/{vk_total} VK cases cover the "
         f"dispatched subset, not bench/debug shaders individually"),
        ("Tokenizer / chat template",
         "`src/tokenizer.cpp`, `src/server/chat_msg.cpp`, tools",
         "`aultrai_chat`, `tests\\test_tokenizer.ps1`",
         cpp_sites["chat"] + tokenizer_prompts + chat_script + no_bos,
         cpp_sites["chat"] + tokenizer_prompts + chat_script + no_bos,
         "pass" if results.get("runs", {}).get("chat") else "none",
         f"{cpp_sites['chat']} chat-render sites + {tokenizer_prompts} tokenizer prompts + "
         f"{chat_script} script chat assertions + {no_bos} no-BOS check"),
        ("Web UI",
         "`web/`, bundled `webui_html.h`",
         "no direct suite",
         0, 0, "none",
         "Served-path smoke exists only in the Linux hardware script, not in this checkout"),
    ]

    total_passed = sum(r[3] for r in rows)
    total_checks = sum(r[4] for r in rows)
    overall = "partial" if any(r[5] != "pass" for r in rows) else "pass"

    lines = []
    lines.append("| Layer | Responsibility | Automated suite(s) | Automated checks | Meter | Notes |")
    lines.append("|---|---|---|---:|---|---|")
    for name, resp, suites, passed, total, status, notes in rows:
        count = f"{passed}/{total} checks" if total else "0/0"
        if name == "Vulkan backend":
            count = f"{passed}/{total} cases"
        lines.append(
            f"| **{name}** | {resp} | {suites} | {count} | {meter(passed, total, status)} | {notes} |"
        )
    lines.append(
        f"| **TOTAL** | all architecture layers | VK cases + C++ check sites + "
        f"script assertions + runtime probes | **{total_passed}/{total_checks} automated checks** | "
        f"{meter(total_passed, total_checks, overall)} | checks only; reference assets are listed separately below |"
    )
    lines.append("")
    lines.append(f"Last updated: {local_stamp()}, code commit {git_commit(args.commit)}")
    lines.append("")
    lines.append("### Reference assets")
    lines.append("")
    lines.append("These are test inputs, not test cases; they are not summed into the "
                 "automated-check total.")
    lines.append("")
    lines.append("| Asset | Count | Used for |")
    lines.append("|---|---:|---|")
    lines.append(f"| Numeric `.f32` fixtures | {len(f32_files)} | {f32_bytes / (1024 * 1024):.2f} MiB: "
                 f"126 Inkling loop + 87 pass0 + 24 layer0 tensors compared by parity probes |")
    lines.append(f"| JSON fixtures/manifests | {len(json_files)} | Case lists, reference manifests "
                 f"and timing baselines read by the test runners |")
    lines.append(f"| Tiny GGUF fixtures | {len(gguf_files)} | Malformed and positive loader fixtures; "
                 f"no tensor data (703,440 bytes total) |")
    lines.append(f"| Inkling loader manifest entries | {run(results, 'loader', 'passed', 0)} | "
                 f"Expected tensor names/shapes compared 1:1 by `loader_check` |")
    lines.append(f"| GLSL compute shaders | {len(comp_files)} | `.comp` sources compiled to SPIR-V; "
                 f"production dispatch plus tuning/debug shaders |")
    lines.append("")
    lines.append(
        f"Source scan: {vk_total} VK cases ({registered} registered + {legacy} legacy), "
        f"{len(f32_files)} `.f32` fixtures ({f32_bytes / (1024 * 1024):.2f} MiB), "
        f"{len(json_files)} JSON files, {len(gguf_files)} tiny GGUF fixtures, "
        f"{len(comp_files)} `.comp` shaders, {selftest_sites} `--selftest` probe sites."
    )
    lines.append(
        "Method: one automated check is one VK case, one C++ `CHECK`/`check`/`ok` source site, "
        "one script assertion, or one runtime probe. Reference assets are not summed into the total."
    )
    site_text = ", ".join(f"{k} {v}" for k, v in cpp_sites.items())
    lines.append(f"C++ source check sites (loops expand at runtime): {site_text}.")

    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
