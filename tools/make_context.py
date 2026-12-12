#!/usr/bin/env python3
"""Concatenate the repository documentation into one markdown bundle.

The output is generated, not published: it exists so the whole documentation
set can be pasted into another tool as a single context file. The public docs
stay the individual `*.md` files in the repository.

Usage:
    python tools/make_context.py                 # write .agens/context/ALL-DOCS.md
    python tools/make_context.py --out PATH      # write somewhere else
    python tools/make_context.py --check         # exit 1 if the bundle is stale

Deterministic by construction: LF endings, no timestamps, fixed input order,
sorted only where the inputs have no natural order. The single build identity
in the body is the short commit sha in the header.

Standard library only; Python 3.8+.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / ".agens" / "context" / "ALL-DOCS.md"

# docs/*.md in reading order; any other docs/*.md follow, sorted.
DOCS_ORDER = [
    "INSTALL",
    "MODELS",
    "BENCHMARKS",
    "HARDWARE",
    "UI",
    "MANUAL",
    "LIMITS",
    "ARCHITECTURE",
]

# root-level pages, in reading order
ROOT_PAGES = [
    "TESTING.md",
    "PERFORMANCE.md",
    "VALIDATION.md",
    "THIRD_PARTY.md",
    "DISCLAIMER.md",
]

BUNDLE_TITLE = "Aultrai documentation bundle"

FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$")


def git_sha() -> str:
    """Short commit sha of the working tree, or 'unknown' without git."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
        ).stdout.decode("ascii", "replace").strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def docs_files() -> list:
    """docs/*.md, known order first, then the rest sorted, skipping _files."""
    d = ROOT / "docs"
    if not d.is_dir():
        return []
    present = {p.stem.upper(): p for p in d.glob("*.md") if not p.name.startswith("_")}
    out = []
    for stem in DOCS_ORDER:
        p = present.pop(stem, None)
        if p is not None:
            out.append(p)
    out.extend(present[k] for k in sorted(present))
    return out


def inputs(out_path: Path) -> list:
    """Every document that goes into the bundle, in bundle order."""
    files = []
    readme = ROOT / "README.md"
    if readme.is_file():
        files.append(readme)
    files.extend(docs_files())
    for name in ROOT_PAGES:
        p = ROOT / name
        if p.is_file():
            files.append(p)
    skip = out_path.resolve()
    return [p for p in files if p.resolve() != skip]


def slug(text: str) -> str:
    """Lowercase id stem, GitHub-compatible: punctuation dropped, spaces -> '-'."""
    s = re.sub(r"<[^>]+>", "", text)
    s = s.lower().strip()
    s = re.sub(r"[^\w\s-]", "", s, flags=re.UNICODE)
    s = re.sub(r"\s", "-", s)
    return s or "section"


def doc_slug(path: Path) -> str:
    name = path.stem.lower()
    return re.sub(r"[^a-z0-9]+", "-", name).strip("-") or "doc"


def strip_inline(text: str) -> str:
    return text.replace("`", "").replace("**", "").replace("__", "").strip()


def process(body: str, prefix: str, used: dict) -> tuple:
    """Demote headings by one level and prefix each with an explicit anchor.

    Returns (lines, headings) where headings is a list of
    (level, display_text, anchor). Code fences are copied verbatim. Links to a
    heading in the same document are re-pointed at the prefixed anchor so the
    bundle's table of contents and in-page links keep working.
    """
    lines = []
    fenced = []
    headings = []
    fence = None
    for raw in body.split("\n"):
        m = FENCE_RE.match(raw)
        if fence is not None:
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= fence[1]:
                fence = None
            lines.append(raw)
            fenced.append(True)
            continue
        if m:
            fence = (m.group(1)[0], len(m.group(1)))
            lines.append(raw)
            fenced.append(True)
            continue
        h = HEADING_RE.match(raw)
        if h:
            level = min(6, len(h.group(1)) + 1)
            text = h.group(2)
            anchor = "%s--%s" % (prefix, slug(text))
            n = used.get(anchor, 0) + 1
            used[anchor] = n
            if n > 1:
                anchor = "%s-%d" % (anchor, n)
            lines.append('<a id="%s"></a>' % anchor)
            fenced.append(True)  # never rewrite the anchor line itself
            lines.append("#" * level + " " + text)
            fenced.append(False)
            headings.append((level, strip_inline(text), anchor))
            continue
        lines.append(raw)
        fenced.append(False)

    # same-document links: "#slug" -> "#prefix--slug"
    local = {}
    for _, text, anchor in headings:
        local.setdefault(slug(text), anchor)

    def fix(match):
        target = match.group(1)
        return "](#%s)" % local.get(target, target)

    for i, line in enumerate(lines):
        if fenced[i] or "<a id=" in line:
            continue
        lines[i] = re.sub(r"\]\(#([^)]+)\)", fix, line)
    return lines, headings


def render(sources: list, sha: str) -> str:
    used = {}
    docs = []
    for path in sources:
        rel = path.relative_to(ROOT).as_posix()
        try:
            body = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise SystemExit("cannot read %s: %s" % (rel, exc))
        body = body.replace("\r\n", "\n").replace("\r", "\n")
        lines, headings = process(body, doc_slug(path), used)
        docs.append({"path": rel, "lines": lines, "headings": headings})

    n = len(docs)
    out = []
    out.append("# " + BUNDLE_TITLE)
    out.append("")
    out.append(
        "<!-- generated by tools/make_context.py from %d files, commit %s -->"
        % (n, sha)
    )
    out.append("")
    out.append(
        "This file is a generated bundle of the project documentation. It is not a"
    )
    out.append(
        "published document and it is regenerated from the sources listed below;"
    )
    out.append("edit those, never this copy.")
    out.append("")
    out.append("## Contents")
    out.append("")
    for d in docs:
        top = next((h for h in d["headings"] if h[0] == 2), None)
        if top is None:
            out.append("- `%s` (no top-level heading)" % d["path"])
            continue
        out.append("- [`%s`](#%s) — `%s`" % (top[1], top[2], d["path"]))
        for level, text, anchor in d["headings"]:
            if level == 3:
                out.append("  - [%s](#%s)" % (text, anchor))
    out.append("")

    for d in docs:
        out.append("---")
        out.append("")
        out.append("<!-- source: %s -->" % d["path"])
        out.extend(d["lines"])
        out.append("")

    text = "\n".join(out)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    text = text.rstrip("\n") + "\n"
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build one markdown bundle of the docs.")
    ap.add_argument(
        "--out",
        default=str(DEFAULT_OUT.relative_to(ROOT)),
        help="output path (default: .agens/context/ALL-DOCS.md)",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="fail if the output is missing or stale relative to the inputs",
    )
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path

    sources = inputs(out_path)
    if not sources:
        print("make_context: no input documents found", file=sys.stderr)
        return 1

    text = render(sources, git_sha())

    if args.check:
        try:
            current = out_path.read_text(encoding="utf-8")
        except OSError:
            print("make_context: %s is missing; run the script" % out_path, file=sys.stderr)
            return 1
        current = current.replace("\r\n", "\n")
        if current != text:
            print(
                "make_context: %s is stale; rerun tools/make_context.py" % out_path,
                file=sys.stderr,
            )
            return 1
        print("make_context: %s is up to date (%d files)" % (out_path, len(sources)))
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)

    size = out_path.stat().st_size
    print(
        "make_context: wrote %s — %d files, %.1f KB, %d lines"
        % (out_path, len(sources), size / 1024.0, text.count("\n"))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
