#!/usr/bin/env python3
"""Inkling reference fixture helper.

This script has two jobs:

1. ``metadata`` (no llama.cpp required):
   Reconstruct the tokenizer expected by llama.cpp's pinned ``inkling2``
   pre-tokenizer (GPT4O regex + byte-level BPE + ``ignore_merges``) from the
   GGUF tokenizer metadata, and render the GGUF chat template. The output is
   an *independent* baseline, marked ``source=gguf-metadata``. It is not a
   substitute for a llama.cpp parity baseline.

2. ``assemble`` (after ``-Generate`` on a pinned llama.cpp build):
   Consume raw llama-server JSON responses captured by
   ``tests/inkling_reference.ps1`` and write the authoritative fixtures,
   marked ``source=llama.cpp``.

Both paths write UTF-8 (no BOM), LF newlines, stable key order, and no
timestamps, so repeated generation is byte-identical.

The GGUF reader and tokenizer are intentionally dependency-free (stdlib only).
Chat rendering additionally needs ``jinja2``; without it the chat step is
reported as SKIP instead of failing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
TOKENIZER_FILE = "tokenizer-prompts.json"
CHAT_FILE = "chat-cases.json"
GREEDY_FILE = "greedy-prompts.json"
LOGITS_DIR = "logits"
MANIFEST_FILE = "fixtures.manifest.json"

# Unicode White_Space property (not str.isspace(), which includes U+001C..1F).
WHITESPACE = frozenset(
    [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680]
    + list(range(0x2000, 0x200B))
    + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
)

A_CATEGORIES = frozenset(("Lu", "Lt", "Lm", "Lo"))
B_CATEGORIES = frozenset(("Ll", "Lm", "Lo"))


# ---------------------------------------------------------------------------
# GGUF metadata
# ---------------------------------------------------------------------------


class GGUFError(RuntimeError):
    pass


def read_gguf_metadata(path: Path) -> dict[str, Any]:
    """Read every GGUF key/value pair. Arrays are materialized (tokens/merges)."""

    with path.open("rb") as fh:
        def take(n: int) -> bytes:
            data = fh.read(n)
            if len(data) != n:
                raise GGUFError(f"truncated GGUF while reading {n} bytes")
            return data

        def u32() -> int:
            return struct.unpack("<I", take(4))[0]

        def u64() -> int:
            return struct.unpack("<Q", take(8))[0]

        def string() -> str:
            size = u64()
            return take(size).decode("utf-8", "replace")

        def value(kind: int) -> Any:
            scalars = {
                0: ("<B", 1),
                1: ("<b", 1),
                2: ("<H", 2),
                3: ("<h", 2),
                4: ("<I", 4),
                5: ("<i", 4),
                6: ("<f", 4),
                7: ("<B", 1),
                10: ("<Q", 8),
                11: ("<q", 8),
                12: ("<d", 8),
            }
            if kind in scalars:
                fmt, size = scalars[kind]
                raw = take(size)
                if kind == 7:
                    return raw[0] != 0
                return struct.unpack(fmt, raw)[0]
            if kind == 8:
                return string()
            if kind == 9:
                item_kind = u32()
                count = u64()
                return [value(item_kind) for _ in range(count)]
            raise GGUFError(f"unsupported GGUF value type {kind}")

        if take(4) != b"GGUF":
            raise GGUFError(f"{path} is not a GGUF file")
        version = u32()
        u64()  # tensor count
        kv_count = u64()
        metadata: dict[str, Any] = {"general.gguf_version": version}
        for _ in range(kv_count):
            key = string()
            kind = u32()
            metadata[key] = value(kind)
        return metadata


# ---------------------------------------------------------------------------
# Byte-level tokenizer (llama.cpp GPT4O pre-tokenizer + BPE)
# ---------------------------------------------------------------------------


def build_byte_maps() -> tuple[dict[int, str], dict[str, int]]:
    """GPT-2 byte <-> unicode map, matching llama.cpp's unicode.cpp."""
    direct = (
        list(range(0x21, 0x7F))
        + list(range(0xA1, 0xAD))
        + list(range(0xAE, 0x100))
    )
    codepoints = list(direct)
    extra = 0
    for byte in range(256):
        if byte not in direct:
            direct.append(byte)
            codepoints.append(256 + extra)
            extra += 1
    byte_to_uni = {
        byte: chr(codepoint) for byte, codepoint in zip(direct, codepoints)
    }
    uni_to_byte = {char: byte for byte, char in byte_to_uni.items()}
    return byte_to_uni, uni_to_byte


def decode_ids(vocab: list[str], ids: Iterable[int]) -> str:
    """Decode ids through the byte map; special tokens are kept as UTF-8 text."""
    _, uni_to_byte = build_byte_maps()
    raw = bytearray()
    for token_id in ids:
        for char in vocab[int(token_id)]:
            byte = uni_to_byte.get(char)
            if byte is None:
                raw.extend(char.encode("utf-8"))
            else:
                raw.append(byte)
    return raw.decode("utf-8", "replace")


class Tokenizer:
    def __init__(self, metadata: dict[str, Any]):
        try:
            self.tokens: list[str] = metadata["tokenizer.ggml.tokens"]
            self.merges: list[str] = metadata["tokenizer.ggml.merges"]
        except KeyError as exc:  # pragma: no cover - malformed model
            raise GGUFError(f"missing tokenizer metadata: {exc}") from exc

        self.pre = metadata.get("tokenizer.ggml.pre", "")
        if self.pre != "inkling2":
            raise GGUFError(
                f"expected tokenizer.ggml.pre=inkling2, found {self.pre!r}"
            )

        self._byte_to_uni, self._uni_to_byte = build_byte_maps()

        self._token_to_id: dict[str, int] = {}
        for token_id, token in enumerate(self.tokens):
            self._token_to_id.setdefault(token, token_id)

        self._ranks: dict[tuple[str, str], int] = {}
        for rank, merge in enumerate(self.merges):
            left, sep, right = merge.partition(" ")
            if not sep:
                raise GGUFError(f"malformed merge entry at {rank}: {merge!r}")
            self._ranks.setdefault((left, right), rank)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for word in self._split_gpt4o(text):
            ids.extend(self._bpe_word(self._byte_encode(word)))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        encoded = "".join(self.tokens[int(token_id)] for token_id in ids)
        raw = bytes(self._uni_to_byte[ch] for ch in encoded)
        return raw.decode("utf-8", "replace")

    # -- pre-tokenizer ------------------------------------------------------

    @staticmethod
    def _split_gpt4o(text: str) -> list[str]:
        pieces: list[str] = []
        pos = 0
        size = len(text)
        while pos < size:
            end = Tokenizer._match_word(text, pos)
            if end is not None:
                pieces.append(text[pos:end])
                pos = end
                continue

            ch = text[pos]
            if _is_number(ch):
                end = pos
                while end < size and _is_number(text[end]) and end - pos < 3:
                    end += 1
                pieces.append(text[pos:end])
                pos = end
                continue

            punct = pos + 1 if ch == " " and pos + 1 < size else pos
            if punct < size:
                candidate = text[punct]
                if (
                    not _is_whitespace(candidate)
                    and not _is_letter(candidate)
                    and not _is_number(candidate)
                ):
                    end = punct
                    while end < size and not (
                        _is_whitespace(text[end])
                        or _is_letter(text[end])
                        or _is_number(text[end])
                    ):
                        end += 1
                    while end < size and text[end] in "\r\n/":
                        end += 1
                    pieces.append(text[pos:end])
                    pos = end
                    continue

            whitespace = 0
            while pos + whitespace < size and _is_whitespace(text[pos + whitespace]):
                whitespace += 1
            if whitespace:
                last_newline = -1
                for offset in range(pos, pos + whitespace):
                    if text[offset] in "\r\n":
                        last_newline = offset
                if last_newline >= 0:
                    end = last_newline + 1
                elif whitespace > 1 and pos + whitespace < size:
                    end = pos + whitespace - 1
                else:
                    end = pos + whitespace
                pieces.append(text[pos:end])
                pos = end
                continue

            pieces.append(ch)
            pos += 1
        return pieces

    @staticmethod
    def _match_word(text: str, pos: int) -> int | None:
        size = len(text)
        index = pos
        if index < size:
            ch = text[index]
            if ch not in "\r\n" and not _is_letter(ch) and not _is_number(ch):
                index += 1
        start = index

        # Alternative 1: A* B+ contraction?
        run_end = index
        while run_end < size and _in_a(text[run_end]):
            run_end += 1
        for split in range(run_end, start - 1, -1):
            end = split
            while end < size and _in_b(text[end]):
                end += 1
            if end > split:
                return _contraction_end(text, end)

        # Alternative 2: A+ B* contraction?
        run_end = index
        while run_end < size and _in_a(text[run_end]):
            run_end += 1
        if run_end > index:
            end = run_end
            while end < size and _in_b(text[end]):
                end += 1
            return _contraction_end(text, end)
        return None

    # -- BPE ----------------------------------------------------------------

    def _bpe_word(self, word: str) -> list[int]:
        if word in self._token_to_id:
            return [self._token_to_id[word]]

        symbols = list(word)
        while len(symbols) > 1:
            best: tuple[int, int] | None = None
            for index in range(len(symbols) - 1):
                rank = self._ranks.get((symbols[index], symbols[index + 1]))
                if rank is not None and (best is None or rank < best[0]):
                    best = (rank, index)
            if best is None:
                break
            index = best[1]
            symbols[index : index + 2] = [symbols[index] + symbols[index + 1]]

        ids: list[int] = []
        for symbol in symbols:
            token_id = self._token_to_id.get(symbol)
            if token_id is not None:
                ids.append(token_id)
                continue
            for char in symbol:
                byte_id = self._token_to_id.get(char)
                if byte_id is None:
                    raise GGUFError(f"missing byte token for {char!r}")
                ids.append(byte_id)
        return ids

    def _byte_encode(self, text: str) -> str:
        return "".join(self._byte_to_uni[byte] for byte in text.encode("utf-8"))


def _unicode_category(ch: str) -> str:
    return unicodedata.category(ch)


def _is_letter(ch: str) -> bool:
    return _unicode_category(ch).startswith("L")


def _is_mark(ch: str) -> bool:
    return _unicode_category(ch).startswith("M")


def _is_number(ch: str) -> bool:
    return _unicode_category(ch).startswith("N")


def _is_whitespace(ch: str) -> bool:
    return ord(ch) in WHITESPACE


def _in_a(ch: str) -> bool:
    category = _unicode_category(ch)
    return category in A_CATEGORIES or category.startswith("M")


def _in_b(ch: str) -> bool:
    category = _unicode_category(ch)
    return category in B_CATEGORIES or category.startswith("M")


def _contraction_end(text: str, index: int) -> int:
    if index + 1 < len(text) and text[index] == "'":
        second = text[index + 1]
        if second in "sStTmMdD":
            return index + 2
        if index + 2 < len(text):
            third = text[index + 2]
            if (
                (second in "rR" and third in "eE")
                or (second in "vV" and third in "eE")
                or (second in "lL" and third in "lL")
            ):
                return index + 3
    return index


# ---------------------------------------------------------------------------
# Chat template
# ---------------------------------------------------------------------------


def render_chat(
    template: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    reasoning_effort: float | str | None = None,
) -> str | None:
    try:
        import jinja2
    except ImportError:
        return None

    # llama.cpp's minja adds {% generation %} markers for masking. They emit no
    # text; strip them so a plain Jinja2 environment can render the template.
    cleaned = template
    for tag in ("{%- generation -%}", "{%- endgeneration -%}", "{% generation %}", "{% endgeneration %}"):
        cleaned = cleaned.replace(tag, "")

    def raise_exception(message: str) -> None:
        raise ValueError(message)

    def to_json(value: Any, sort_keys: bool = False, separators: tuple[str, str] = (",", ":")) -> str:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=sort_keys, separators=separators
        )

    environment = jinja2.Environment(
        autoescape=False,
        keep_trailing_newline=True,
    )
    environment.globals["raise_exception"] = raise_exception
    environment.filters["tojson"] = to_json
    rendered = environment.from_string(cleaned).render(
        messages=messages,
        tools=tools or [],
        reasoning_effort=reasoning_effort,
        add_generation_prompt=False,
    )
    return rendered


# ---------------------------------------------------------------------------
# JSON / manifest helpers
# ---------------------------------------------------------------------------


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_info(path: Path) -> dict[str, Any]:
    return {
        "file": path.name,
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def read_commit(root: Path) -> str:
    commit = (root / "llama-commit.txt").read_text(encoding="utf-8").strip()
    if len(commit) != 40 or any(ch not in "0123456789abcdef" for ch in commit):
        raise ValueError(f"invalid llama-commit.txt: {commit!r}")
    return commit


def fixture_files(root: Path) -> list[Path]:
    """Known fixture paths in a stable order; only existing ones are returned."""
    candidates = [
        root / "llama-commit.txt",
        root / "llama-version.txt",
        root / "llama-binary.sha256",
        root / "prompts.json",
        root / TOKENIZER_FILE,
        root / CHAT_FILE,
        root / GREEDY_FILE,
    ]
    candidates.extend(sorted((root / LOGITS_DIR).glob("*.json")))
    return [path for path in candidates if path.is_file()]


def build_manifest(
    root: Path,
    model: Path,
    commit: str,
    mode: str,
    skipped: list[str],
    counts: dict[str, int],
    info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    files = []
    for path in fixture_files(root):
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "inkling-reference-manifest",
        "llama_commit": commit,
        "mode": mode,
        "model": info if info is not None else model_info(model),
        "files": files,
        "counts": counts,
        "skipped": skipped,
    }


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_metadata(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    model = Path(args.model).resolve()
    commit = read_commit(root)
    metadata = read_gguf_metadata(model)
    tokenizer = Tokenizer(metadata)
    info = model_info(model)

    prompts_doc = read_json(root / "prompts.json")
    prompts = prompts_doc.get("prompts", [])
    if not prompts:
        raise ValueError("prompts.json has no prompts")

    tokenizer_results = []
    for prompt in prompts:
        text = prompt["text"]
        ids = tokenizer.encode(text)
        decoded = tokenizer.decode(ids)
        if decoded != text:
            raise ValueError(
                f"tokenizer round-trip failed for {prompt['id']}: "
                f"{decoded!r} != {text!r}"
            )
        tokenizer_results.append(
            {
                "id": prompt["id"],
                "text": text,
                "purpose": prompt.get("purpose", ""),
                "count": len(ids),
                "ids": ids,
                "tokens": [tokenizer.tokens[token_id] for token_id in ids],
            }
        )

    tokenizer_doc = {
        "schema_version": SCHEMA_VERSION,
        "kind": "inkling-tokenizer-reference",
        "llama_commit": commit,
        "model": info,
        "source": "gguf-metadata",
        "pre_tokenizer": tokenizer.pre,
        "add_bos": False,
        "add_special": False,
        "ignore_merges": True,
        "note": (
            "Independent tokenizer reconstruction from GGUF metadata using the "
            "pinned llama.cpp inkling2/GPT4O pre-tokenizer and BPE merges. "
            "Re-run tests/inkling_reference.ps1 -Generate for a llama.cpp "
            "parity baseline."
        ),
        "prompts": tokenizer_results,
    }
    write_json(root / TOKENIZER_FILE, tokenizer_doc)

    skipped: list[str] = []
    chat_doc = read_json(root / CHAT_FILE)
    chat_cases = chat_doc.get("cases", [])
    template = metadata.get("tokenizer.chat_template")
    if not template:
        raise GGUFError("model has no tokenizer.chat_template")

    rendered_cases = []
    chat_source = "gguf-chat-template"
    for case in chat_cases:
        rendered = render_chat(
            template,
            case["messages"],
            case.get("tools"),
            chat_doc.get("reasoning_effort_default"),
        )
        if rendered is None:
            skipped.append("chat-cases: jinja2 not installed")
            chat_source = "unavailable"
            rendered = None
        rendered_cases.append(
            {
                "id": case["id"],
                "messages": case["messages"],
                **({"tools": case["tools"]} if "tools" in case else {}),
                "render": rendered,
            }
        )

    output_chat = {
        "schema_version": SCHEMA_VERSION,
        "kind": "inkling-chat-reference",
        "llama_commit": commit,
        "model": info,
        "source": chat_source,
        "reasoning_effort_default": chat_doc.get("reasoning_effort_default", 0.9),
        "note": (
            "Rendered from the GGUF tokenizer.chat_template with Jinja2. "
            "Re-run -Generate to replace this with llama-server /apply-template."
        ),
        "cases": rendered_cases,
    }
    write_json(root / CHAT_FILE, output_chat)

    manifest = build_manifest(
        root,
        model,
        commit,
        "metadata",
        skipped,
        {
            "tokenizer_prompts": len(tokenizer_results),
            "chat_cases": len(rendered_cases),
        },
        info=info,
    )
    write_json(root / MANIFEST_FILE, manifest)

    print(f"metadata: wrote {TOKENIZER_FILE} ({len(tokenizer_results)} prompts)")
    print(f"metadata: wrote {CHAT_FILE} ({len(rendered_cases)} cases, source={chat_source})")
    print(f"metadata: wrote {MANIFEST_FILE} ({len(manifest['files'])} files)")
    return 0


def _load_reference_tokenizer(root: Path, model: Path) -> Tokenizer:
    return Tokenizer(read_gguf_metadata(model))


def cmd_verify(args: argparse.Namespace) -> int:
    """Recompute metadata fixtures and compare ids/renders with committed files."""
    root = Path(args.root).resolve()
    model = Path(args.model).resolve()
    metadata = read_gguf_metadata(model)
    tokenizer = Tokenizer(metadata)

    tokenizer_doc = read_json(root / TOKENIZER_FILE)
    expected = {item["id"]: item for item in tokenizer_doc["prompts"]}
    prompts = read_json(root / "prompts.json")["prompts"]
    failures = 0
    for prompt in prompts:
        actual_ids = tokenizer.encode(prompt["text"])
        expected_ids = expected.get(prompt["id"], {}).get("ids")
        if expected_ids != actual_ids:
            failures += 1
            print(f"FAIL {prompt['id']}: expected {expected_ids}, got {actual_ids}")
        else:
            print(f" OK  {prompt['id']}: {len(actual_ids)} ids")

    if failures:
        print(f"VERIFY: {failures}/{len(prompts)} tokenizer prompts differ")
        return 1
    print(f"VERIFY: tokenizer {len(prompts)}/{len(prompts)} match GGUF metadata")

    if not args.chat:
        return 0

    template = metadata.get("tokenizer.chat_template")
    chat_doc = read_json(root / CHAT_FILE)
    for case in chat_doc["cases"]:
        rendered = render_chat(
            template,
            case["messages"],
            case.get("tools"),
            chat_doc.get("reasoning_effort_default"),
        )
        if case.get("render") is None:
            print(f"SKIP {case['id']}: no committed render")
            continue
        if rendered != case["render"]:
            failures += 1
            print(f"FAIL {case['id']}: chat render differs")
        else:
            print(f" OK  {case['id']}: chat render")
    if failures:
        print(f"VERIFY: {failures} chat case(s) differ")
        return 1
    print("VERIFY: chat renders match GGUF template")
    return 0


def _read_raw(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"missing raw llama-server response: {path}")
    return read_json(path)


def cmd_assemble(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    raw = Path(args.raw_dir).resolve()
    model = Path(args.model).resolve()
    commit = read_commit(root)
    info = model_info(model)

    prompts_doc = read_json(root / "prompts.json")
    prompts = prompts_doc["prompts"]

    metadata = read_gguf_metadata(model)
    vocab = metadata["tokenizer.ggml.tokens"]

    tokenizer_results = []
    for prompt in prompts:
        response = _read_raw(raw / "tokenize" / f"{prompt['id']}.json")
        ids = response.get("tokens")
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"/tokenize returned no tokens for {prompt['id']}")
        normalized_ids = [int(token_id) for token_id in ids]
        tokenizer_results.append(
            {
                "id": prompt["id"],
                "text": prompt["text"],
                "purpose": prompt.get("purpose", ""),
                "count": len(normalized_ids),
                "ids": normalized_ids,
                "tokens": [vocab[token_id] for token_id in normalized_ids],
            }
        )

    output_tokenizer = {
        "schema_version": SCHEMA_VERSION,
        "kind": "inkling-tokenizer-reference",
        "llama_commit": commit,
        "model": info,
        "source": "llama.cpp",
        "pre_tokenizer": metadata.get("tokenizer.ggml.pre", ""),
        "add_bos": bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
        "add_special": False,
        "ignore_merges": True,
        "note": "Generated from llama-server /tokenize on the pinned build.",
        "prompts": tokenizer_results,
    }
    write_json(root / TOKENIZER_FILE, output_tokenizer)

    chat_input = read_json(root / CHAT_FILE)
    rendered_cases = []
    for case in chat_input["cases"]:
        response = _read_raw(raw / "apply-template" / f"{case['id']}.json")
        prompt_text = response.get("prompt")
        if not isinstance(prompt_text, str):
            raise ValueError(f"/apply-template returned no prompt for {case['id']}")
        rendered_cases.append(
            {
                "id": case["id"],
                "messages": case["messages"],
                **({"tools": case["tools"]} if "tools" in case else {}),
                "render": prompt_text,
            }
        )
    write_json(
        root / CHAT_FILE,
        {
            "schema_version": SCHEMA_VERSION,
            "kind": "inkling-chat-reference",
            "llama_commit": commit,
            "model": info,
            "source": "llama.cpp/llama-server /apply-template",
            "reasoning_effort_default": chat_input.get(
                "reasoning_effort_default", 0.9
            ),
            "note": "Generated with llama-server /apply-template on the pinned build.",
            "cases": rendered_cases,
        },
    )

    settings = {
        "n_predict": 16,
        "temperature": 0.0,
        "top_k": 1,
        "top_p": 1.0,
        "seed": 0,
        "n_probs": 10,
    }
    greedy_results = []
    for prompt in prompts[:3]:
        response = _read_raw(raw / "completion" / f"{prompt['id']}.json")
        steps = _completion_steps(response, prompt["id"])
        if len(steps) != settings["n_predict"]:
            raise ValueError(
                f"{prompt['id']}: expected 16 generated tokens, got {len(steps)} "
                "(model stopped early or n_predict was not 16)"
            )
        greedy_results.append(
            {
                "id": prompt["id"],
                "prompt": prompt["text"],
                "prompt_ids": [],
                "tokens": [step["chosen"]["id"] for step in steps],
                "text": decode_ids(vocab, [step["chosen"]["id"] for step in steps]),
            }
        )
        logits_doc = {
            "schema_version": SCHEMA_VERSION,
            "kind": "inkling-logits-reference",
            "llama_commit": commit,
            "model": info,
            "source": "llama.cpp/llama-server /completion",
            "id": prompt["id"],
            "prompt": prompt["text"],
            "settings": settings,
            "steps": [
                {
                    "index": index,
                    "chosen": step["chosen"],
                    "top": step["top"],
                }
                for index, step in enumerate(steps)
            ],
        }
        write_json(root / LOGITS_DIR / f"{prompt['id']}.json", logits_doc)

    # Prompt token ids for greedy fixtures come from the tokenizer fixture.
    by_id = {item["id"]: item for item in tokenizer_results}
    for result in greedy_results:
        result["prompt_ids"] = by_id[result["id"]]["ids"]

    write_json(
        root / GREEDY_FILE,
        {
            "schema_version": SCHEMA_VERSION,
            "kind": "inkling-greedy-reference",
            "llama_commit": commit,
            "model": info,
            "source": "llama.cpp/llama-server /completion",
            "settings": settings,
            "note": "Greedy (temperature 0) continuation for the first three prompts.",
            "results": greedy_results,
        },
    )

    manifest = build_manifest(
        root,
        model,
        commit,
        "llama.cpp",
        [],
        {
            "tokenizer_prompts": len(tokenizer_results),
            "chat_cases": len(rendered_cases),
            "greedy_prompts": len(greedy_results),
            "logits_prompts": len(greedy_results),
        },
        info=info,
    )
    write_json(root / MANIFEST_FILE, manifest)
    print(
        "assemble: wrote tokenizer, chat, greedy, logits "
        f"({len(tokenizer_results)}/{len(rendered_cases)}/{len(greedy_results)})"
    )
    return 0


def _completion_steps(response: dict[str, Any], prompt_id: str) -> list[dict[str, Any]]:
    probabilities = response.get("completion_probabilities")
    if not isinstance(probabilities, list) or not probabilities:
        raise ValueError(f"/completion returned no completion_probabilities for {prompt_id}")

    steps = []
    for index, entry in enumerate(probabilities):
        token_id = entry.get("id")
        token_text = entry.get("token")
        logprob = entry.get("logprob")
        top = entry.get("top_logprobs")
        if token_id is None or token_text is None or logprob is None:
            raise ValueError(f"{prompt_id} step {index}: incomplete chosen token")
        if not isinstance(top, list) or len(top) < 10:
            raise ValueError(
                f"{prompt_id} step {index}: expected >= 10 top logprobs, got {len(top or [])}"
            )
        normalized_top = [
            {
                "id": int(item["id"]),
                "token": item["token"],
                "logprob": float(item["logprob"]),
            }
            for item in top[:10]
        ]
        steps.append(
            {
                "chosen": {
                    "id": int(token_id),
                    "token": token_text,
                    "logprob": float(logprob),
                },
                "top": normalized_top,
            }
        )
    return steps


def cmd_manifest(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    model = Path(args.model).resolve()
    commit = read_commit(root)
    manifest = build_manifest(
        root,
        model,
        commit,
        args.mode,
        [],
        {},
    )
    write_json(root / MANIFEST_FILE, manifest)
    print(f"manifest: {len(manifest['files'])} files")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    metadata = sub.add_parser("metadata", help="generate tokenizer + chat from GGUF")
    metadata.add_argument("--root", required=True)
    metadata.add_argument("--model", required=True)
    metadata.set_defaults(func=cmd_metadata)

    verify = sub.add_parser("verify", help="verify committed fixtures against GGUF")
    verify.add_argument("--root", required=True)
    verify.add_argument("--model", required=True)
    verify.add_argument("--chat", action="store_true")
    verify.set_defaults(func=cmd_verify)

    assemble = sub.add_parser("assemble", help="assemble fixtures from llama-server JSON")
    assemble.add_argument("--root", required=True)
    assemble.add_argument("--model", required=True)
    assemble.add_argument("--raw-dir", required=True)
    assemble.set_defaults(func=cmd_assemble)

    manifest = sub.add_parser("manifest", help="recompute fixtures.manifest.json")
    manifest.add_argument("--root", required=True)
    manifest.add_argument("--model", required=True)
    manifest.add_argument("--mode", default="manual")
    manifest.set_defaults(func=cmd_manifest)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (GGUFError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
