# INK-054 bad GGUF mocks

Tiny, deterministic error fixtures for `tests/inkling_errors.ps1`. Each file is
about 56 KB and contains the real model's metadata + tensor-info table (names,
dims, types) with a 64-byte zero data section; **no tensor data is copied**.

| file | case | mutation |
|---|---|---|
| `base.gguf` | E-0 | valid mock (positive control) |
| `e1_missing_tensor.gguf` | E-1 | drops `blk.0.attn_k.weight` |
| `e2_head_count_23.gguf` | E-2 | `attention.head_count` array length 23 |
| `e3_swp_23.gguf` | E-3 | `sliding_window_pattern` array length 23 |
| `e4_missing_loop_start.gguf` | E-4 | removes `inkling2_loop.loop.start` |
| `no_tokenizer.gguf` | E-4b | removes `tokenizer.ggml.tokens` |
| `e5_bad_quant.gguf` | E-5 | `blk.0.attn_k.weight` type 99 |
| `e6_head_dim_96.gguf` | E-6 | `attention.key_length` = 96 |
| `e7_oom.gguf` | E-7 | inflates `token_embd.weight` rows so the Q8_0 blob exceeds the 32 GiB engine cap |
| `e8_slot_cap.gguf` | E-8 | `loop.count` = 100 (1212 visits > 64) |
| `e9_varying_loop.gguf` | E-9 | `loop.varying` = true |
| `e12_truncated.gguf` | E-12 | base truncated inside the metadata |
| `bad_magic.gguf` | E-12b | `NOTGGUF` magic |
| `bad_version.gguf` | E-12c | GGUF version 4 |
| (none) | E-13 | missing path (no file) |

The tokenizer arrays are replaced with an 8-token vocab and
`vocab_size`/`vocab_size_unpadded` are set to 8, so the mock stays tiny while
`load_config()` gets a consistent vocab.

Regenerate after a reviewed model/commit change:

```powershell
python tests\reference\inkling\bad\make_bad_gguf.py C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf
pwsh tests\inkling_errors.ps1 -Regenerate
```

The generator is deterministic: rerunning it must not change any `.gguf`
(`git diff --exit-code tests/reference/inkling/bad`).

Deferred cases: E-5b (IQ4_NL without the native dequantizer, waits for INK-005),
E-10/E-11 (full generation), E-14/E-15 (server lifetime/HTTP).
