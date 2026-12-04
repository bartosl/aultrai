# Contributing

Thanks for looking at the engine.

## Build before you send a PR

```bat
build.bat
aultrai.exe --selftest
```

If you touch a Vulkan kernel, include before/after numbers from
`aultrai.exe --bench-prefill --pp 512 --runs 3` (and the model + GPU you used).

## Ground rules

- Keep the engine dependency-free: Vulkan SDK + `third_party/httplib.h` only.
- Original code only. Other runtimes may be used as external benchmarks, but
  no code is copied or linked.
- New model architecture: follow `docs/ADD_ARCH.md`. New quant formats need a
  native kernel and a test.
- Windows/MSVC is the current target; portable code is welcome but do not
  break the Windows build.
- Do not commit models, GGUF files, build outputs or local benchmark logs.

## Commit messages

Short imperative subject, then what changed and how it was measured:

```
gemm_q4k: 64x64 dp4a tile, pp512 182 -> 204 t/s
```
