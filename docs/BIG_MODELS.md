# Big models: weights on disk

The engine can run a model that does **not** fit in RAM. The packed weights stay
in a file on disk and pages are streamed on demand through the GPU.

## How it works

1. On the first start in this mode, the engine writes `<model>.gguf.aultrai`
   next to the GGUF. It contains the packed (repacked) weights and is roughly
   the size of the model. The header has a `ready` flag, so an interrupted write
   is never treated as valid on the next start.
2. The file is memory-mapped (`CreateFileMapping` + `MapViewOfFile`) and
   imported into Vulkan in 2 GiB windows through
   `VK_EXT_external_memory_host`. The GPU reads page-cache pages directly;
   nothing is copied into VRAM.
3. Windows keeps resident only the pages that are touched. The engine sets a
   low memory priority and trims its working set when the budget is exceeded.
   Evicted pages are read back from disk on the next use.

This is a page-cache strategy, not an expert-aware cache: there is no
prefetch, no LRU over experts and no routing skip. The first pass and every
cache miss are therefore slower, but the model runs.

## Controls

```bat
aultrai.exe --serve --auto-memory --cache-gb 24 --ctx 32768 --model big.gguf
```

| Flag / env | Meaning |
|---|---|
| `--auto-memory` (`AULTRAI_AUTO_MEMORY=1`) | decide between in-memory and streaming from the budget |
| `--cache-gb N` (`AULTRAI_WEIGHT_CACHE_GB=N`) | RAM budget in GiB; `0`/omitted = half of physical RAM |
| `--stream-weights` / `--weights-on-disk` | force streaming even if the model would fit |
| `--ram-budget N` | hard budget in GB |

With `--auto-memory` the engine checks whether packed weights + KV cache +
recurrent state + activation arena + scales fit the budget:

- they fit -> normal load, fast path;
- they do not fit -> weights stay on disk and stream.

The decision is made at startup. Changing the budget takes effect on the next
start.

## What to expect

- Cold start includes writing/reusing the packed blob and warming the page
  cache. A 20 GB model can take tens of seconds.
- Decode speed depends on storage and page-cache hit rate; the first token
  after a miss is slow.
- KV cache and activations must still fit in memory. If they do not, reduce
  `--ctx` first, then use `--layers N`.
