# The hardware limit

Decode of a mixture-of-experts model is a **memory streaming problem**. For each
generated token the engine must read every active weight once. On the Radeon
780M the measured streaming ceiling is **70.17 GB/s** (1 GiB buffer, `uvec4`,
16 B per lane, fully linear). Everything below is measured on that box.

## Bytes per token (Qwen4-35B-A3B, IQ3_XXS)

| Node | Bytes | Measured rate |
|---|---:|---:|
| MoE experts, top-8 of 256, 40 layers | 450.4 MB | 45.7 GB/s |
| Dense projections (30 SSM Q4_K + 10 attn IQ4_XS) | 377.5 MB | 53.2 GB/s merged |
| - Q4_K `attn_qkv` alone | 283.1 MB | 54.8 GB/s (isolated) |
| - IQ4_XS `attn_q` alone | 94.4 MB | 57.8 GB/s (isolated) |
| SSM gate (Q4_K) | 141.6 MB | 61.3 GB/s |
| SSM out (Q6_K) | 204.5 MB | 68.8 GB/s |
| Attention output (Q5_K) | 57.7 MB | 58.4 GB/s |
| Output head (Q6_K) | 413.2 MB | 68.0 GB/s |
| Attention KV + SSM state | 217.6 MB | - |
| **Total** | **2,434.8 MB** | **~58 GB/s effective** |

Floor at 70.17 GB/s: **34.78 ms/token (28.7 t/s)**. The engine measures
41.4-45.0 ms, i.e. 1.19-1.29x the floor. Reaching 40 t/s would need 97.4 GB/s,
1.39x the measured peak - not possible on this memory.

## What is not the bottleneck

The obvious suspects were measured and excluded:

| Hypothesis | Experiment | Result |
|---|---|---|
| The model sits in fragmented Windows RAM | 128 MiB probe, `DEVICE_LOCAL` carveout vs shared cached heap, modes linear / 4-row GEMV / MoE scatter | **1.013x / 0.98x / 0.991x** - the carveout is not faster |
| Expert records are scattered (6 addresses) | expert capsule, side words inline in the weight blob | neutral at M=1; the layout works but does not move the rate |
| The expert slot order breaks DRAM pages | slot moved into `grid.z` (one expert per slice) | **+1.1 ms** - more workgroups cost more than the order saves |
| Barriers are too wide | `AULTRAI_BARRIER_LIGHT` (narrower access masks) | 45.21 -> 45.09 ms, noise |
| Q4_K rows are fragmented | 4-row SoA swizzle analysis | rows are already contiguous (1152 B); the swizzle would halve per-warp contiguity |

## Where the remaining time actually goes

A probe that reproduces the MoE access pattern (768 B row + 128 B side, random
448 KiB jumps between 256 experts) but does no arithmetic reaches **73.24 GB/s**.
The real MoE kernel runs at 45.7 GB/s on the same heap. The difference is inside
the shader: two 16-byte loads per 12-byte record, the IQ3 grid gather, and the
sign unpacking - ALU and latency, not memory.

That is also why the memory-side experiments above all measured as neutral: they
optimised a subsystem that was never the constraint.

## Seeing it: the HW X-Ray inspector

The UI ships a 3D package inspector for the AMD silicon the engine targets.
The **HW** button in the app bar docks it above the chat; it can be hidden at
any time, even mid-generation, and resized by dragging the splitter. A device
selector switches between six hardware blueprints:

| Blueprint | Hardware |
|---|---|
| `um790_pro` (default) | Ryzen 9 7940HS + Radeon 780M (Minisforum UM790 Pro) |
| `strix_halo` | Ryzen AI Max+ 395 + Radeon 8060S (Strix Halo, 40 CU) |
| `strix_point` | Ryzen AI 9 HX 370 + Radeon 890M (Strix Point, 16 CU) |
| `ryzen_9950x3d` | Ryzen 9 9950X3D (dual-CCD Zen 5 with 3D V-Cache) |
| `rx_9070xt` | Radeon RX 9070 XT (Navi 48, RDNA 4, 64 CU) |
| `rx_7900xtx` | Radeon RX 7900 XTX (Navi 31 MCM, 96 CU) |

When embedded, the inspector polls the engine's `/metrics` endpoint and shows
the live decode and prefill rates next to the selected package; the standalone
page has its own **LIVE** button. It is a **visualization, not a benchmark**:
the rates are the engine's own counters and the silicon view is a schematic
blueprint, not a die shot. The page is
`web/aultrai_3d_silicon_hardware_x_ray_inspector.html`; the UI walkthrough is in
[UI.md](UI.md).

## Consequences for the design

1. Do not add bytes per token. A new format only wins if it reads less.
2. Spend the ALU budget carefully: at 45.7 GB/s a MoE kernel is roughly
   balanced with its decode math; making the math cheaper is the lever.
3. Keep the dense nodes at their measured 53-69 GB/s; they are already close.
4. Prefill is the open structural gap (compute-bound on long prompts) and is the
   current focus.
