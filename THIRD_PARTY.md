# Third-party components

| Component | Version | License | Use |
|---|---|---|---|
| [cpp-httplib](https://github.com/yhirose/cpp-httplib) | 0.63.0 | MIT | HTTP/1.1 server (header-only, `third_party/httplib.h`) |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | SDK 1.3+ (minimum; built with 1.4.363) | Apache-2.0 | Vulkan API declarations (provided by the Vulkan SDK) |
| Vulkan loader (`vulkan-1`) | SDK 1.3+ | Apache-2.0 | Runtime, linked from the Vulkan SDK |
| Unicode Character Database | 15.x | Unicode License | Character tables in `src/unicode_tables.h` |
| [Three.js](https://threejs.org/) | 0.160.0 | MIT | 3D rendering in the HW X-Ray inspector (vendored under `web/vendor/three`) |
| GGUF format | v3 | specification only | File format |

`src/` and `src/vk/kernels/` are original code. No code from another inference
engine is included or linked. The engine requests Vulkan API **1.3** at instance
creation; it is tested on 1.4.x drivers (1.4.359 / SDK 1.4.363).

The Windows release folder ships the unmodified Khronos Vulkan loader as
`vulkan-1-fallback.dll`, renamed so it cannot shadow the (usually newer) loader
installed by the graphics driver; it is used only on a machine that has none.
The loader is Apache-2.0; the driver (the ICD) still comes from the GPU vendor.
