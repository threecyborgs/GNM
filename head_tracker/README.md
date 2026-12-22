# GNM Head-Tracking Studio

Interactive, 100% local real-time 3D head-tracking studio built on top of **[google/GNM](https://github.com/google/GNM)** (Apache 2.0): **GNM Head v4** (17,821 vertices), **GLR `edge_xxs`** (729 dense 2D facial & intraoral landmarks), **GMR `vit_large`** (3D identity/expression/pose regression), and the **OpenXR Expression Mapper** (68 blendshapes).

## Installation & Launch

From the repository root (Python 3.12+):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[studio]"
gnm-studio --open
```

Or run directly as a module:

```bash
python -m head_tracker.run --host 127.0.0.1 --port 8765
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765).

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--host` | `127.0.0.1` | Bind address (server-side native camera is auto-disabled on non-loopback hosts unless `--allow-remote-cam` is passed). |
| `--port` | `8765` | HTTP / WebSocket listening port. |
| `--backend` | `auto` | Force inference backend: `auto`, `coreml`, `litert-gpu`, or `cpu` (also via `GNM_BACKEND`). |
| `--open` | `false` | Open the Studio UI in your default browser once models finish loading. |
| `--allow-remote-cam` | `false` | Opt-in to allow server-side native camera capture when bound non-loopback. |

> **First-run cache**: Official Google GNM checkpoints (~1.85 GB) and compiled Apple CoreML `.mlpackage` caches (~900 MB, keyed by TFLite SHA-256) are stored in `~/.cache/gnm`.

---

## Apple Silicon Acceleration (`Pure ANE + Metal`)

On Apple Silicon (`arm64`, macOS 14+), `head_tracker/coreml_converter.py` converts the cached `.tflite` FlatBuffers directly into CoreML MIL `.mlpackage` bundles with zero intermediate frameworks (supporting >1 GB out-of-line FlatBuffer buffers):

1. **100% Pure Apple Neural Engine GLR (`head_tracker/glr_worker.py`)**:
   - Vanilla `coremltools` conversion of `glr/edge_xxs/model.tflite` falls off the ANE for two specific reasons:
     1. Ops `#65..72` flatten `[1, 28, 28, 256]` into a `[28, 7168]` 2D spatial projection. Rewriting this into two equivalent 4D matmuls (`[1, 1, 10, 28] @ [1, 256, 28, 28] @ [1, 1, 28, 10]`) keeps the feature map ANE-native.
     2. Ops `#565..576` are 12 tiny elementwise post-ops (`ABS`, `MINIMUM`, `SIGN`, `SUB`, `DIV`, `LESS_EQUAL`, `SELECT`, `ADD`, `MUL`, `EXP`) on `[1, 729, 2]` and `[1, 729, 1]` that force the entire Transformer tail off ANE onto CPU.
   - Hoisting those 12 post-ops into NumPy (`<0.015 ms`, with a defensive `[-20, 12]` clamp on `log_var` before `exp()`) lets Apple's **`MLComputePlan`** schedule **`595 / 595` non-const MIL ops on `MLNeuralEngineComputeDevice`** (`0` CPU ops, `0%` Metal GPU) — cutting GLR latency to **`5.18 ms` solo / `7.1 ms` concurrent p50** (`0.27 px` mean error vs. FP32).
2. **Zero-GIL Metal GPU GMR + Parallel BLAS Mesh (`head_tracker/gmr_worker.py`)**:
   - `gmr/vit_large` runs in **CoreML FP16-Mixed** on Apple Metal MPSGraph (`keep_fp32_ops=("reduce_mean", "rsqrt", "softmax", "exp", "log", "real_div", "sin", "cos")`), preventing ViT-Large LayerNorm/Softmax FP16 overflow while shrinking model size from `1,873 MB → 891 MB` (`-52%`, `0.18 mm` mean error vs. FP32).
   - Runs inside a dedicated spawned child process communicating over POSIX `shared_memory` (`190 KB` `uint8` crop in, `116 KB` results out) + kernel `mp.Pipe`, completely eliminating Python GIL contention with the FastAPI / ANE GLR main process.
   - Evaluates the 17,821-vertex GNM mesh via **4-thread parallel BLAS** slabs, applies **exact head-local Linear Blend Skinning** (neck counter-rotation `R_head.T` around `J_1` + eyeball gaze rotations around `J_2`/`J_3`, `0.005 mm` max error vs. full `gnm_head(...)`), maps all 68 OpenXR blendshapes, and pre-quantizes `int16` mesh bytes right inside the worker (`0.00 ms` main-process mesh work).
3. **Automatic Cross-Platform Fallback Ladder**:
   - **Apple Silicon (macOS 14+)** → `CoreML Pure ANE + Metal`
   - **Other GPU platforms / fallback** → `LiteRT GPU` (GLR FP16 + GMR FP32)
   - **Universal fallback** → `LiteRT CPU (XNNPACK)`

---

## Reproducible Benchmarks & Tests

Run the full A/B benchmark across `cpu`, `litert-gpu`, and `coreml` plus `MLComputePlan` verification:

```bash
python -m head_tracker.benchmark --backends cpu litert-gpu coreml --frames 120 --json bench.json
```

Run unit & protocol smoke tests:

```bash
pytest head_tracker/test_head_tracker.py
```

Regenerate dark/light README charts from a benchmark JSON:

```bash
python scripts/generate_benchmark_charts.py --bench-json bench.json --out-dir assets/studio
```

---

## Binary WebSocket v2 Protocol

`/ws/track` streams a 16-byte little-endian `<IIII` header followed by 4-byte-aligned payloads:

```text
[uint32 json_len][uint32 landmarks_len][uint32 verts_len][uint32 jpeg_len]
  + space-padded UTF-8 JSON metadata (4-byte aligned)
  + float32[729, 3] normalized 2D landmarks + uncertainty (8,748 B)
  + int16[17821, 3] mesh vertices @ 40,000 units/m (106,926 B, 0.025 mm resolution, -50% vs f32)
  + JPEG frame bytes (Native Camera / Sample Video only)
```

- Clients negotiate `i16` via `{"action": "set_capabilities", "verts_fmt": "i16"}` (automatic `f32` fallback).
- Coalescing async sender mailbox overlaps network flushes with next-frame ANE inference while preserving unsent mesh deltas and tracking coalesced browser webcam acks (`meta.acks`).

## Rendering & Privacy / Security

- **Dual WebGL2 Renderers (`head_tracker/static/index.html`)**:
  - Primary opaque pass (`/api/mesh/triangles`, 33,788 tris) with hardware backface culling (`gl.CULL_FACE`), soft wrap-diffuse studio shading, and translucent AR depth pre-pass (`colorMask(false)` → `colorMask(true)`).
  - Dedicated additive wet corneal catchlight pass (`/api/mesh/cornea`, 1,536 `eye_exteriors` tris).
- **100% Local & Hardened Loopback Defaults**:
  - No video frames or telemetry ever leave your machine.
  - `/ws/track` enforces WebSocket `Origin` validation before `accept()` to prevent Cross-Site WebSocket Hijacking (CSWSH) of local cameras, bounds `device_index` (`0..16`), caps incoming frame sizes at `4 MB`, and disables server-side native camera capture on non-loopback hosts unless `--allow-remote-cam` is passed.
