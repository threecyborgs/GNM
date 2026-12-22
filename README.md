<h1 align="center">GNM Head-Tracking Studio</h1>

<p align="center">
  <strong>Real-time 3D head tracking, 729-point landmarks &amp; 68 OpenXR blendshapes — accelerated natively on Apple Silicon (Pure ANE + Metal)</strong>
  <br />
  <em>Performance &amp; real-time studio fork of <a href="https://github.com/google/GNM">google/GNM</a> (Apache 2.0)</em>
</p>

<p align="center">
  <a href="https://github.com/threecyborgs/GNM/stargazers"><img src="https://img.shields.io/github/stars/threecyborgs/GNM?style=flat-square&logo=github" alt="GitHub Stars" /></a>
  <a href="https://github.com/google/GNM"><img src="https://img.shields.io/badge/Upstream-google%2FGNM-4285F4?style=flat-square&logo=google&logoColor=white" alt="Upstream google/GNM" /></a>
  <img src="https://img.shields.io/badge/Apple_Silicon-Pure_ANE_%2B_Metal-111111?style=flat-square&logo=apple" alt="Apple Silicon Pure ANE + Metal" />
  <img src="https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2ea44f?style=flat-square" alt="Apache 2.0 License" /></a>
</p>

![GNM Head-Tracking Studio running live on Apple Silicon Pure ANE + Metal](assets/studio/hero_studio.png)

## Why This Fork Exists

Upstream **[google/GNM](https://github.com/google/GNM)** provides an extraordinary 3D parametric head model (**GNM Head v4**, 17,821 vertices with articulated eyeballs, teeth, and tongue) and monocular predictors (**GLR** 729-point landmarks, **GMR** ViT-Large 3D mesh regression, and **OpenXR** 68-channel expression mapping) — built primarily for offline Python/Mitsuba workflows.

This fork adds **[GNM Head-Tracking Studio](head_tracker/README.md)** (`head_tracker/`), turning GNM into a **100% local, real-time interactive 3D head-tracking studio** with a direct **TFLite FlatBuffer → CoreML MIL** compiler that splits workloads cleanly across Apple Silicon's accelerators:

- **100% Pure Apple Neural Engine GLR (`595 / 595` ops on ANE)**: Rewrites the `edge_xxs` spatial pool into a 4D matmul and hoists 12 tiny elementwise post-ops out of CoreML MIL into NumPy (`<0.015 ms`), eliminating CPU fallback and achieving **`7.1 ms` p50 (`5.18 ms` solo)** at **0% Metal GPU**.
- **Zero-GIL Metal GPU GMR + Offloaded Parallel BLAS Mesh**: Runs `vit_large` in selective FP16-Mixed (`891 MB` vs. `1,873 MB` FP32, `0.18 mm` mean error) plus 4-thread parallel BLAS mesh evaluation, exact head-local neck/eye LBS (`0.005 mm` max error), and `int16` packing inside a dedicated POSIX shared-memory child process — dropping main-process mesh work to **`0.00 ms`**.
- **8.9× Faster End-to-End & 9.1× Less CPU**: Sustains **`124.1 FPS` concurrent tracking + `16.5 Hz` full 3D mesh regression** on an Apple M1 Max (`89%` total CPU across all processes vs. `816%` on CPU XNNPACK), with automatic fallback to LiteRT GPU and CPU on Linux/Windows/Intel Macs.
- **Artifact-Free Dual WebGL2 Studio**: Dedicated additive wet corneal catchlight pass (`eye_exteriors`), hardware backface culling, translucent AR depth pre-pass (zero bleed-through), and half-size `int16` binary WebSocket streaming (`-50%` mesh bandwidth).

---

## Benchmarks & Methodology

> **Test rig**: Apple M1 Max (10-core CPU, 24-core GPU, 16-core ANE, 64 GB unified memory), macOS 26.2, Python 3.12.11.
> **Protocol**: 12 warmup frames + 120 timed steady-state frames on bundled `video/set_01/clip_01.mp4` with **concurrent uncapped async GMR** (`python -m head_tracker.benchmark`). Live UI sample playback is intentionally paced to 30 FPS and FaceTime/browser webcams run at 30 FPS, leaving huge headroom for smooth UI rendering and background apps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/studio/bench_latency_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/studio/bench_latency_light.svg">
  <img alt="GNM Head-Tracking Studio Latency and Throughput Benchmarks" src="assets/studio/bench_latency_light.svg" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/studio/bench_efficiency_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/studio/bench_efficiency_light.svg">
  <img alt="Apple Silicon Engine Offload, CPU Savings and Numerical Fidelity" src="assets/studio/bench_efficiency_light.svg" width="100%">
</picture>

| Backend | E2E Pipeline FPS *(concurrent GMR)* | Concurrent GMR Rate | GLR p50 / p95 (ms) | GMR p50 / p95 (ms) | Main-Proc Mesh (ms) | Total CPU Load *(all procs)* | GLR Ops on ANE (`MLComputePlan`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LiteRT CPU (XNNPACK)** | `13.9 FPS` | `1.4 Hz` | `68.5 / 87.7` | `686.0 / 763.3` | `3.29 ms` | `816%` | `0 / 595` |
| **LiteRT Metal GPU** *(GLR FP16 + GMR FP32)* | `84.7 FPS` | `11.3 Hz` | `12.5 / 14.0` | `86.7 / 89.8` | `3.36 ms` | `212%` | `0 / 595` |
| **CoreML Pure ANE + Metal (Ours)** | **`124.1 FPS` (8.9×)** | **`16.5 Hz` (11.8×)** | **`7.1 / 8.0` (9.6×)** | **`54.4 / 57.6` (12.6×)** | **`0.00 ms`** | **`89%` (9.1× less)** | **`595 / 595` (100%)** |

Reproduce on your own hardware in one command:

```bash
python -m head_tracker.benchmark --backends cpu litert-gpu coreml --frames 120
```

---

## Quick Start (3 Commands)

Requires **Python 3.12+** (macOS Apple Silicon recommended; Linux/Windows/Intel Mac automatically fall back to LiteRT GPU or CPU — no LLVM, Mitsuba, JAX, or PyTorch required for the Studio).

```bash
git clone https://github.com/threecyborgs/GNM.git && cd GNM
python3.12 -m venv .venv && source .venv/bin/activate && pip install -e ".[studio]"
gnm-studio --open
```

*(Using `uv`? `uv venv --python 3.12 && uv pip install -e ".[studio]" && .venv/bin/gnm-studio --open`.)*

> **First launch note**: Automatically downloads ~1.85 GB of official Google GNM checkpoints and (on Apple Silicon) compiles CoreML `.mlpackage` caches (~900 MB) once into `~/.cache/gnm` (~30–60s cold start; subsequent launches take a few seconds). All camera processing is **100% local**.

See **[head_tracker/README.md](head_tracker/README.md)** for CLI flags (`--backend`, `--host`, `--port`), CoreML ANE graph rewrite details, Binary WebSocket v2 wire format, and security notes.

---

## Architecture

```mermaid
flowchart LR
  Input["Browser Webcam / Native Camera / Sample"] --> GLR
  subgraph P1["Zero-GIL Worker 1 (POSIX SHM + Pipe)"]
    GLR["GLR edge_xxs (Fused)<br/>100% Apple Neural Engine<br/>595/595 ops · 7.1 ms · 0% GPU"] --> Post["NumPy Post-Ops<br/>(<0.015 ms)"]
  end
  Post --> PnP["80-pt Warm-Start PnP<br/>(0.23 ms)"]
  subgraph P2["Zero-GIL Worker 2 (POSIX SHM + Pipe)"]
    GMR["GMR vit_large FP16-Mixed<br/>Apple Metal MPSGraph<br/>54.4 ms · 16.5 Hz"] --> Mesh["4-Thread BLAS + Neck/Eye LBS<br/>+ Int16 Quantize (0.00 ms main)"]
  end
  Input -. "Adaptive 2–15 Hz" .-> GMR
  PnP & Mesh --> WS["Coalescing Async WS v2<br/>Int16 Mesh (-50% bytes)"]
  WS --> UI["Dual WebGL2 Viewports<br/>Cornea Catchlights + 68 OpenXR"]
```

### Real-Time WebGL2 Visual Quality

Separating GNM v4's `eye_exteriors` cornea shell into an additive specular catchlight pass, enabling hardware backface culling + translucent AR depth pre-pass, and adding exact head-local neck LBS (`0.005 mm` max error) eliminates opaque eyes, mouth/teeth creases, and AR double-vision:

![Before and after mesh rendering comparison](assets/studio/mesh_quality_comparison.png)

---

## Star History

<a href="https://www.star-history.com/#threecyborgs/GNM&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=threecyborgs/GNM&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=threecyborgs/GNM&type=Date" />
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=threecyborgs/GNM&type=Date" width="720" />
  </picture>
</a>

---

## Upstream Google GNM Ecosystem

This repository is a fork of **[google/GNM](https://github.com/google/GNM)** (Apache 2.0) with all upstream `gnm/` packages intact and unmodified:

| Package | Description | Upstream Docs |
| :---: | :--- | :---: |
| **GNM Head-Tracking Studio** *(this fork)* | Real-time 3D head-tracking server, direct TFLite→CoreML Pure-ANE + Metal engine, WebGL2 dual-viewport studio, and reproducible benchmark suite. | [head_tracker/README.md](head_tracker/README.md) |
| **GNM Head** *(upstream)* | Parametric 3D statistical human head and face geometry model with articulated eyeballs, teeth, and tongue across NumPy, JAX, PyTorch, and TensorFlow. *Technical report*: [arXiv:2607.23687](https://arxiv.org/abs/2607.23687). | [gnm/shape/README.md](gnm/shape/README.md) |
| **GNM Prediction** *(upstream)* | Monocular RGB & video inference and optimization suite producing expressive 3D GNM Head meshes and OpenXR animations. | [gnm/prediction/README.md](gnm/prediction/README.md) |

<details>
<summary><strong>Full Upstream GNM Ecosystem Install (Mitsuba / JAX / PyTorch / LLVM)</strong></summary>

If you want to run upstream offline Mitsuba/JAX/PyTorch demos in `gnm/shape` and `gnm/prediction` (not needed for `gnm-studio`):

- **macOS**: `brew install llvm ffmpeg && export DRJIT_LIBLLVM_PATH="$(brew --prefix llvm)/lib/libLLVM.dylib"`
- **Linux**: `sudo apt-get install libllvm18 ffmpeg`
- **Windows**: `mamba install -n gnm -c conda-forge libllvm-c19 ffmpeg`
- **Install all extras**: `pip install -e ".[all]"`

</details>

## Citation

If you use GNM Head or GNM Prediction in your research or projects, please cite the upstream Google GNM technical report:

```bibtex
@article{ploumpis2026gnmhead,
  title={GNM Head: A Generative aNthropometric Model of the human head},
  author={Ploumpis, S. and Bednarik, J. and Zoss, G. and Guseinov, R. and Prasso, L. and Chandran, P. and Boyne, O. and Choutas, V. and Bolkart, T. and Wang, D. and Chai, M. and Qiu, D. and Winberg, S. and Rainer, G. and Bridgeman, L. and Helminger, L. and Collins, E. and Vicini, D. and Riviere, J. and Boetzel, Y. and Koumis, A. and Moschoglou, S. and Busch, J. and Herrera, C. and Still, J. and Ysebert, S. and Lincoln, P. and Escolano, S. O. and Rhemann, C. and Wood, E. and Beeler, T. and Zafeiriou, S.},
  year={2026},
  eprint={2607.23687},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2607.23687},
}
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
Upstream GNM models and libraries are copyright Google LLC (Apache 2.0); `head_tracker/` and benchmark tooling are copyright 2026 threecyborgs (Apache 2.0).
