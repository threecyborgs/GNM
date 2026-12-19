# GNM Head-Tracking Studio

Interactive real-time 3D head-tracking application powered by **GNM Head v4**, **GLR** (729-point dense 2D facial & intraoral landmarks), **GMR** (3D GNM Head identity/expression/pose regression), and the **OpenXR Expression Mapper** (68 blendshapes).

## Launch

From the repository root (`/Users/seanlavery/orca/GNM`):

```bash
.venv/bin/python -m head_tracker.run --port 8765
```

Then open [http://127.0.0.1:8765](http://127.0.0.1:8765) in your browser.

## Features

- **Apple Metal GPU Acceleration**: Runs GLR `edge_xxs` and GMR `vit_large` on LiteRT Apple Metal GPU (FP32) with automatic CPU fallback, paired with fast BLAS local mesh evaluation and 80-point warm-start PnP for 30–60 FPS tracking.
- **Flexible Video Sources**:
  - **Browser Webcam** with 1-frame pipelining (single-slot latest-frame server mailbox so the GPU stays saturated with zero queue buildup)
  - **Native Mac Camera** (`head_tracker/camera.py`): optional server-side OpenCV AVFoundation capture (`640×480 @ 30 FPS`) using a dedicated grabber thread for zero driver buffer lag (requires macOS Camera permission for your terminal; gracefully reports `native_cam_unavailable` if denied)
  - **4 Bundled Sample Videos** paced smoothly at 30 FPS real-time playback (auto-starts on load)
- **GMR Pacing Controls**: Configure background GMR 3D mesh/expression update rate in Hybrid mode (`10 Hz` Auto default, `5 Hz` Eco, or `0` Uncapped) via WebSocket (`{"action": "set_gmr_hz", "max_hz": ...}`) to balance responsiveness and GPU thermal headroom.
- **Zero-JSON-Overhead v2 Binary WebSocket Protocol**: Streams a 16-byte little-endian `<IIII` header (`[json_len, landmarks_len, verts_len, jpeg_len]`) followed by UTF-8 telemetry JSON, contiguous `float32` 729×3 landmarks (`8,748` bytes), `float32` 17,821×3 mesh vertices (`213,852` bytes on mesh update), and optional JPEG frame bytes.
- **Dual WebGL2 3D Viewports**:
  - Camera-aligned **3D AR Mesh Overlay** registered onto the face using pinhole intrinsics
  - Interactive **3D GNM Head Studio** viewport (orbit, zoom, anatomical / clay / wireframe shading)
- **6-DoF Pose & OpenXR Telemetry**: Pitch / Yaw / Roll, 3D XYZ position (cm), eye gaze angles, accelerator badge, per-stage latency (`GLR`, `GMR`, `Mesh` ms), tracking confidence, and live OpenXR blendshape bars.
