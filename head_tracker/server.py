"""FastAPI + WebSocket server for the interactive GNM Head-Tracking Studio."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import struct
import time
from typing import Any

import cv2
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi import Response
from fastapi import WebSocket
from fastapi import WebSocketDisconnect
from fastapi.responses import FileResponse
import numpy as np

from head_tracker.camera import CameraUnavailableError
from head_tracker.camera import NativeCamera
from head_tracker.tracker import GNMHeadTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("head_tracker.server")

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_TARGET_FPS = 30.0
SAMPLE_JPEG_QUALITY = 85
NATIVE_CAM_JPEG_QUALITY = 78

_tracker: GNMHeadTracker | None = None


def get_tracker() -> GNMHeadTracker:
  if _tracker is None:
    raise RuntimeError("GNMHeadTracker is not initialized yet.")
  return _tracker


@asynccontextmanager
async def lifespan(_app: FastAPI):
  global _tracker
  logger.info("Initializing GNMHeadTracker (models load from ~/.cache/gnm)...")
  _tracker = await asyncio.to_thread(GNMHeadTracker)
  logger.info(
      "GNMHeadTracker ready! (accelerator=%s)",
      getattr(_tracker, "accelerator", "unknown"),
  )
  yield
  logger.info("Shutting down GNMHeadTracker server.")


app = FastAPI(title="GNM Head-Tracking Studio", lifespan=lifespan)


@app.get("/")
async def index() -> FileResponse:
  return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, Any]:
  return {
      "status": "ok",
      "ready": _tracker is not None,
      "accelerator": getattr(_tracker, "accelerator", None),
  }


@app.get("/api/topology")
async def topology() -> dict[str, Any]:
  return get_tracker().get_topology_payload()


@app.get("/api/mesh/triangles")
async def mesh_triangles() -> Response:
  data = get_tracker().triangles.astype("<u4", copy=False).tobytes()
  return Response(content=data, media_type="application/octet-stream")


@app.get("/api/mesh/colors")
async def mesh_colors() -> Response:
  data = get_tracker().vertex_colors.astype("<f4", copy=False).tobytes()
  return Response(content=data, media_type="application/octet-stream")


@app.get("/api/mesh/template")
async def mesh_template() -> Response:
  data = get_tracker().template_vertices.astype("<f4", copy=False).tobytes()
  return Response(content=data, media_type="application/octet-stream")


def _pack_ws_packet(
    meta: dict[str, Any],
    landmarks: np.ndarray | None = None,
    vertices: np.ndarray | None = None,
    jpeg_bytes: bytes | None = None,
) -> bytes:
  """Packs v2 binary WebSocket packet.

  Header (16 bytes, little-endian ``<IIII``):
    ``[uint32 json_len][uint32 landmarks_len][uint32 verts_len][uint32 jpeg_len]``
  Payload:
    ``json_bytes + landmarks_bytes + verts_bytes + img_bytes``
  """
  json_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
  # Space-pad JSON to a 4-byte boundary so Float32Array views are 4-byte aligned.
  pad = (-len(json_bytes)) % 4
  if pad:
    json_bytes += b" " * pad

  landmarks_bytes = (
      landmarks.astype("<f4", copy=False).tobytes()
      if landmarks is not None
      else b""
  )
  verts_bytes = (
      vertices.astype("<f4", copy=False).tobytes()
      if vertices is not None
      else b""
  )
  img_bytes = jpeg_bytes if jpeg_bytes is not None else b""
  header = struct.pack(
      "<IIII",
      len(json_bytes),
      len(landmarks_bytes),
      len(verts_bytes),
      len(img_bytes),
  )
  return header + json_bytes + landmarks_bytes + verts_bytes + img_bytes


def _encode_rgb_jpeg(frame_rgb: np.ndarray, quality: int) -> bytes:
  bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
  ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
  return buf.tobytes() if ok else b""


def _process_and_encode(
    session: Any,
    frame_rgb: np.ndarray,
    mode: str,
    last_sent_mesh_version: int,
    jpeg_quality: int,
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None, bytes]:
  meta, landmarks_f32, verts_f32 = session.process_frame(
      frame_rgb,
      mode=mode,
      last_sent_mesh_version=last_sent_mesh_version,
  )
  jpeg = _encode_rgb_jpeg(frame_rgb, jpeg_quality)
  return meta, landmarks_f32, verts_f32, jpeg


def _decode_and_process_webcam(
    session: Any,
    raw_bytes: bytes,
    mode: str,
    last_sent_mesh_version: int,
) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None] | None:
  arr = np.frombuffer(raw_bytes, dtype=np.uint8)
  bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
  if bgr is None:
    return None
  frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
  return session.process_frame(
      frame_rgb,
      mode=mode,
      last_sent_mesh_version=last_sent_mesh_version,
  )


@app.websocket("/ws/track")
async def ws_track(websocket: WebSocket) -> None:
  """Bidirectional WebSocket supporting browser webcam, native Mac cam, and sample videos."""
  await websocket.accept()
  tracker = get_tracker()
  session = tracker.create_session()
  mode = "hybrid"
  last_mesh_version = -1

  ws_send_lock = asyncio.Lock()
  session_exec_lock = asyncio.Lock()

  sample_task: asyncio.Task[None] | None = None
  stop_sample = asyncio.Event()

  native_cam_task: asyncio.Task[None] | None = None
  native_cam: NativeCamera | None = None
  stop_native_cam = asyncio.Event()

  # Single-slot latest-frame mailbox for pipelined browser webcam frames.
  webcam_latest_frame: bytes | None = None
  webcam_frame_event = asyncio.Event()
  webcam_stop = asyncio.Event()
  webcam_worker_busy = False
  webcam_generation = 0

  async def send_text(payload: str) -> None:
    async with ws_send_lock:
      await websocket.send_text(payload)

  async def send_bytes(payload: bytes) -> None:
    async with ws_send_lock:
      await websocket.send_bytes(payload)

  def clear_webcam_pending() -> None:
    nonlocal webcam_latest_frame, webcam_generation
    webcam_latest_frame = None
    webcam_generation += 1

  async def stop_sample_loop() -> None:
    nonlocal sample_task
    stop_sample.set()
    if sample_task is not None:
      sample_task.cancel()
      try:
        await sample_task
      except asyncio.CancelledError:
        pass
      sample_task = None
    stop_sample.clear()

  async def stop_native_cam_loop() -> None:
    nonlocal native_cam_task, native_cam
    stop_native_cam.set()
    if native_cam_task is not None:
      native_cam_task.cancel()
      try:
        await native_cam_task
      except asyncio.CancelledError:
        pass
      native_cam_task = None
    if native_cam is not None:
      cam_to_stop = native_cam
      native_cam = None
      await asyncio.to_thread(cam_to_stop.stop)
    stop_native_cam.clear()

  async def run_webcam_worker() -> None:
    nonlocal webcam_latest_frame, webcam_worker_busy, last_mesh_version
    try:
      while not webcam_stop.is_set():
        await webcam_frame_event.wait()
        if webcam_stop.is_set():
          break
        webcam_frame_event.clear()

        while not webcam_stop.is_set():
          raw_bytes = webcam_latest_frame
          if raw_bytes is None:
            break
          webcam_latest_frame = None
          my_gen = webcam_generation
          webcam_worker_busy = True
          try:
            async with session_exec_lock:
              if my_gen != webcam_generation or webcam_stop.is_set():
                continue
              result = await asyncio.to_thread(
                  _decode_and_process_webcam,
                  session,
                  raw_bytes,
                  mode,
                  last_mesh_version,
              )
            if (
                result is None
                or my_gen != webcam_generation
                or webcam_stop.is_set()
            ):
              continue
            meta, landmarks_f32, verts_f32 = result
            if verts_f32 is not None and "mesh_version" in meta:
              last_mesh_version = meta["mesh_version"]
            meta["source"] = "webcam"
            await send_bytes(
                _pack_ws_packet(meta, landmarks_f32, verts_f32, None)
            )
          except WebSocketDisconnect:
            return
          except asyncio.CancelledError:
            raise
          except Exception:  # pylint: disable=broad-exception-caught
            logger.exception("Webcam worker processing error")
          finally:
            webcam_worker_busy = False
    except asyncio.CancelledError:
      return

  async def run_sample_loop(sample_id: str) -> None:
    nonlocal last_mesh_version
    try:
      frames = await asyncio.to_thread(tracker.get_sample_video, sample_id)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      await send_text(json.dumps({"error": str(exc)}))
      return

    num_frames = len(frames)
    if num_frames == 0:
      await send_text(
          json.dumps({"error": f"Sample video {sample_id!r} contains no frames."})
      )
      return

    idx = 0
    target_interval = 1.0 / SAMPLE_TARGET_FPS
    try:
      while not stop_sample.is_set():
        t_start = time.perf_counter()
        frame_idx = idx
        frame_rgb = frames[frame_idx]
        idx = (idx + 1) % num_frames

        async with session_exec_lock:
          if stop_sample.is_set():
            break
          if frame_idx == 0 and last_mesh_version != -1:
            # Reset ROI cleanly at video loop boundary without wiping identity
            with session._state_lock:  # pylint: disable=protected-access
              session.state.roi = None
              session.state.sigma_baseline = None
              session.state.last_rvec = None
              session.state.last_tvec = None

          meta, landmarks_f32, verts_f32, jpeg = await asyncio.to_thread(
              _process_and_encode,
              session,
              frame_rgb,
              mode,
              last_mesh_version,
              SAMPLE_JPEG_QUALITY,
          )

        if stop_sample.is_set():
          break
        if verts_f32 is not None and "mesh_version" in meta:
          last_mesh_version = meta["mesh_version"]
        meta["source"] = "sample"
        meta["sample_id"] = sample_id
        meta["frame_idx"] = frame_idx + 1
        meta["num_frames"] = num_frames

        await send_bytes(
            _pack_ws_packet(meta, landmarks_f32, verts_f32, jpeg)
        )

        # Cap sample playback to ~30 FPS so Metal GPU plays at natural real-time speed
        remaining = target_interval - (time.perf_counter() - t_start)
        if remaining > 0.001:
          await asyncio.sleep(remaining)
        else:
          await asyncio.sleep(0)
    except asyncio.CancelledError:
      raise
    except WebSocketDisconnect:
      return
    except Exception:  # pylint: disable=broad-exception-caught
      logger.exception("Sample playback loop error")

  async def run_native_cam_loop(cam: NativeCamera) -> None:
    nonlocal last_mesh_version
    last_seq = -1
    consecutive_empty = 0
    try:
      while not stop_native_cam.is_set():
        frame_rgb, seq = await asyncio.to_thread(
            cam.get_latest_frame, last_seq, 0.5
        )
        if stop_native_cam.is_set():
          break
        if frame_rgb is None:
          consecutive_empty += 1
          if not cam.is_running or consecutive_empty >= 4:
            await send_text(
                json.dumps({
                    "error": "native_cam_unavailable",
                    "message": "Native camera stopped delivering frames.",
                })
            )
            return
          continue

        consecutive_empty = 0
        last_seq = seq

        async with session_exec_lock:
          if stop_native_cam.is_set():
            break
          meta, landmarks_f32, verts_f32, jpeg = await asyncio.to_thread(
              _process_and_encode,
              session,
              frame_rgb,
              mode,
              last_mesh_version,
              NATIVE_CAM_JPEG_QUALITY,
          )

        if stop_native_cam.is_set():
          break
        if verts_f32 is not None and "mesh_version" in meta:
          last_mesh_version = meta["mesh_version"]
        meta["source"] = "native_cam"

        await send_bytes(
            _pack_ws_packet(meta, landmarks_f32, verts_f32, jpeg)
        )
        await asyncio.sleep(0)
    except asyncio.CancelledError:
      raise
    except WebSocketDisconnect:
      return
    except Exception:  # pylint: disable=broad-exception-caught
      logger.exception("Native camera loop error")

  webcam_worker_task = asyncio.create_task(run_webcam_worker())

  try:
    while True:
      message = await websocket.receive()
      if message["type"] == "websocket.disconnect":
        break

      if message.get("text") is not None:
        try:
          cmd = json.loads(message["text"])
        except json.JSONDecodeError:
          await send_text(
              json.dumps({"error": "invalid_json", "message": "Malformed JSON command."})
          )
          continue

        action = cmd.get("action")
        if action == "set_mode":
          new_mode = cmd.get("mode", "hybrid")
          if new_mode in ("hybrid", "fast", "gmr_sync"):
            mode = new_mode
            await send_text(
                json.dumps({"status": "mode_updated", "mode": mode})
            )
        elif action == "set_gmr_hz":
          try:
            max_hz = max(0.0, float(cmd.get("max_hz", 10.0)))
          except (TypeError, ValueError):
            await send_text(
                json.dumps({
                    "error": "invalid_max_hz",
                    "message": f"Invalid max_hz value: {cmd.get('max_hz')!r}",
                })
            )
            continue
          session.set_max_gmr_hz(max_hz)
          await send_text(
              json.dumps({"status": "gmr_hz_updated", "max_hz": max_hz})
          )
        elif action == "reset":
          async with session_exec_lock:
            session.reset()
            last_mesh_version = -1
          await send_text(json.dumps({"status": "reset_ok"}))
        elif action == "start_sample":
          await stop_sample_loop()
          await stop_native_cam_loop()
          clear_webcam_pending()
          async with session_exec_lock:
            session.reset()
            last_mesh_version = -1
          sample_id = cmd.get("sample_id", "video/set_01/clip_01.mp4")
          sample_task = asyncio.create_task(run_sample_loop(sample_id))
        elif action == "stop_sample":
          await stop_sample_loop()
          async with session_exec_lock:
            session.reset()
            last_mesh_version = -1
          await send_text(json.dumps({"status": "sample_stopped"}))
        elif action == "start_native_cam":
          await stop_sample_loop()
          await stop_native_cam_loop()
          clear_webcam_pending()
          try:
            device_index = int(cmd.get("device_index", 0))
          except (TypeError, ValueError):
            device_index = 0
          cam = NativeCamera(
              device_index=device_index,
              width=640,
              height=480,
              fps=30,
          )
          native_cam = cam
          try:
            await asyncio.to_thread(cam.start, 2.0)
          except CameraUnavailableError as exc:
            await stop_native_cam_loop()
            await send_text(
                json.dumps({
                    "error": "native_cam_unavailable",
                    "message": str(exc),
                })
            )
          except Exception as exc:  # pylint: disable=broad-exception-caught
            await stop_native_cam_loop()
            await send_text(
                json.dumps({
                    "error": "native_cam_unavailable",
                    "message": f"Failed to start native camera: {exc}",
                })
            )
          else:
            async with session_exec_lock:
              session.reset()
              last_mesh_version = -1
            native_cam_task = asyncio.create_task(run_native_cam_loop(cam))
        elif action == "stop_native_cam":
          await stop_native_cam_loop()
          async with session_exec_lock:
            session.reset()
            last_mesh_version = -1
          await send_text(json.dumps({"status": "native_cam_stopped"}))
        continue

      raw_bytes = message.get("bytes")
      if raw_bytes:
        # Stop any active server-pushed stream when browser webcam frames arrive
        if sample_task is not None or native_cam_task is not None:
          await stop_sample_loop()
          await stop_native_cam_loop()
          async with session_exec_lock:
            session.reset()
            last_mesh_version = -1

        # Store in single-slot mailbox (overwriting any unprocessed stale frame)
        webcam_latest_frame = raw_bytes
        webcam_frame_event.set()
        if not webcam_worker_busy:
          # Yield once so an idle worker pops frame 1 before back-to-back frame 2 overwrites it
          await asyncio.sleep(0)
  except WebSocketDisconnect:
    pass
  except Exception:  # pylint: disable=broad-exception-caught
    logger.exception("WebSocket tracking session error")
  finally:
    webcam_stop.set()
    webcam_frame_event.set()
    webcam_worker_task.cancel()
    try:
      await webcam_worker_task
    except asyncio.CancelledError:
      pass
    await stop_sample_loop()
    await stop_native_cam_loop()
    session.close()


@app.get("/api/sample-frame/{sample_index}")
async def sample_frame(sample_index: int) -> Response:
  """Returns frame 0 of a sample video as JPEG (helpful for quick diagnostics)."""
  samples = get_tracker().get_topology_payload()["samples"]
  if not (0 <= sample_index < len(samples)):
    raise HTTPException(status_code=404, detail="Sample index out of range")
  frames = await asyncio.to_thread(
      get_tracker().get_sample_video, samples[sample_index]["id"]
  )
  jpeg = await asyncio.to_thread(_encode_rgb_jpeg, frames[0], 85)
  if not jpeg:
    raise HTTPException(status_code=500, detail="Failed to encode frame")
  return Response(content=jpeg, media_type="image/jpeg")
