# Copyright 2026 threecyborgs
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""FastAPI + WebSocket server for the interactive GNM Head-Tracking Studio."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import struct
import time
from typing import Any
from urllib.parse import urlparse

import cv2
from fastapi import FastAPI
from fastapi import Response
from fastapi import WebSocket
from fastapi import WebSocketDisconnect
from fastapi.responses import FileResponse
import numpy as np

from head_tracker.camera import CameraUnavailableError
from head_tracker.camera import NativeCamera
from head_tracker.gmr_worker import VERTS_I16_SCALE
from head_tracker.tracker import GNMHeadTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("head_tracker.server")

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_TARGET_FPS = 30.0
SAMPLE_JPEG_QUALITY = 85
NATIVE_CAM_JPEG_QUALITY = 76
_MAX_WS_FRAME_BYTES = 4 * 1024 * 1024
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}

_tracker: GNMHeadTracker | None = None


def _is_allowed_ws_origin(
    origin: str | None, host_header: str | None
) -> bool:
  """Prevents Cross-Site WebSocket Hijacking (CSWSH) from arbitrary browser origins.

  Non-browser clients omit ``Origin`` (allowed). Browser connections must match
  either a loopback origin on the same port or the server's ``Host`` header.
  """
  if not origin:
    return True
  parsed = urlparse(origin)
  if parsed.scheme not in ("http", "https") or not parsed.hostname:
    return False
  origin_host = parsed.hostname.lower()
  origin_port = parsed.port or (443 if parsed.scheme == "https" else 80)

  expected_host = ""
  expected_port: int | None = None
  if host_header:
    hp = urlparse(f"http://{host_header}")
    expected_host = (hp.hostname or "").lower()
    expected_port = hp.port or (443 if parsed.scheme == "https" else 80)

  if expected_port is not None and origin_port != expected_port:
    return False
  if origin_host in _LOOPBACK_HOSTS and (not expected_host or expected_host in _LOOPBACK_HOSTS):
    return True
  return bool(expected_host) and origin_host == expected_host


def _native_cam_allowed() -> bool:
  """Disables server-side native camera when bound non-loopback unless explicitly allowed."""
  bind_host = os.environ.get("GNM_BIND_HOST", "127.0.0.1").strip().lower()
  if bind_host in _LOOPBACK_HOSTS:
    return True
  return os.environ.get("GNM_ALLOW_REMOTE_CAM", "0") == "1"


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
  if _tracker is not None:
    _tracker.close()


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


@app.get("/api/mesh/cornea")
async def mesh_cornea() -> Response:
  data = get_tracker().cornea_triangles.astype("<u4", copy=False).tobytes()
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
    vertices: np.ndarray | bytes | None = None,
    jpeg_bytes: bytes | None = None,
    *,
    verts_fmt: str = "f32",
) -> bytes:
  """Packs v2 binary WebSocket packet (supports pre-quantized int16 or float32 vertices).

  Header (16 bytes, little-endian ``<IIII``):
    ``[uint32 json_len][uint32 landmarks_len][uint32 verts_len][uint32 jpeg_len]``
  Payload:
    ``json_bytes + landmarks_bytes + verts_bytes + img_bytes``
  """
  if vertices is not None:
    if isinstance(vertices, (bytes, bytearray)):
      if verts_fmt == "i16":
        verts_bytes = bytes(vertices)
        meta["verts_fmt"] = "i16"
        meta["verts_scale"] = VERTS_I16_SCALE
      else:
        deq = (
            np.frombuffer(vertices, dtype="<i2").astype("<f4")
            * np.float32(1.0 / VERTS_I16_SCALE)
        )
        verts_bytes = deq.tobytes()
        meta["verts_fmt"] = "f32"
    elif verts_fmt == "i16":
      safe_verts = np.nan_to_num(vertices, nan=0.0, posinf=0.0, neginf=0.0)
      verts_i16 = np.clip(
          np.rint(safe_verts * VERTS_I16_SCALE), -32768.0, 32767.0
      ).astype("<i2")
      verts_bytes = verts_i16.tobytes()
      meta["verts_fmt"] = "i16"
      meta["verts_scale"] = VERTS_I16_SCALE
    else:
      safe_verts = np.nan_to_num(vertices, nan=0.0, posinf=0.0, neginf=0.0)
      verts_bytes = safe_verts.astype("<f4", copy=False).tobytes()
      meta["verts_fmt"] = "f32"
  else:
    verts_bytes = b""

  json_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
  # Space-pad JSON to a 4-byte boundary so typed array views are 4-byte aligned.
  pad = (-len(json_bytes)) % 4
  if pad:
    json_bytes += b" " * pad

  landmarks_bytes = (
      landmarks.astype("<f4", copy=False).tobytes()
      if landmarks is not None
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


def _encode_bgr_jpeg(frame_bgr: np.ndarray, quality: int) -> bytes:
  ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
  return buf.tobytes() if ok else b""


def _encode_rgb_jpeg(frame_rgb: np.ndarray, quality: int) -> bytes:
  bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
  return _encode_bgr_jpeg(bgr, quality)


def _decode_webcam_jpeg(raw_bytes: bytes) -> np.ndarray | None:
  arr = np.frombuffer(raw_bytes, dtype=np.uint8)
  bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
  if bgr is None:
    return None
  return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@app.websocket("/ws/track")
async def ws_track(websocket: WebSocket) -> None:
  """Bidirectional WebSocket supporting browser webcam, native camera, and sample videos."""
  if not _is_allowed_ws_origin(
      websocket.headers.get("origin"), websocket.headers.get("host")
  ):
    logger.warning(
        "Rejected cross-origin WebSocket connection (origin=%r, host=%r)",
        websocket.headers.get("origin"),
        websocket.headers.get("host"),
    )
    await websocket.close(code=1008)
    return
  await websocket.accept()
  tracker = get_tracker()
  session = tracker.create_session()
  mode = "hybrid"
  verts_fmt = "f32"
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

  # Coalescing async binary sender mailbox:
  # - Overlaps WebSocket network flush with next-frame Pure-ANE GLR.
  # - Never drops an unsent 3D mesh update (carries forward pending verts).
  # - Tracks coalesced webcam acks so browser `inFlightFrames` never stalls.
  pending_out_item: tuple[
      dict[str, Any], np.ndarray | None, np.ndarray | bytes | None, bytes | None, int | None
  ] | None = None
  pending_webcam_acks = 0
  out_packet_event = asyncio.Event()
  out_sender_stop = asyncio.Event()

  async def send_text(payload: str) -> None:
    async with ws_send_lock:
      await websocket.send_text(payload)

  async def send_bytes(payload: bytes) -> None:
    async with ws_send_lock:
      await websocket.send_bytes(payload)

  def enqueue_output(
      meta: dict[str, Any],
      landmarks: np.ndarray | None,
      verts_payload: np.ndarray | bytes | None,
      jpeg_bytes: bytes | None,
      mesh_ver: int | None,
  ) -> None:
    nonlocal pending_out_item, pending_webcam_acks
    if pending_out_item is not None:
      old_meta, _, old_verts, _, old_ver = pending_out_item
      if old_meta.get("source") == "webcam":
        pending_webcam_acks += 1
      # Preserve unsent mesh vertices if the newer frame has no mesh delta
      if verts_payload is None and old_verts is not None:
        verts_payload = old_verts
        mesh_ver = old_ver
        meta["has_mesh_update"] = True
        if old_ver is not None:
          meta["mesh_version"] = old_ver
    pending_out_item = (meta, landmarks, verts_payload, jpeg_bytes, mesh_ver)
    out_packet_event.set()

  async def run_out_sender() -> None:
    nonlocal pending_out_item, pending_webcam_acks, last_mesh_version
    try:
      while not out_sender_stop.is_set():
        await out_packet_event.wait()
        if out_sender_stop.is_set():
          break
        out_packet_event.clear()
        item = pending_out_item
        pending_out_item = None
        if item is None:
          continue
        meta, lm_f32, v_payload, jpeg_b, m_ver = item
        if meta.get("source") == "webcam":
          meta["acks"] = 1 + pending_webcam_acks
          pending_webcam_acks = 0
        pkt = _pack_ws_packet(meta, lm_f32, v_payload, jpeg_b, verts_fmt=verts_fmt)
        await send_bytes(pkt)
        if v_payload is not None and m_ver is not None:
          last_mesh_version = m_ver
    except (asyncio.CancelledError, WebSocketDisconnect):
      return
    except Exception:  # pylint: disable=broad-exception-caught
      logger.debug("Async WS sender stopped")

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
            frame_rgb = await asyncio.to_thread(_decode_webcam_jpeg, raw_bytes)
            if (
                frame_rgb is None
                or my_gen != webcam_generation
                or webcam_stop.is_set()
            ):
              continue
            async with session_exec_lock:
              if my_gen != webcam_generation or webcam_stop.is_set():
                continue
              result = await asyncio.to_thread(
                  session.process_frame,
                  frame_rgb,
                  mode=mode,
                  last_sent_mesh_version=last_mesh_version,
              )
            if (
                result is None
                or my_gen != webcam_generation
                or webcam_stop.is_set()
            ):
              continue
            meta, landmarks_f32, verts_payload = result
            m_ver = meta.get("mesh_version") if verts_payload is not None else None
            meta["source"] = "webcam"
            enqueue_output(meta, landmarks_f32, verts_payload, None, m_ver)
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
      frames, jpegs = await asyncio.to_thread(
          tracker.get_sample_video_with_jpegs, sample_id, SAMPLE_JPEG_QUALITY
      )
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
        jpeg = jpegs[frame_idx]
        idx = (idx + 1) % num_frames

        async with session_exec_lock:
          if stop_sample.is_set():
            break
          if frame_idx == 0 and last_mesh_version != -1:
            # Reset ROI cleanly at video loop boundary without wiping 3D identity
            session.reset_roi()

          meta, landmarks_f32, verts_payload = await asyncio.to_thread(
              session.process_frame,
              frame_rgb,
              mode=mode,
              last_sent_mesh_version=last_mesh_version,
          )

        if stop_sample.is_set():
          break
        m_ver = meta.get("mesh_version") if verts_payload is not None else None
        meta["source"] = "sample"
        meta["sample_id"] = sample_id
        meta["frame_idx"] = frame_idx + 1
        meta["num_frames"] = num_frames

        enqueue_output(meta, landmarks_f32, verts_payload, jpeg, m_ver)

        # Pace bundled sample playback to natural 30 FPS real-time speed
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
    nonlocal last_mesh_version, native_cam
    last_seq = -1
    consecutive_empty = 0
    try:
      while not stop_native_cam.is_set():
        frame_rgb, frame_bgr, seq = await asyncio.to_thread(
            cam.get_latest_frame_with_bgr, last_seq, 0.5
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

        # Overlap CPU JPEG encoding (from BGR directly, skipping RGB->BGR) with ANE GLR
        jpeg_task = asyncio.create_task(
            asyncio.to_thread(
                _encode_bgr_jpeg,
                frame_bgr if frame_bgr is not None else cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR),
                NATIVE_CAM_JPEG_QUALITY,
            )
        )
        async with session_exec_lock:
          if stop_native_cam.is_set():
            jpeg_task.cancel()
            break
          meta, landmarks_f32, verts_payload = await asyncio.to_thread(
              session.process_frame,
              frame_rgb,
              mode=mode,
              last_sent_mesh_version=last_mesh_version,
          )
        jpeg = await jpeg_task

        if stop_native_cam.is_set():
          break
        m_ver = meta.get("mesh_version") if verts_payload is not None else None
        meta["source"] = "native_cam"

        enqueue_output(meta, landmarks_f32, verts_payload, jpeg, m_ver)
        await asyncio.sleep(0)
    except asyncio.CancelledError:
      raise
    except WebSocketDisconnect:
      return
    except Exception:  # pylint: disable=broad-exception-caught
      logger.exception("Native camera loop error")
    finally:
      if native_cam is cam:
        native_cam = None
      await asyncio.to_thread(cam.stop)

  out_sender_task = asyncio.create_task(run_out_sender())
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
        if action == "set_capabilities":
          req_fmt = cmd.get("verts_fmt", "f32")
          if req_fmt in ("i16", "f32"):
            verts_fmt = req_fmt
            await send_text(
                json.dumps({"status": "capabilities_updated", "verts_fmt": verts_fmt})
            )
        elif action == "set_mode":
          new_mode = cmd.get("mode", "hybrid")
          if new_mode in ("hybrid", "fast", "gmr_sync"):
            mode = new_mode
            await send_text(
                json.dumps({"status": "mode_updated", "mode": mode})
            )
        elif action == "set_gmr_hz":
          try:
            raw_hz = cmd.get("max_hz", -1.0)
            max_hz = -1.0 if raw_hz == "auto" else float(raw_hz)
            if max_hz < 0.0:
              max_hz = -1.0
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
        elif action == "pause_stream":
          await stop_sample_loop()
          await stop_native_cam_loop()
          clear_webcam_pending()
          await send_text(json.dumps({"status": "stream_paused"}))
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
          if not _native_cam_allowed():
            await send_text(
                json.dumps({
                    "error": "native_cam_unavailable",
                    "message": (
                        "Server-side native camera is disabled on non-loopback hosts "
                        "(pass --allow-remote-cam to enable, or use browser webcam)."
                    ),
                })
            )
            continue
          try:
            device_index = int(cmd.get("device_index", 0))
          except (TypeError, ValueError):
            device_index = 0
          device_index = max(0, min(16, device_index))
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
        if len(raw_bytes) > _MAX_WS_FRAME_BYTES:
          await send_text(
              json.dumps({"error": "frame_too_large", "message": "Incoming frame exceeds 4 MB limit."})
          )
          continue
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
    out_sender_stop.set()
    out_packet_event.set()
    out_sender_task.cancel()
    try:
      await out_sender_task
    except asyncio.CancelledError:
      pass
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
