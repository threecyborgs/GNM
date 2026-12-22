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

"""Zero-GIL 100% Pure Apple Neural Engine CoreML GLR worker process.

Runs the entire GLR edge_xxs model (448x448 MobileNet CNN + 4D spatial pool +
Transformer tail) as a single fused CoreML MLProgram on ``ComputeUnit.CPU_AND_NE``
(595/595 compute ops on ANE, 0 on CPU, 0% Metal GPU), followed by NumPy
coordinate/variance post-processing (<0.015 ms). Executing CoreML inside a
dedicated spawned child process with POSIX shared memory + kernel pipe keeps
the main FastAPI / asyncio process 100% GIL-free.
"""

from __future__ import annotations

import atexit
import logging
import multiprocessing as mp
from multiprocessing import shared_memory
import threading
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_IMG_SHAPE = (448, 448, 3)
_IMG_NBYTES = int(np.prod(_IMG_SHAPE))  # 602,112 bytes (uint8)

# Output layout: coords[729*2=1458] + vars[729] + meta[1] = 2188 float32 (8,752 bytes)
_NUM_LM = 729
_OUT_FLOATS = _NUM_LM * 2 + _NUM_LM + 1
_OUT_SHM_BYTES = _OUT_FLOATS * 4

# TFLite post-processing constants from GLR edge_xxs ops #565-576
_BOUNDARY_CLAMP = np.float32(1.9999998807907104)
_HALF_PIXEL_SPAN = np.float32(0.5 * 447.0)  # 223.5
_VAR_SCALE = np.float32(50176.0)  # 224.0^2


def _postprocess_glr_outputs(
    raw_xy: np.ndarray, log_var: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """NumPy equivalent of GLR edge_xxs ops #565-576 (<0.015 ms).

  Applies the exact inverse-boundary contraction and pixel rescaling from the
  TFLite graph, plus a defensive ``[-20, 12]`` clamp on ``log_var`` before
  ``exp()`` to prevent FP16 outlier overflow.
  """
  xy = np.asarray(raw_xy, dtype=np.float32).reshape(_NUM_LM, 2)
  lv = np.asarray(log_var, dtype=np.float32).reshape(_NUM_LM)
  abs_xy = np.abs(xy)
  out_xy = np.where(
      abs_xy <= np.float32(1.0),
      xy,
      np.sign(xy) / (np.float32(2.0) - np.minimum(abs_xy, _BOUNDARY_CLAMP)),
  )
  coords = (out_xy + np.float32(1.0)) * _HALF_PIXEL_SPAN
  variances = np.exp(np.clip(lv, np.float32(-20.0), np.float32(12.0))) * _VAR_SCALE
  return coords, variances


def _glr_worker_main(
    fused_mlpackage_path: str,
    in_shm_name: str,
    out_shm_name: str,
    conn: Any,
) -> None:
  """Entry point for the spawned zero-GIL Pure-ANE GLR worker process."""
  in_shm = None
  out_shm = None
  try:
    import coremltools as ct

    in_shm = shared_memory.SharedMemory(name=in_shm_name)
    out_shm = shared_memory.SharedMemory(name=out_shm_name)
    in_img = np.ndarray(_IMG_SHAPE, dtype=np.uint8, buffer=in_shm.buf[:_IMG_NBYTES])
    out_arr = np.ndarray((_OUT_FLOATS,), dtype=np.float32, buffer=out_shm.buf[:_OUT_SHM_BYTES])

    ane_model = ct.models.MLModel(
        fused_mlpackage_path, compute_units=ct.ComputeUnit.CPU_AND_NE
    )

    nchw_f16 = np.empty((1, 3, 448, 448), dtype=np.float16)
    nchw_f16.fill(0)
    # Warm up ANE execution graph once before signaling ready
    for _ in range(3):
      ane_model.predict({"image_nchw": nchw_f16})

    conn.send_bytes(b"R")

    off_vars = _NUM_LM * 2
    off_meta = off_vars + _NUM_LM

    while True:
      try:
        cmd = conn.recv_bytes()
      except EOFError:
        break
      if cmd == b"Q":
        break

      t0 = time.perf_counter()
      # Direct transpose + float16 cast straight from POSIX shared memory
      np.copyto(nchw_f16[0], in_img.transpose(2, 0, 1), casting="unsafe")
      out = ane_model.predict({"image_nchw": nchw_f16})
      coords, variances = _postprocess_glr_outputs(out["raw_xy"], out["log_var"])
      dt_ms = (time.perf_counter() - t0) * 1000.0

      out_arr[:off_vars] = coords.ravel()
      out_arr[off_vars:off_meta] = variances
      out_arr[off_meta] = np.float32(dt_ms)
      conn.send_bytes(b"D")
  except Exception as exc:  # pylint: disable=broad-exception-caught
    try:
      conn.send_bytes(b"E" + repr(exc).encode("utf-8"))
    except Exception:
      pass
  finally:
    try:
      conn.close()
    except Exception:
      pass
    if in_shm is not None:
      try:
        in_shm.close()
      except Exception:
        pass
    if out_shm is not None:
      try:
        out_shm.close()
      except Exception:
        pass


class CoreMLGLRWorker:
  """Manages a persistent zero-GIL 100% Pure-ANE CoreML GLR child process."""

  def __init__(
      self,
      fused_mlpackage_path: str,
      *,
      startup_timeout: float = 45.0,
  ) -> None:
    self._call_lock = threading.Lock()
    self._closed = False
    self.last_worker_ms: float = 0.0

    ctx = mp.get_context("spawn")
    self._in_shm = shared_memory.SharedMemory(create=True, size=_IMG_NBYTES)
    self._out_shm = shared_memory.SharedMemory(create=True, size=_OUT_SHM_BYTES)
    self._in_img = np.ndarray(_IMG_SHAPE, dtype=np.uint8, buffer=self._in_shm.buf[:_IMG_NBYTES])
    self._out_arr = np.ndarray((_OUT_FLOATS,), dtype=np.float32, buffer=self._out_shm.buf[:_OUT_SHM_BYTES])

    self._conn, child_conn = ctx.Pipe(duplex=True)
    self._proc = ctx.Process(
        target=_glr_worker_main,
        name="gnm-coreml-glr-ane",
        args=(
            str(fused_mlpackage_path),
            self._in_shm.name,
            self._out_shm.name,
            child_conn,
        ),
        daemon=True,
    )
    self._proc.start()
    child_conn.close()
    atexit.register(self.close)

    if not self._conn.poll(startup_timeout):
      self.close()
      raise TimeoutError(
          f"CoreML GLR worker did not initialize within {startup_timeout:.0f}s."
      )
    msg = self._conn.recv_bytes()
    if msg != b"R":
      self.close()
      raise RuntimeError(
          f"CoreML GLR worker failed to start: {msg[1:].decode('utf-8', 'replace')}"
      )

  @property
  def input_buffer(self) -> np.ndarray:
    """Direct shared-memory (448, 448, 3) uint8 destination buffer for cv2.warpAffine."""
    return self._in_img

  def _run_rpc(self, timeout: float) -> tuple[np.ndarray, np.ndarray]:
    if self._closed or not self._proc.is_alive():
      raise RuntimeError("CoreMLGLRWorker is not running.")
    self._conn.send_bytes(b"G")
    if not self._conn.poll(timeout):
      raise TimeoutError("CoreMLGLRWorker inference timed out.")
    ack = self._conn.recv_bytes()
    if ack != b"D":
      raise RuntimeError(f"CoreMLGLRWorker error: {ack[1:].decode('utf-8', 'replace')}")
    off_vars = _NUM_LM * 2
    off_meta = off_vars + _NUM_LM
    coords = self._out_arr[:off_vars].reshape(_NUM_LM, 2).copy()
    variances = self._out_arr[off_vars:off_meta].reshape(_NUM_LM, 1).copy()
    self.last_worker_ms = float(self._out_arr[off_meta])
    return coords, variances

  def predict_inplace(self, timeout: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Runs GLR on data already written into ``self.input_buffer`` (zero extra copy)."""
    with self._call_lock:
      return self._run_rpc(timeout)

  def predict_hwc_uint8(
      self, img_hwc: np.ndarray, timeout: float = 5.0
  ) -> tuple[np.ndarray, np.ndarray]:
    """Copies ``(448, 448, 3)`` uint8 image into shared memory and runs GLR."""
    with self._call_lock:
      np.copyto(self._in_img, img_hwc)
      return self._run_rpc(timeout)

  def close(self) -> None:
    if self._closed:
      return
    self._closed = True
    try:
      atexit.unregister(self.close)
    except Exception:
      pass
    try:
      self._conn.send_bytes(b"Q")
    except Exception:
      pass
    try:
      self._conn.close()
    except Exception:
      pass
    if getattr(self, "_proc", None) is not None and self._proc.is_alive():
      self._proc.join(timeout=3.0)
      if self._proc.is_alive():
        self._proc.terminate()
        self._proc.join(timeout=1.0)
    for shm_attr in ("_in_shm", "_out_shm"):
      shm = getattr(self, shm_attr, None)
      if shm is not None:
        try:
          shm.close()
        except Exception:
          pass
        try:
          shm.unlink()
        except Exception:
          pass
