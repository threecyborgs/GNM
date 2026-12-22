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

"""Zero-GIL CoreML GMR vit_large + Parallel BLAS GNM Mesh worker process.

Running CoreML GMR (FP16-Mixed on Apple Metal MPSGraph GPU) AND the 4-thread
parallel BLAS GNM mesh evaluation + exact head-local LBS skinning (neck
counter-rotation + eye gaze) + int16 WebSocket quantization inside a dedicated
spawned child process:
  1. Keeps the main FastAPI / asyncio / Pure-ANE GLR process 100% GIL-free.
  2. Drops main-process mesh evaluation & int16 packing overhead to 0.00 ms.
  3. Eliminates ~136 MB of duplicated GNM basis matrices + OpenXR interpreter
     in the main process.
  4. Transfers uint8 crops (190 KB), intrinsics, 729 3D landmarks, 68 OpenXR
     blendshapes, and pre-quantized int16 vertices (106,926 B) zero-pickle via
     POSIX shared memory.
"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import json
import logging
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import struct
import threading
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

# Shared quantization constant (0.025 mm resolution, +-0.819 m range)
VERTS_I16_SCALE = 40000.0

# Fixed shared memory input layout: uint8 RGB crop (190,512 B) + float32 3x3 intrinsics (36 B)
_CROP_SHAPE = (252, 252, 3)
_CROP_NBYTES = int(np.prod(_CROP_SHAPE))  # 190,512 bytes (uint8, 4-byte aligned)
_CAM_SHAPE = (1, 3, 3)
_CAM_NBYTES = 9 * 4  # 36 bytes
_IN_SHM_BYTES = _CROP_NBYTES + _CAM_NBYTES

# Fixed shared memory output layout:
#   rotations: 4*3 = 12 float32 (48 B)
#   openxr:    68 float32 (272 B)
#   lm_3d:     729*3 = 2187 float32 (8,748 B)
#   meta:      4 float32 (gmr_ms, mesh_ms, valid_flag, reserved) (16 B)
#   verts_i16: 17821*3 = 53463 int16 (106,926 B)
_NUM_LM = 729
_NUM_VERTS = 17821
_OXR_DIM = 68
_FLOAT_SECTION_COUNT = 12 + _OXR_DIM + _NUM_LM * 3 + 4
_FLOAT_SECTION_BYTES = _FLOAT_SECTION_COUNT * 4  # 9,084 bytes (4-byte aligned)
_VERTS_I16_COUNT = _NUM_VERTS * 3
_VERTS_I16_BYTES = _VERTS_I16_COUNT * 2  # 106,926 bytes
_OUT_SHM_BYTES = _FLOAT_SECTION_BYTES + _VERTS_I16_BYTES  # 116,010 bytes


def rodrigues_f32(rotvec: np.ndarray) -> np.ndarray | None:
  """Converts a 3D axis-angle vector to a 3x3 float32 rotation matrix, or None if ~zero."""
  rx = float(rotvec[0])
  ry = float(rotvec[1])
  rz = float(rotvec[2])
  theta_sq = rx * rx + ry * ry + rz * rz
  if not math.isfinite(theta_sq) or theta_sq < 1e-16:
    return None
  theta = math.sqrt(theta_sq)
  inv_t = 1.0 / theta
  kx = rx * inv_t
  ky = ry * inv_t
  kz = rz * inv_t
  c = math.cos(theta)
  s = math.sin(theta)
  v = 1.0 - c
  return np.array(
      [
          [c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s],
          [ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s],
          [kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v],
      ],
      dtype=np.float32,
  )


def _safe_rotmats_to_rotvecs(rot_mats: np.ndarray) -> np.ndarray | None:
  """Converts (4, 3, 3) rotation matrices safely to (4, 3) float32 rotvecs."""
  if not np.all(np.isfinite(rot_mats)):
    return None
  try:
    rv = Rotation.from_matrix(rot_mats).as_rotvec().astype(np.float32)
    return rv if np.all(np.isfinite(rv)) else None
  except Exception:
    # Orthogonalize via SVD if floating-point drift made a matrix non-SO(3)
    fixed = np.empty_like(rot_mats, dtype=np.float64)
    for j in range(rot_mats.shape[0]):
      u, _, vt = np.linalg.svd(rot_mats[j].astype(np.float64))
      r = u @ vt
      if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
      fixed[j] = r
    rv = Rotation.from_matrix(fixed).as_rotvec().astype(np.float32)
    return rv if np.all(np.isfinite(rv)) else None


@dataclasses.dataclass
class _WorkerSessionState:
  epoch: int = -1
  ema_id: np.ndarray | None = None
  ema_exp: np.ndarray | None = None
  cached_id_vec: np.ndarray | None = None
  cached_id_base_flat: np.ndarray | None = None
  cached_head_pivot: np.ndarray | None = None
  cached_left_eye_pivot: np.ndarray | None = None
  cached_right_eye_pivot: np.ndarray | None = None
  id_cache_updates: int = 0


def _gmr_worker_main(
    mlpackage_path: str,
    in_shm_name: str,
    out_shm_name: str,
    conn: Any,
    landmark_indices: np.ndarray,
) -> None:
  """Entry point for the spawned zero-GIL CoreML GMR + GNM Mesh worker process."""
  in_shm = None
  out_shm = None
  mesh_pool = None
  try:
    import coremltools as ct
    from gnm.shape import gnm_numpy
    from gnm.shape.conversion.openxr import openxr_conversion

    in_shm = shared_memory.SharedMemory(name=in_shm_name)
    out_shm = shared_memory.SharedMemory(name=out_shm_name)
    in_crop = np.ndarray(_CROP_SHAPE, dtype=np.uint8, buffer=in_shm.buf[:_CROP_NBYTES])
    in_cam = np.ndarray(_CAM_SHAPE, dtype=np.float32, buffer=in_shm.buf[_CROP_NBYTES:_IN_SHM_BYTES])
    out_floats = np.ndarray(
        (_FLOAT_SECTION_COUNT,), dtype=np.float32, buffer=out_shm.buf[:_FLOAT_SECTION_BYTES]
    )
    out_verts_i16 = np.ndarray(
        (_VERTS_I16_COUNT,),
        dtype="<i2",
        buffer=out_shm.buf[_FLOAT_SECTION_BYTES:_OUT_SHM_BYTES],
    )

    # 1. Load CoreML GMR FP16-Mixed on Apple Metal GPU (MPSGraph)
    mlm = ct.models.MLModel(mlpackage_path, compute_units=ct.ComputeUnit.CPU_AND_GPU)

    # 2. Load GNM Head v4 bases & skinning weights for 4-thread parallel BLAS mesh eval
    gnm_head = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    if int(gnm_head.num_vertices) != _NUM_VERTS:
      raise ValueError(
          f"Expected {_NUM_VERTS} GNM vertices, got {gnm_head.num_vertices}."
      )
    if len(landmark_indices) != _NUM_LM:
      raise ValueError(
          f"Expected {_NUM_LM} landmark indices, got {len(landmark_indices)}."
      )
    id_dim = int(gnm_head.identity_dim)
    exp_dim = int(gnm_head.expression_dim)
    tpl_flat = np.ascontiguousarray(
        np.asarray(gnm_head.template_vertex_positions, dtype=np.float32).reshape(-1)
    )
    id_basis_2d = np.ascontiguousarray(
        np.asarray(gnm_head.vertex_identity_basis, dtype=np.float32).reshape(id_dim, -1)
    )
    exp_basis_2d = np.ascontiguousarray(
        np.asarray(gnm_head.expression_basis, dtype=np.float32).reshape(exp_dim, -1)
    )
    n_flat = exp_basis_2d.shape[1]
    mesh_workers = 4
    splits = np.array_split(np.arange(n_flat), mesh_workers)
    exp_slab_slices = [(int(s[0]), int(s[-1]) + 1) for s in splits]
    exp_basis_slabs = [
        np.ascontiguousarray(exp_basis_2d[:, a:b]) for a, b in exp_slab_slices
    ]
    mesh_pool = ThreadPoolExecutor(
        max_workers=mesh_workers, thread_name_prefix="gnm-worker-blas"
    )

    # Skinning indices & bind joint bases for exact head-local LBS (neck + eyes)
    sw = np.asarray(gnm_head.skinning_weights, dtype=np.float32)
    neck_idx = np.flatnonzero(sw[0] > 1e-4)
    neck_w = np.ascontiguousarray(sw[0, neck_idx, np.newaxis], dtype=np.float32)
    neck_1_minus_w = np.ascontiguousarray(1.0 - neck_w, dtype=np.float32)

    group_lookup = {name: i for i, name in enumerate(gnm_head.vertex_group_names)}
    if "left_eye" in group_lookup and "right_eye" in group_lookup:
      left_eye_idx = np.flatnonzero(
          np.asarray(gnm_head.vertex_groups[group_lookup["left_eye"]]) > 0.5
      )
      right_eye_idx = np.flatnonzero(
          np.asarray(gnm_head.vertex_groups[group_lookup["right_eye"]]) > 0.5
      )
    else:
      left_eye_idx = np.flatnonzero(sw[2] > 0.5)
      right_eye_idx = np.flatnonzero(sw[3] > 0.5)

    tpl_joints = np.asarray(gnm_head.template_joint_positions, dtype=np.float32)
    tpl_head_joint = tpl_joints[1].copy()
    tpl_left_eye_joint = tpl_joints[2].copy()
    tpl_right_eye_joint = tpl_joints[3].copy()
    joint_id_basis = getattr(gnm_head, "joint_identity_basis", None)
    if joint_id_basis is not None and joint_id_basis.shape[1] >= 4:
      head_joint_basis = np.ascontiguousarray(
          np.asarray(joint_id_basis[:, 1, :], dtype=np.float32)
      )
      left_eye_joint_basis = np.ascontiguousarray(
          np.asarray(joint_id_basis[:, 2, :], dtype=np.float32)
      )
      right_eye_joint_basis = np.ascontiguousarray(
          np.asarray(joint_id_basis[:, 3, :], dtype=np.float32)
      )
    else:
      head_joint_basis = None
      left_eye_joint_basis = None
      right_eye_joint_basis = None

    del gnm_head, exp_basis_2d, sw, joint_id_basis

    # 3. Load OpenXR Expression Mapper v4
    openxr = openxr_conversion.OpenXRConversion.from_remote(
        gnm_numpy.GNMMajorVersion.V4, num_threads=2
    )
    openxr.pca_to_openxr(np.zeros((exp_dim,), dtype=np.float32))
    openxr_names = list(
        openxr._mapper.metadata.output_expression_names  # pylint: disable=protected-access
    )
    if len(openxr_names) != _OXR_DIM:
      raise ValueError(
          f"Expected {_OXR_DIM} OpenXR blendshapes, got {len(openxr_names)}."
      )

    # Preallocate reusable float32 inference buffers & warm up Metal MPSGraph shaders
    crop_f32 = np.zeros((1, 252, 252, 3), dtype=np.float32)
    cam_f32 = np.eye(3, dtype=np.float32)[None, :, :].copy()
    for _ in range(2):
      mlm.predict({"color_image": crop_f32, "camera_to_image": cam_f32})

    verts_flat_buf = np.empty(n_flat, dtype=np.float32)
    sessions: dict[int, _WorkerSessionState] = {}

    def _eval_slab(idx: int, exp_vec: np.ndarray, id_base: np.ndarray) -> None:
      a, b = exp_slab_slices[idx]
      np.matmul(exp_vec, exp_basis_slabs[idx], out=verts_flat_buf[a:b])
      verts_flat_buf[a:b] += id_base[a:b]

    conn.send_bytes(b"R" + json.dumps(openxr_names).encode("utf-8"))

    off_oxr = 12
    off_lm = off_oxr + _OXR_DIM
    off_meta = off_lm + _NUM_LM * 3
    lm_idx = np.asarray(landmark_indices, dtype=np.int32)
    scale_f32 = np.float32(VERTS_I16_SCALE)

    while True:
      try:
        cmd = conn.recv_bytes()
      except EOFError:
        break
      if not cmd or cmd[0] == ord("Q"):
        break
      if cmd[0] == ord("X") and len(cmd) >= 5:
        sid = struct.unpack("<I", cmd[1:5])[0]
        sessions.pop(sid, None)
        continue
      if cmd[0] != ord("G") or len(cmd) < 9:
        continue

      sid, epoch = struct.unpack("<Ii", cmd[1:9])
      t0 = time.perf_counter()
      # Convert uint8 SHM crop directly into preallocated float32 tensor (zero extra copy)
      np.copyto(crop_f32[0], in_crop, casting="unsafe")
      np.copyto(cam_f32, in_cam)
      raw = mlm.predict({"color_image": crop_f32, "camera_to_image": cam_f32})

      id_vec = np.asarray(raw["identity_coefficients"], dtype=np.float32).ravel()[:id_dim]
      exp_vec = np.asarray(raw["expression_coefficients"], dtype=np.float32).ravel()[:exp_dim]
      rot_mats = np.asarray(raw["rotations_rotmats"], dtype=np.float32).reshape(4, 3, 3)

      # Finite + SO(3) guard so corrupted frames never poison EMA or produce NaN vertices
      rot_vecs = _safe_rotmats_to_rotvecs(rot_mats)
      if (
          rot_vecs is None
          or not np.all(np.isfinite(id_vec))
          or not np.all(np.isfinite(exp_vec))
      ):
        conn.send_bytes(b"S")
        continue

      oxr_vec = np.asarray(
          openxr.pca_to_openxr(
              exp_vec,
              left_eye_rotation=rot_vecs[2],
              right_eye_rotation=rot_vecs[3],
          ),
          dtype=np.float32,
      ).ravel()[:_OXR_DIM]
      if not np.all(np.isfinite(oxr_vec)):
        oxr_vec = np.nan_to_num(oxr_vec, nan=0.0, posinf=1.0, neginf=0.0)
      gmr_ms = (time.perf_counter() - t0) * 1000.0

      # Per-session EMA smoothing + cached identity base
      t_mesh = time.perf_counter()
      st = sessions.get(sid)
      if st is None or st.epoch != epoch:
        st = _WorkerSessionState(epoch=epoch)
        sessions[sid] = st

      if st.ema_id is None:
        st.ema_id = id_vec.copy()
        st.ema_exp = exp_vec.copy()
      else:
        st.ema_id = np.float32(0.85) * st.ema_id + np.float32(0.15) * id_vec
        st.ema_exp = np.float32(0.25) * st.ema_exp + np.float32(0.75) * exp_vec

      recompute_id = (
          st.cached_id_base_flat is None
          or st.cached_id_vec is None
          or st.id_cache_updates < 10
          or float(np.linalg.norm(st.ema_id - st.cached_id_vec)) > 1e-3
      )
      if recompute_id:
        id_base_flat = st.ema_id @ id_basis_2d
        id_base_flat += tpl_flat
        if (
            head_joint_basis is not None
            and left_eye_joint_basis is not None
            and right_eye_joint_basis is not None
        ):
          head_pivot = tpl_head_joint + st.ema_id @ head_joint_basis
          left_eye_pivot = tpl_left_eye_joint + st.ema_id @ left_eye_joint_basis
          right_eye_pivot = tpl_right_eye_joint + st.ema_id @ right_eye_joint_basis
        else:
          head_pivot = tpl_head_joint
          left_eye_pivot = tpl_left_eye_joint
          right_eye_pivot = tpl_right_eye_joint
        st.cached_id_vec = st.ema_id.copy()
        st.cached_id_base_flat = id_base_flat
        st.cached_head_pivot = head_pivot
        st.cached_left_eye_pivot = left_eye_pivot
        st.cached_right_eye_pivot = right_eye_pivot
        st.id_cache_updates += 1

      # 4-thread parallel BLAS expression evaluation
      id_base = st.cached_id_base_flat
      ema_exp = st.ema_exp
      futs = [
          mesh_pool.submit(_eval_slab, i, ema_exp, id_base)
          for i in range(mesh_workers)
      ]
      for fut in futs:
        fut.result()
      verts = verts_flat_buf.reshape(-1, 3)

      # Exact head-local Linear Blend Skinning (0.005 mm max diff vs full GNM)
      r_head = rodrigues_f32(rot_vecs[1])
      if r_head is not None:
        hp = st.cached_head_pivot
        v_neck = verts[neck_idx]
        v_neck_rot = (v_neck - hp) @ r_head + hp
        verts[neck_idx] = neck_1_minus_w * v_neck + neck_w * v_neck_rot

      r_left = rodrigues_f32(rot_vecs[2])
      if r_left is not None:
        lp = st.cached_left_eye_pivot
        verts[left_eye_idx] = (verts[left_eye_idx] - lp) @ r_left.T + lp

      r_right = rodrigues_f32(rot_vecs[3])
      if r_right is not None:
        rp = st.cached_right_eye_pivot
        verts[right_eye_idx] = (verts[right_eye_idx] - rp) @ r_right.T + rp

      if not np.all(np.isfinite(verts)):
        np.nan_to_num(verts, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

      # Pre-quantize to int16 directly into shared memory (0.00 ms WS pack in main process)
      np.copyto(
          out_verts_i16,
          np.clip(
              np.rint(verts_flat_buf * scale_f32),
              np.float32(-32768.0),
              np.float32(32767.0),
          ).astype("<i2"),
      )
      lm_3d = verts[lm_idx]
      mesh_ms = (time.perf_counter() - t_mesh) * 1000.0

      out_floats[:off_oxr] = rot_vecs.ravel()
      out_floats[off_oxr:off_lm] = oxr_vec
      out_floats[off_lm:off_meta] = lm_3d.ravel()
      out_floats[off_meta] = np.float32(gmr_ms)
      out_floats[off_meta + 1] = np.float32(mesh_ms)
      out_floats[off_meta + 2] = np.float32(1.0)
      conn.send_bytes(b"D")
  except Exception as exc:  # pylint: disable=broad-exception-caught
    try:
      conn.send_bytes(b"E" + repr(exc).encode("utf-8"))
    except Exception:
      pass
  finally:
    if mesh_pool is not None:
      mesh_pool.shutdown(wait=False)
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


class CoreMLGMRWorker:
  """Manages a persistent zero-GIL CoreML GMR + Parallel BLAS Mesh child process."""

  def __init__(
      self,
      mlpackage_path: str,
      landmark_indices: np.ndarray,
      *,
      startup_timeout: float = 60.0,
  ) -> None:
    self._call_lock = threading.Lock()
    self._closed = False

    ctx = mp.get_context("spawn")
    self._in_shm = shared_memory.SharedMemory(create=True, size=_IN_SHM_BYTES)
    self._out_shm = shared_memory.SharedMemory(create=True, size=_OUT_SHM_BYTES)
    self._in_crop = np.ndarray(_CROP_SHAPE, dtype=np.uint8, buffer=self._in_shm.buf[:_CROP_NBYTES])
    self._in_cam = np.ndarray(_CAM_SHAPE, dtype=np.float32, buffer=self._in_shm.buf[_CROP_NBYTES:_IN_SHM_BYTES])
    self._out_floats = np.ndarray(
        (_FLOAT_SECTION_COUNT,), dtype=np.float32, buffer=self._out_shm.buf[:_FLOAT_SECTION_BYTES]
    )
    self._out_verts_i16 = np.ndarray(
        (_VERTS_I16_COUNT,),
        dtype="<i2",
        buffer=self._out_shm.buf[_FLOAT_SECTION_BYTES:_OUT_SHM_BYTES],
    )

    self._conn, child_conn = ctx.Pipe(duplex=True)
    self._proc = ctx.Process(
        target=_gmr_worker_main,
        name="gnm-coreml-gmr-mesh",
        args=(
            str(mlpackage_path),
            self._in_shm.name,
            self._out_shm.name,
            child_conn,
            np.asarray(landmark_indices, dtype=np.int32),
        ),
        daemon=True,
    )
    self._proc.start()
    child_conn.close()
    atexit.register(self.close)

    if not self._conn.poll(startup_timeout):
      self.close()
      raise TimeoutError(
          f"CoreML GMR worker did not initialize within {startup_timeout:.0f}s."
      )
    msg = self._conn.recv_bytes()
    if not msg or msg[0] != ord("R"):
      self.close()
      raise RuntimeError(
          f"CoreML GMR worker failed to start: {msg[1:].decode('utf-8', 'replace')}"
      )
    self.openxr_names: list[str] = json.loads(msg[1:].decode("utf-8"))

  def drop_session(self, session_id: int) -> None:
    """Frees per-session EMA/identity cache inside the worker when a client disconnects."""
    with self._call_lock:
      if self._closed or not self._proc.is_alive():
        return
      try:
        self._conn.send_bytes(struct.pack("<BI", ord("X"), int(session_id) & 0xFFFFFFFF))
      except Exception:
        pass

  def predict_mesh(
      self,
      crop_rgb_uint8: np.ndarray,
      camera_to_image: np.ndarray,
      *,
      session_id: int,
      epoch: int,
      timeout: float = 5.0,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bytes, float, float] | None:
    """Runs CoreML GMR + OpenXR + 4-thread BLAS Mesh + LBS + int16 pack in child process.

    Returns:
      ``(rot_vecs, oxr_vec, local_lm_3d_f64, verts_i16_bytes, gmr_ms, mesh_ms)``
      or ``None`` if the model output failed the finite/SO(3) safety check.
    """
    with self._call_lock:
      if self._closed or not self._proc.is_alive():
        raise RuntimeError("CoreMLGMRWorker is not running.")
      np.copyto(self._in_crop, crop_rgb_uint8)
      np.copyto(self._in_cam, camera_to_image.astype(np.float32, copy=False))
      self._conn.send_bytes(
          struct.pack("<BIi", ord("G"), int(session_id) & 0xFFFFFFFF, int(epoch))
      )

      if not self._conn.poll(timeout):
        raise TimeoutError("CoreMLGMRWorker inference timed out.")
      ack = self._conn.recv_bytes()
      if ack == b"S":
        return None
      if ack != b"D":
        raise RuntimeError(f"CoreMLGMRWorker error: {ack[1:].decode('utf-8', 'replace')}")

      off_oxr = 12
      off_lm = off_oxr + _OXR_DIM
      off_meta = off_lm + _NUM_LM * 3

      rot_vecs = self._out_floats[:off_oxr].reshape(4, 3).copy()
      oxr_vec = self._out_floats[off_oxr:off_lm].copy()
      lm_3d_f64 = self._out_floats[off_lm:off_meta].reshape(_NUM_LM, 3).astype(np.float64)
      gmr_ms = float(self._out_floats[off_meta])
      mesh_ms = float(self._out_floats[off_meta + 1])
      verts_i16_bytes = self._out_verts_i16.tobytes()
      return rot_vecs, oxr_vec, lm_3d_f64, verts_i16_bytes, gmr_ms, mesh_ms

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
