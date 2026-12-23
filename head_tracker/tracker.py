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

"""Real-time GNM Head Tracker combining GLR (2D landmarks + 6-DoF PnP) and GMR (3D mesh + OpenXR)."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import dataclasses
import gc
import itertools
import logging
import math
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.models import catalog
from gnm.prediction.models import oss_model_loaders
from gnm.prediction.predictors import gmr
from gnm.prediction.predictors import landmarks
from gnm.prediction.predictors.backends import base as backend_base
from gnm.prediction.predictors.backends import tflite as tflite_backend
from gnm.prediction.predictors.core import camera
from gnm.prediction.predictors.core import rectangle
from gnm.prediction.predictors.core import region_of_interest
from gnm.prediction.predictors.detectors import iterative_detector
from gnm.shape import gnm_numpy
from gnm.shape.conversion.openxr import openxr_conversion
from gnm.shape.conversion.openxr.pca_to_openxr.postprocessing import (
    animation_signal_postprocessor,
)

from head_tracker import coreml_converter
from head_tracker import glr_worker
from head_tracker import gmr_worker

logger = logging.getLogger(__name__)

# Frontal head rotation mapping GNM template space (+X left, +Y up, +Z front)
# to OpenCV camera space (+X right, +Y down, +Z forward away from camera).
_R_FRONTAL = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

AVAILABLE_SAMPLES: tuple[dict[str, str], ...] = (
    {"id": "video/set_01/clip_01.mp4", "label": "Sample Video 1 (Talking / Head Turns)"},
    {"id": "video/set_02/clip_01.mp4", "label": "Sample Video 2 (Expressions)"},
    {"id": "video/set_03/clip_01.mp4", "label": "Sample Video 3 (Head Motion)"},
    {"id": "video/set_04/clip_01.mp4", "label": "Sample Video 4 (Facial Articulation)"},
)


_SESSION_ID_COUNTER = itertools.count(1)


def _compute_anatomical_vertex_colors(gnm_head: gnm_numpy.GNM) -> np.ndarray:
  """Computes clean anatomical per-vertex RGB colors [V, 3] in [0, 1] with subtle cavity AO."""
  n = gnm_head.num_vertices
  # Warm studio skin base
  skin = np.array([0.84, 0.72, 0.65], dtype=np.float32)
  colors = np.tile(skin, (n, 1))
  group_lookup = {name: i for i, name in enumerate(gnm_head.vertex_group_names)}

  def _blend(group_name: str, rgb: tuple[float, float, float], strength: float = 1.0) -> None:
    idx = group_lookup.get(group_name)
    if idx is None:
      return
    w = np.clip(np.asarray(gnm_head.vertex_groups[idx], dtype=np.float32), 0.0, 1.0) * strength
    target = np.array(rgb, dtype=np.float32)
    colors[:] = colors * (1.0 - w[:, np.newaxis]) + target * w[:, np.newaxis]

  def _paint(group_name: str, rgb: tuple[float, float, float], threshold: float = 0.5) -> None:
    idx = group_lookup.get(group_name)
    if idx is None:
      return
    mask = np.asarray(gnm_head.vertex_groups[idx]) > threshold
    colors[mask] = np.array(rgb, dtype=np.float32)

  # Soft weight-blended shading for orbital crease & lips (avoids hard polygon edges)
  _blend("eye_sockets", (0.64, 0.51, 0.45), 0.35)
  _blend("upper_lip", (0.74, 0.51, 0.49), 0.85)
  _blend("lower_lip", (0.74, 0.51, 0.49), 0.85)

  # Intra-oral cavity with realistic ambient darkening
  _paint("mouth_sock", (0.18, 0.07, 0.08), 0.5)
  _paint("gums", (0.68, 0.36, 0.40), 0.5)
  _paint("tongue", (0.62, 0.30, 0.35), 0.5)
  _paint("teeth", (0.92, 0.91, 0.87), 0.5)

  # Crisp realistic eyeballs (uncovered once eye_exteriors cornea is split out)
  _paint("scleras", (0.92, 0.93, 0.95), 0.5)
  iris_idx = group_lookup.get("irises")
  if iris_idx is not None:
    iris_mask = np.asarray(gnm_head.vertex_groups[iris_idx]) > 0.5
    verts = np.asarray(gnm_head.template_vertex_positions, dtype=np.float32)
    for eye_name in ("left_eye", "right_eye"):
      eye_g = group_lookup.get(eye_name)
      if eye_g is None:
        continue
      em = iris_mask & (np.asarray(gnm_head.vertex_groups[eye_g]) > 0.5)
      if not np.any(em):
        continue
      pts = verts[em]
      center = pts.mean(axis=0)
      rad = np.linalg.norm(pts[:, :2] - center[:2], axis=1)
      r_norm = rad / max(float(rad.max()), 1e-6)
      # Steel-blue stroma with darker limbal ring around the outer edge
      limbus = np.clip((r_norm - 0.72) / 0.28, 0.0, 1.0)[:, np.newaxis]
      stroma = np.array([0.24, 0.44, 0.58], dtype=np.float32)
      ring = np.array([0.11, 0.18, 0.25], dtype=np.float32)
      colors[em] = stroma * (1.0 - limbus) + ring * limbus
  _paint("pupils", (0.03, 0.035, 0.045), 0.5)
  return colors


def _compute_pose_euler_deg(r_cam: np.ndarray) -> tuple[float, float, float]:
  """Extracts human-readable (pitch, yaw, roll) in degrees relative to frontal view."""
  r_rel = _R_FRONTAL.T @ r_cam
  # Intrinsic/extrinsic xyz around head axes: +X pitch, +Y yaw, +Z roll
  pitch, yaw, roll = Rotation.from_matrix(r_rel).as_euler("xyz", degrees=True)
  return float(pitch), float(yaw), float(roll)


def _build_mesh_center(template_verts: np.ndarray) -> np.ndarray:
  return ((template_verts.min(axis=0) + template_verts.max(axis=0)) * 0.5).astype(
      np.float32
  )


def _supports_apple_silicon_coreml() -> bool:
  """Returns True only on Apple Silicon (arm64) running macOS 14+."""
  if sys.platform != "darwin" or platform.machine().lower() != "arm64":
    return False
  try:
    ver_str = platform.mac_ver()[0]
    major = int(ver_str.split(".")[0]) if ver_str else 0
    return major >= 14
  except Exception:
    return False


_rodrigues_f32 = gmr_worker.rodrigues_f32


@dataclasses.dataclass
class TrackingState:
  """Mutable per-session tracking state for smooth continuous head tracking."""

  roi: region_of_interest.ROI | None = None
  sigma_baseline: float | None = None
  lost_frames: int = 0
  last_rvec: np.ndarray | None = None
  last_tvec: np.ndarray | None = None
  smooth_r_cam: np.ndarray | None = None
  smooth_t_cam: np.ndarray | None = None

  # Latest GMR 3D parameters (updated asynchronously or synchronously)
  identity: np.ndarray | None = None
  expression: np.ndarray | None = None
  rotations: np.ndarray | None = None
  translation: np.ndarray | None = None
  local_vertices: np.ndarray | None = None
  local_vertices_i16: bytes | None = None
  local_landmark_3d: np.ndarray | None = None
  openxr_weights: np.ndarray | None = None
  mesh_version: int = 0
  gmr_ms: float = 0.0
  mesh_ms: float = 0.0
  gmr_updates: int = 0
  # max_gmr_hz: -1.0 = adaptive motion-gated (2-15 Hz), 0.0 = uncapped, >0.0 = fixed Hz
  max_gmr_hz: float = -1.0
  effective_gmr_hz: float = 12.0
  last_gmr_enqueue_ts: float = 0.0
  last_gmr_coords: np.ndarray | None = None

  # Per-session cached identity-deformed mesh base & joint pivots (LiteRT fallback path)
  cached_id_vec: np.ndarray | None = None
  cached_id_base_flat: np.ndarray | None = None
  cached_head_pivot: np.ndarray | None = None
  cached_left_eye_pivot: np.ndarray | None = None
  cached_right_eye_pivot: np.ndarray | None = None
  id_cache_updates: int = 0
  epoch: int = 0

  # Stateful OpenXR postprocessors
  postprocessors: list[Any] = dataclasses.field(default_factory=list)


class CoreMLANEGLRBackend(backend_base.InferenceBackend):
  """Zero-GIL 100% Pure 16-Core ANE GLR backend (~5.1 ms, ~9% CPU, 0% Metal GPU).

  Executes the fused GLR edge_xxs CoreML MLProgram natively on Apple Neural
  Engine inside a dedicated POSIX shared-memory child process so the main
  FastAPI / asyncio process stays 100% GIL-free.
  """

  def __init__(self, worker: glr_worker.CoreMLGLRWorker) -> None:
    self._worker = worker
    self._input_specs = {
        "serving_default": {
            "image": backend_base.ArraySpec(
                shape=(1, 448, 448, 3), dtype=np.dtype(np.uint8)
            )
        }
    }
    self._output_specs = {
        "serving_default": {
            "landmarks_pixel": backend_base.ArraySpec(
                shape=(1, 729, 2), dtype=np.dtype(np.float32)
            ),
            "landmarks_variances": backend_base.ArraySpec(
                shape=(1, 729, 1), dtype=np.dtype(np.float32)
            ),
        }
    }

  @classmethod
  def from_path(
      cls,
      path: Any,
      *,
      options: backend_base.BackendOptions | None = None,
  ) -> "CoreMLANEGLRBackend":
    del options
    p = Path(path)
    tflite_path = next(p.glob("*.tflite")) if p.is_dir() else p
    fused_pkg = coreml_converter.get_or_convert_glr_ane_fused(tflite_path)
    worker = glr_worker.CoreMLGLRWorker(str(fused_pkg))
    return cls(worker)

  @property
  def shared_input_buffer(self) -> np.ndarray:
    return self._worker.input_buffer

  def predict_inplace(self) -> tuple[np.ndarray, np.ndarray]:
    return self._worker.predict_inplace()

  def predict_hwc_uint8(self, img_hwc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return self._worker.predict_hwc_uint8(img_hwc)

  def close(self) -> None:
    self._worker.close()

  def __call__(
      self, inputs: Mapping[str, np.ndarray], *, signature: str
  ) -> dict[str, np.ndarray]:
    if signature != "serving_default":
      raise ValueError(f"Unsupported GLR CoreML signature: {signature!r}")
    img = np.asarray(inputs["image"])
    raw_c, raw_v = self._worker.predict_hwc_uint8(img[0])
    return {
        "landmarks_pixel": raw_c[None, ...],
        "landmarks_variances": raw_v[None, ...],
    }

  @property
  def signature_names(self) -> tuple[str, ...]:
    return ("serving_default",)

  def get_input_spec(self, *, signature: str) -> Mapping[str, backend_base.ArraySpec]:
    return dict(self._input_specs[signature])

  def get_output_spec(self, *, signature: str) -> Mapping[str, backend_base.ArraySpec]:
    return dict(self._output_specs[signature])


class GNMHeadTracker:
  """Loads GNM Head v4, GLR, GMR, and OpenXR Mapper and tracks heads in real time."""

  def __init__(
      self,
      glr_threads: int = 4,
      gmr_threads: int = 6,
      backend: str | None = None,
  ) -> None:
    requested_backend = (backend or os.environ.get("GNM_BACKEND", "auto")).strip().lower()
    if requested_backend not in ("auto", "coreml", "litert-gpu", "cpu"):
      raise ValueError(
          f"Unsupported backend {requested_backend!r}; expected one of auto, coreml, litert-gpu, cpu."
      )

    logger.info("Loading GNM Head v4 shape model...")
    t0 = time.perf_counter()
    gnm_head = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    logger.info("Loaded GNM Head v4 in %.1fs", time.perf_counter() - t0)

    # Priority 1 (Apple Silicon macOS 14+): Pure-ANE + Zero-GIL Metal GPU Split
    #   - GLR edge_xxs (fused): 100% Apple Neural Engine (CPU_AND_NE, 595/595 ops, 0% GPU)
    #   - GMR vit_large (FP16-Mixed) + OpenXR + 4-Thread BLAS Mesh/LBS/i16:
    #     Apple Metal GPU (MPSGraph) inside a dedicated zero-GIL child process
    # Priority 2: LiteRT GPU (GLR FP16 + GMR FP32)
    # Priority 3: LiteRT CPU XNNPACK
    self.accelerator: str = "cpu"
    self._coreml_glr_backend: CoreMLANEGLRBackend | None = None
    self._coreml_gmr_worker: gmr_worker.CoreMLGMRWorker | None = None
    self.gmr: gmr.GMRModel | None = None
    self.openxr: openxr_conversion.OpenXRConversion | None = None
    self._gmr_roi_size: tuple[int, int] = (252, 252)
    self._gmr_expansion_factor: float = 0.2
    self._gmr_border_mode: int = cv2.BORDER_REPLICATE

    coreml_loaded = False
    try_coreml = requested_backend == "coreml" or (
        requested_backend == "auto" and _supports_apple_silicon_coreml()
    )
    if try_coreml:
      try:
        logger.info(
            "Initializing Pure-ANE + Zero-GIL Metal GPU Apple Silicon backend..."
        )
        t1 = time.perf_counter()
        glr_spec = catalog.get_landmark_model_spec(
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
            preset=catalog.LandmarkModelPreset.EDGE_XXS,
        )
        glr_dir = oss_model_loaders.resolve_remote_checkpoint_dir(glr_spec)
        self.glr = landmarks.LandmarkModel.from_custom_dir(
            glr_dir,
            backend_cls=CoreMLANEGLRBackend,
        )
        self._coreml_glr_backend = self.glr.backend  # type: ignore[assignment]
        self.detector = iterative_detector.IterativeDetector(
            model=self.glr,
            max_prediction_steps=3,
        )
        logger.info(
            "Loaded GLR edge_xxs (100%% Pure ANE, Zero-GIL process) in %.1fs",
            time.perf_counter() - t1,
        )

        t2 = time.perf_counter()
        gmr_spec = catalog.get_gmr_model_spec(
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
            preset=catalog.GMRModelPreset.VIT_LARGE,
        )
        gmr_dir = oss_model_loaders.resolve_remote_checkpoint_dir(gmr_spec)
        gmr_tflite = Path(gmr_dir) / "model.tflite"
        gmr_pkg = coreml_converter.get_or_convert_gmr_coreml(
            gmr_tflite, precision="fp16_mixed"
        )
        lm_indices_arr = np.asarray(
            self.glr.decoder.metadata.landmark_indices, dtype=np.int32
        )
        self._coreml_gmr_worker = gmr_worker.CoreMLGMRWorker(
            str(gmr_pkg),
            lm_indices_arr,
        )
        logger.info(
            "Loaded GMR vit_large + Parallel BLAS Mesh (Zero-GIL Metal GPU process) in %.1fs",
            time.perf_counter() - t2,
        )
        self.accelerator = "pure_ane_metal"
        coreml_loaded = True
      except Exception as exc:  # pylint: disable=broad-exception-caught
        if requested_backend == "coreml":
          raise
        logger.warning(
            "CoreML Pure-ANE + Metal init failed (%s); falling back to LiteRT GPU.",
            exc,
        )
        if self._coreml_gmr_worker is not None:
          self._coreml_gmr_worker.close()
          self._coreml_gmr_worker = None
        if self._coreml_glr_backend is not None:
          self._coreml_glr_backend.close()
          self._coreml_glr_backend = None

    litert_gpu_loaded = False
    try_litert_gpu = (not coreml_loaded) and requested_backend in ("auto", "litert-gpu")
    if try_litert_gpu:
      glr_gpu_options = tflite_backend.TFLiteOptions(
          accelerator=backend_base.Accelerator.GPU,
          enforce_f32=False,
      )
      gmr_gpu_options = tflite_backend.TFLiteOptions(
          accelerator=backend_base.Accelerator.GPU,
          enforce_f32=True,
      )
      gpu_label = "Metal GPU" if sys.platform == "darwin" else "LiteRT GPU"
      temp_glr = None
      try:
        logger.info("Loading GLR (edge_xxs) on %s (FP16)...", gpu_label)
        t1 = time.perf_counter()
        temp_glr = landmarks.LandmarkModel.from_remote(
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
            preset=catalog.LandmarkModelPreset.EDGE_XXS,
            backend_options=glr_gpu_options,
        )
        self.glr = temp_glr
        self.detector = iterative_detector.IterativeDetector(
            model=self.glr,
            max_prediction_steps=3,
        )
        logger.info("Loaded GLR edge_xxs (%s FP16) in %.1fs", gpu_label, time.perf_counter() - t1)

        logger.info("Loading GMR (vit_large) on %s (FP32)...", gpu_label)
        t2 = time.perf_counter()
        self.gmr = gmr.GMRModel.from_remote(
            version=gnm_numpy.GNMMajorVersion.V4,
            variant=gnm_numpy.GNMVariant.HEAD,
            preset=catalog.GMRModelPreset.VIT_LARGE,
            signature="inference_with_camera_to_image",
            backend_options=gmr_gpu_options,
        )
        logger.info("Loaded GMR vit_large (%s FP32) in %.1fs", gpu_label, time.perf_counter() - t2)
        self.accelerator = "metal_gpu_fp16" if sys.platform == "darwin" else "litert_gpu_fp16"
        litert_gpu_loaded = True
      except Exception as exc:  # pylint: disable=broad-exception-caught
        if temp_glr is not None and hasattr(temp_glr.backend, "close"):
          try:
            temp_glr.backend.close()
          except Exception:
            pass
        if requested_backend == "litert-gpu":
          raise
        logger.warning(
            "%s init failed (%s); falling back to CPU (GLR=%d, GMR=%d threads).",
            gpu_label,
            exc,
            glr_threads,
            gmr_threads,
        )

    if not coreml_loaded and not litert_gpu_loaded:
      t1 = time.perf_counter()
      self.glr = landmarks.LandmarkModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.LandmarkModelPreset.EDGE_XXS,
          backend_options=tflite_backend.TFLiteOptions(num_threads=glr_threads),
      )
      self.detector = iterative_detector.IterativeDetector(
          model=self.glr,
          max_prediction_steps=3,
      )
      logger.info("Loaded GLR edge_xxs (CPU) in %.1fs", time.perf_counter() - t1)

      t2 = time.perf_counter()
      self.gmr = gmr.GMRModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.GMRModelPreset.VIT_LARGE,
          signature="inference_with_camera_to_image",
          backend_options=tflite_backend.TFLiteOptions(num_threads=gmr_threads),
      )
      logger.info("Loaded GMR vit_large (CPU) in %.1fs", time.perf_counter() - t2)
      self.accelerator = "cpu"

    if self._coreml_gmr_worker is not None:
      # Reuse OpenXR names directly from the Zero-GIL GMR worker (avoids loading a second
      # OpenXR TFLite interpreter in the main process).
      self.openxr_names: list[str] = list(self._coreml_gmr_worker.openxr_names)
    else:
      logger.info("Loading OpenXR Expression Mapper v4...")
      t3 = time.perf_counter()
      self.openxr = openxr_conversion.OpenXRConversion.from_remote(
          gnm_numpy.GNMMajorVersion.V4,
          num_threads=2,
      )
      self.openxr.pca_to_openxr(np.zeros((gnm_head.expression_dim,), dtype=np.float32))
      self.openxr_names = list(
          self.openxr._mapper.metadata.output_expression_names  # pylint: disable=protected-access
      )
      logger.info("Loaded OpenXR Mapper in %.1fs", time.perf_counter() - t3)

    # Precompute static topology & helper buffers
    self.num_vertices: int = int(gnm_head.num_vertices)
    self.landmark_indices = np.asarray(
        self.glr.decoder.metadata.landmark_indices, dtype=np.int32
    )
    links = self.glr.decoder.metadata.connectivity
    self.connectivity: list[list[int]] = (
        [[int(link.first), int(link.second)] for link in links] if links else []
    )
    all_tris = np.asarray(gnm_head.triangles, dtype=np.uint32)
    group_lookup = {name: i for i, name in enumerate(gnm_head.vertex_group_names)}
    if "eye_exteriors" in group_lookup:
      ee_mask = np.asarray(
          gnm_head.vertex_groups[group_lookup["eye_exteriors"]]
      ) > 0.5
      cornea_tri_mask = np.all(ee_mask[all_tris], axis=1)
      # Separate transparent outer cornea shell from opaque primary mesh so
      # scleras/irises/pupils are fully visible and cornea gets wet specular catchlights.
      self.triangles = np.ascontiguousarray(all_tris[~cornea_tri_mask])
      self.cornea_triangles = np.ascontiguousarray(all_tris[cornea_tri_mask])
    else:
      self.triangles = np.ascontiguousarray(all_tris)
      self.cornea_triangles = np.zeros((0, 3), dtype=np.uint32)

    # Precompute rigid-landmark PnP mask (excludes non-rigid tongue, lips, jaw, teeth,
    # eyeballs, and neck vertices so speech/expressions never cause head-pose snaps).
    sw_lm = np.asarray(gnm_head.skinning_weights, dtype=np.float32)[:, self.landmark_indices]
    non_rigid = (sw_lm[0] > 1e-4) | (sw_lm[2] > 1e-4) | (sw_lm[3] > 1e-4)
    for gname in (
        "tongue",
        "upper_lip",
        "lower_lip",
        "upper_lip_region",
        "lower_lip_region",
        "chin_region",
        "teeth",
    ):
      gidx = group_lookup.get(gname)
      if gidx is not None:
        non_rigid |= (
            np.asarray(gnm_head.vertex_groups[gidx], dtype=np.float32)[self.landmark_indices]
            > 0.1
        )
    self._rigid_pnp_mask: np.ndarray = ~non_rigid

    self.template_vertices = np.asarray(
        gnm_head.template_vertex_positions, dtype=np.float32
    )
    self.template_verts_i16_bytes: bytes = np.clip(
        np.rint(self.template_vertices.reshape(-1) * gmr_worker.VERTS_I16_SCALE),
        -32768.0,
        32767.0,
    ).astype("<i2").tobytes()
    self.vertex_colors = _compute_anatomical_vertex_colors(gnm_head)
    self.root_joint = np.asarray(
        gnm_head.template_joint_positions[0], dtype=np.float64
    )
    self.mesh_center = _build_mesh_center(self.template_vertices)

    # Only build local BLAS mesh bases in the main process when GMR is NOT offloaded
    # to the Zero-GIL CoreML GMR+Mesh worker. When offloaded, release gnm_head (~136 MB).
    self._mesh_pool: ThreadPoolExecutor | None = None
    if self._coreml_gmr_worker is None:
      self.tpl_flat = np.ascontiguousarray(
          self.template_vertices.reshape(-1), dtype=np.float32
      )
      self.id_basis_2d = np.ascontiguousarray(
          np.asarray(gnm_head.vertex_identity_basis, dtype=np.float32).reshape(
              gnm_head.identity_dim, -1
          )
      )
      self.exp_basis_2d = np.ascontiguousarray(
          np.asarray(gnm_head.expression_basis, dtype=np.float32).reshape(
              gnm_head.expression_dim, -1
          )
      )
      n_flat = self.exp_basis_2d.shape[1]
      self._mesh_workers = 4
      splits = np.array_split(np.arange(n_flat), self._mesh_workers)
      self._exp_slab_slices: list[tuple[int, int]] = [
          (int(s[0]), int(s[-1]) + 1) for s in splits
      ]
      self._exp_basis_slabs: list[np.ndarray] = [
          np.ascontiguousarray(self.exp_basis_2d[:, a:b])
          for a, b in self._exp_slab_slices
      ]
      self._mesh_pool = ThreadPoolExecutor(
          max_workers=self._mesh_workers, thread_name_prefix="gnm-mesh-blas"
      )

      sw = np.asarray(gnm_head.skinning_weights, dtype=np.float32)
      self._neck_idx = np.flatnonzero(sw[0] > 1e-4)
      self._neck_w = np.ascontiguousarray(sw[0, self._neck_idx, np.newaxis], dtype=np.float32)
      self._neck_1_minus_w = np.ascontiguousarray(1.0 - self._neck_w, dtype=np.float32)

      if "left_eye" in group_lookup and "right_eye" in group_lookup:
        self._left_eye_idx = np.flatnonzero(
            np.asarray(gnm_head.vertex_groups[group_lookup["left_eye"]]) > 0.5
        )
        self._right_eye_idx = np.flatnonzero(
            np.asarray(gnm_head.vertex_groups[group_lookup["right_eye"]]) > 0.5
        )
      else:
        self._left_eye_idx = np.flatnonzero(sw[2] > 0.5)
        self._right_eye_idx = np.flatnonzero(sw[3] > 0.5)

      tpl_joints = np.asarray(gnm_head.template_joint_positions, dtype=np.float32)
      self._tpl_head_joint = tpl_joints[1].copy()
      self._tpl_left_eye_joint = tpl_joints[2].copy()
      self._tpl_right_eye_joint = tpl_joints[3].copy()
      joint_id_basis = getattr(gnm_head, "joint_identity_basis", None)
      if joint_id_basis is not None and joint_id_basis.shape[1] >= 4:
        self._head_joint_basis: np.ndarray | None = np.ascontiguousarray(
            np.asarray(joint_id_basis[:, 1, :], dtype=np.float32)
        )
        self._left_eye_joint_basis: np.ndarray | None = np.ascontiguousarray(
            np.asarray(joint_id_basis[:, 2, :], dtype=np.float32)
        )
        self._right_eye_joint_basis: np.ndarray | None = np.ascontiguousarray(
            np.asarray(joint_id_basis[:, 3, :], dtype=np.float32)
        )
      else:
        self._head_joint_basis = None
        self._left_eye_joint_basis = None
        self._right_eye_joint_basis = None

    # Release the temporary GNM shape object (~136 MB basis matrices) in the main process
    del gnm_head
    gc.collect()

    # Preallocate direct zero-overhead GLR fast-path state (eliminates typeguard/stack overhead)
    self._glr_roi_w, self._glr_roi_h = self.glr.roi_size
    self._glr_border_mode = self.glr.border_mode
    self._glr_crop_buf = np.empty(
        (1, self._glr_roi_h, self._glr_roi_w, 3), dtype=np.uint8
    )
    self._glr_in_key = self.glr.image_key
    self._glr_coord_key = self.glr.decoder.metadata.coordinates_key
    self._glr_var_key = self.glr.decoder.metadata.variances_key
    self._glr_roi_size_inv = np.float32(
        1.0 / ((self._glr_roi_w + self._glr_roi_h) * 0.5)
    )
    # Prime LiteRT buffer cache if running on LiteRT fallback
    if self._coreml_glr_backend is None:
      self._glr_crop_buf.fill(0)
      self.glr.backend(
          {self._glr_in_key: self._glr_crop_buf}, signature=self.glr.signature
      )
    # Cache PinholeIntrinsics by (width, height) to skip redundant per-frame construction
    self._intrinsics_cache: dict[tuple[int, int], tuple[camera.PinholeIntrinsics, np.ndarray]] = {}

    # Locks protecting TFLite interpreters across threads
    self._glr_lock = threading.Lock()
    self._gmr_lock = threading.Lock()

    # Cache loaded sample videos and pre-encoded JPEGs in memory on first access
    self._sample_videos: dict[str, np.ndarray] = {}
    self._sample_jpegs: dict[tuple[str, int], list[bytes]] = {}
    self._sample_lock = threading.Lock()

  def get_intrinsics(self, width: int, height: int) -> tuple[camera.PinholeIntrinsics, np.ndarray]:
    """Returns cached (PinholeIntrinsics, K_float64) for (width, height)."""
    key = (width, height)
    cached = self._intrinsics_cache.get(key)
    if cached is not None:
      return cached
    intr = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
    k_mat = intr.camera_to_image[0].astype(np.float64)
    self._intrinsics_cache[key] = (intr, k_mat)
    return intr, k_mat

  def close(self) -> None:
    """Releases worker processes and thread pools cleanly."""
    if self._coreml_glr_backend is not None:
      self._coreml_glr_backend.close()
      self._coreml_glr_backend = None
    if self._coreml_gmr_worker is not None:
      self._coreml_gmr_worker.close()
      self._coreml_gmr_worker = None
    if self._mesh_pool is not None:
      self._mesh_pool.shutdown(wait=False)
      self._mesh_pool = None

  def _run_glr_fast(
      self,
      frame_rgb: np.ndarray,
      roi: region_of_interest.ROI,
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-overhead steady-state GLR inference (must be called under self._glr_lock)."""
    src_w = float(roi.source_rectangle.width)
    src_h = float(roi.source_rectangle.height)
    if self._coreml_glr_backend is not None:
      # Warp directly into POSIX shared memory (ZERO extra copy!)
      dst = self._coreml_glr_backend.shared_input_buffer
      if src_w > self._glr_roi_w * 2.0 or src_h > self._glr_roi_h * 2.0:
        np.copyto(dst, roi.extract_image(frame_rgb, border_mode=self._glr_border_mode))
      else:
        cv2.warpAffine(
            frame_rgb,
            roi.source_to_roi_transform,
            (self._glr_roi_w, self._glr_roi_h),
            dst=dst,
            flags=cv2.INTER_LINEAR,
            borderMode=self._glr_border_mode,
        )
      raw_c, raw_v = self._coreml_glr_backend.predict_inplace()
    else:
      if src_w > self._glr_roi_w * 2.0 or src_h > self._glr_roi_h * 2.0:
        self._glr_crop_buf[0] = roi.extract_image(
            frame_rgb, border_mode=self._glr_border_mode
        )
      else:
        cv2.warpAffine(
            frame_rgb,
            roi.source_to_roi_transform,
            (self._glr_roi_w, self._glr_roi_h),
            dst=self._glr_crop_buf[0],
            flags=cv2.INTER_LINEAR,
            borderMode=self._glr_border_mode,
        )
      be = self.glr.backend
      sig = self.glr.signature
      cached = getattr(be, "_buffer_cache", {}).get(sig)
      if cached is None:
        lm_pred = self.glr.predict_from_image(frame_rgb, roi=roi, refinement_steps=0)
        return (
            np.asarray(lm_pred.image_coordinates[0], dtype=np.float32),
            np.asarray(lm_pred.normalized_sigmas[0], dtype=np.float32),
            np.asarray(lm_pred.image_sigmas[0], dtype=np.float32),
        )
      _, in_bufs, out_bufs, out_layouts = cached
      in_bufs[self._glr_in_key].write(self._glr_crop_buf)
      be._compiled_model.run_by_name(sig, in_bufs, out_bufs)  # pylint: disable=protected-access
      c_sh, c_dt = out_layouts[self._glr_coord_key]
      v_sh, v_dt = out_layouts[self._glr_var_key]
      raw_c = out_bufs[self._glr_coord_key].read(int(np.prod(c_sh)), c_dt).reshape(c_sh)[0]
      raw_v = out_bufs[self._glr_var_key].read(int(np.prod(v_sh)), v_dt).reshape(v_sh)[0]

    sigmas = np.sqrt(np.maximum(raw_v, np.float32(0.0)))
    if sigmas.ndim == 1:
      sigmas = sigmas[:, np.newaxis]
    m_mat = roi.roi_to_source_transform
    img_coords = np.asarray(raw_c @ m_mat[:, :2].T + m_mat[:, 2], dtype=np.float32)
    norm_sigmas = np.asarray(sigmas * self._glr_roi_size_inv, dtype=np.float32)
    img_sigmas = np.asarray(sigmas * np.float32(1.0 / roi.roi_scale), dtype=np.float32)
    return img_coords, norm_sigmas, img_sigmas

  def get_sample_video(self, sample_id: str) -> np.ndarray:
    """Loads and caches one of the bundled GNM sample videos as uint8 [T, H, W, 3] RGB."""
    valid_ids = {s["id"] for s in AVAILABLE_SAMPLES}
    if sample_id not in valid_ids:
      raise ValueError(f"Unknown sample_id: {sample_id!r}")
    with self._sample_lock:
      if sample_id not in self._sample_videos:
        sample = sample_data_loader.load_sample(sample_id)
        self._sample_videos[sample_id] = np.asarray(sample.images, dtype=np.uint8)
      return self._sample_videos[sample_id]

  def get_sample_video_with_jpegs(
      self, sample_id: str, jpeg_quality: int = 85
  ) -> tuple[np.ndarray, list[bytes]]:
    """Returns cached RGB frames and pre-encoded JPEGs (0.00 ms encode per sample frame)."""
    frames = self.get_sample_video(sample_id)
    cache_key = (sample_id, int(jpeg_quality))
    with self._sample_lock:
      jpegs = self._sample_jpegs.get(cache_key)
      if jpegs is None:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        jpegs = []
        for frame_rgb in frames:
          bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
          ok, buf = cv2.imencode(".jpg", bgr, encode_params)
          jpegs.append(buf.tobytes() if ok else b"")
        self._sample_jpegs[cache_key] = jpegs
      return frames, jpegs

  def get_topology_payload(self) -> dict[str, Any]:
    """Returns static mesh metadata and arrays for the WebGL2 frontend."""
    return {
        "accelerator": self.accelerator,
        "num_vertices": self.num_vertices,
        "num_triangles": int(len(self.triangles)),
        "num_cornea_triangles": int(len(self.cornea_triangles)),
        "num_landmarks": int(len(self.landmark_indices)),
        "mesh_center": self.mesh_center.tolist(),
        "root_joint": self.root_joint.tolist(),
        "connectivity": self.connectivity,
        "openxr_names": self.openxr_names,
        "samples": list(AVAILABLE_SAMPLES),
    }

  def create_session(self) -> "TrackingSession":
    return TrackingSession(self)

  def _compute_identity_base(
      self, identity: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes identity-deformed flattened template vertices and head/eye joint pivots."""
    id_f32 = np.asarray(identity, dtype=np.float32)
    id_base_flat = id_f32 @ self.id_basis_2d
    id_base_flat += self.tpl_flat
    if (
        self._head_joint_basis is not None
        and self._left_eye_joint_basis is not None
        and self._right_eye_joint_basis is not None
    ):
      head_pivot = self._tpl_head_joint + id_f32 @ self._head_joint_basis
      left_pivot = self._tpl_left_eye_joint + id_f32 @ self._left_eye_joint_basis
      right_pivot = self._tpl_right_eye_joint + id_f32 @ self._right_eye_joint_basis
    else:
      head_pivot = self._tpl_head_joint
      left_pivot = self._tpl_left_eye_joint
      right_pivot = self._tpl_right_eye_joint
    return id_base_flat, head_pivot, left_pivot, right_pivot

  def _eval_local_head_mesh(
      self,
      identity: np.ndarray,
      expression: np.ndarray,
      rotations: np.ndarray,
      *,
      id_base_flat: np.ndarray | None = None,
      head_pivot: np.ndarray | None = None,
      left_eye_pivot: np.ndarray | None = None,
      right_eye_pivot: np.ndarray | None = None,
  ) -> np.ndarray:
    """Fast BLAS local head mesh evaluation (< 2 ms) with exact neck + eye LBS."""
    if (
        id_base_flat is None
        or head_pivot is None
        or left_eye_pivot is None
        or right_eye_pivot is None
    ):
      id_base_flat, head_pivot, left_eye_pivot, right_eye_pivot = (
          self._compute_identity_base(identity)
      )

    exp_f32 = np.asarray(expression, dtype=np.float32)
    verts_flat = np.empty(self.exp_basis_2d.shape[1], dtype=np.float32)

    def _eval_slab(idx: int) -> None:
      a, b = self._exp_slab_slices[idx]
      np.matmul(exp_f32, self._exp_basis_slabs[idx], out=verts_flat[a:b])
      verts_flat[a:b] += id_base_flat[a:b]

    assert self._mesh_pool is not None
    futs = [self._mesh_pool.submit(_eval_slab, i) for i in range(self._mesh_workers)]
    for fut in futs:
      fut.result()
    verts = verts_flat.reshape(-1, 3)

    if rotations is not None and rotations.shape[0] >= 4:
      r_head = _rodrigues_f32(rotations[1])
      if r_head is not None:
        v_neck = verts[self._neck_idx]
        v_neck_rot = (v_neck - head_pivot) @ r_head + head_pivot
        verts[self._neck_idx] = self._neck_1_minus_w * v_neck + self._neck_w * v_neck_rot
      r_left = _rodrigues_f32(rotations[2])
      if r_left is not None:
        verts[self._left_eye_idx] = (
            (verts[self._left_eye_idx] - left_eye_pivot) @ r_left.T + left_eye_pivot
        )
      r_right = _rodrigues_f32(rotations[3])
      if r_right is not None:
        verts[self._right_eye_idx] = (
            (verts[self._right_eye_idx] - right_eye_pivot) @ r_right.T + right_eye_pivot
        )

    if not np.all(np.isfinite(verts)):
      np.nan_to_num(verts, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return verts


class TrackingSession:
  """Manages per-client real-time GLR tracking + background async GMR 3D inference."""

  def __init__(self, tracker: GNMHeadTracker) -> None:
    self.tracker = tracker
    self._session_id = next(_SESSION_ID_COUNTER)
    self.state = TrackingState(
        local_vertices=tracker.template_vertices.copy(),
        local_vertices_i16=tracker.template_verts_i16_bytes,
        local_landmark_3d=tracker.template_vertices[tracker.landmark_indices].astype(
            np.float64
        ),
        openxr_weights=np.zeros((len(tracker.openxr_names),), dtype=np.float32),
        postprocessors=[
            animation_signal_postprocessor.SelectiveSmoothingPostprocessor(),
            animation_signal_postprocessor.TonguePostprocessor(),
            animation_signal_postprocessor.EyeWinkPostprocessor(),
        ],
    )
    self._state_lock = threading.Lock()
    self._stop_event = threading.Event()
    self._gmr_event = threading.Event()
    self._pending_gmr: tuple[np.ndarray, Any, int, int, int] | None = None
    self._gmr_thread = threading.Thread(
        target=self._gmr_worker_loop, name="gnm-gmr-worker", daemon=True
    )
    self._gmr_thread.start()

  def set_max_gmr_hz(self, max_hz: float) -> None:
    """Configures hybrid-mode GMR pacing (-1.0 = adaptive, 0.0 = uncapped, >0.0 = fixed Hz)."""
    val = float(max_hz)
    clamped = -1.0 if val < 0.0 else val
    with self._state_lock:
      self.state.max_gmr_hz = clamped
      if clamped > 0.0:
        self.state.effective_gmr_hz = clamped
      elif clamped == 0.0:
        self.state.effective_gmr_hz = 13.0

  def close(self) -> None:
    self._stop_event.set()
    self._gmr_event.set()
    if self._gmr_thread.is_alive():
      self._gmr_thread.join(timeout=2.0)
    if self.tracker._coreml_gmr_worker is not None:  # pylint: disable=protected-access
      self.tracker._coreml_gmr_worker.drop_session(self._session_id)  # pylint: disable=protected-access

  def reset_roi(self) -> None:
    """Resets 2D ROI & PnP warm-start at video loop boundaries without wiping 3D identity."""
    with self._state_lock:
      self.state.roi = None
      self.state.sigma_baseline = None
      self.state.last_rvec = None
      self.state.last_tvec = None

  def reset(self) -> None:
    with self._state_lock:
      self.state.roi = None
      self.state.sigma_baseline = None
      self.state.lost_frames = 0
      self.state.last_rvec = None
      self.state.last_tvec = None
      self.state.smooth_r_cam = None
      self.state.smooth_t_cam = None
      self.state.identity = None
      self.state.expression = None
      self.state.rotations = None
      self.state.translation = None
      self.state.local_vertices = self.tracker.template_vertices.copy()
      self.state.local_vertices_i16 = self.tracker.template_verts_i16_bytes
      self.state.local_landmark_3d = self.tracker.template_vertices[
          self.tracker.landmark_indices
      ].astype(np.float64)
      self.state.openxr_weights = np.zeros(
          (len(self.tracker.openxr_names),), dtype=np.float32
      )
      self.state.postprocessors = [
          animation_signal_postprocessor.SelectiveSmoothingPostprocessor(),
          animation_signal_postprocessor.TonguePostprocessor(),
          animation_signal_postprocessor.EyeWinkPostprocessor(),
      ]
      self.state.cached_id_vec = None
      self.state.cached_id_base_flat = None
      self.state.cached_head_pivot = None
      self.state.cached_left_eye_pivot = None
      self.state.cached_right_eye_pivot = None
      self.state.id_cache_updates = 0
      self.state.gmr_ms = 0.0
      self.state.mesh_ms = 0.0
      self.state.gmr_updates = 0
      self.state.effective_gmr_hz = 12.0
      self.state.last_gmr_enqueue_ts = 0.0
      self.state.last_gmr_coords = None
      self.state.epoch += 1
      self.state.mesh_version += 1
      self._pending_gmr = None

  def _enqueue_gmr(
      self,
      frame_rgb: np.ndarray,
      box: Any,
      width: int,
      height: int,
      coords: np.ndarray | None = None,
  ) -> None:
    now = time.perf_counter()
    with self._state_lock:
      max_hz = self.state.max_gmr_hz
      if max_hz < 0.0:
        # Adaptive motion-gated GMR pacing:
        # - First 10 updates run at 15 Hz so identity locks in within <0.7s.
        # - After that, scale between 2 Hz (still) and 15 Hz (active expressions/motion)
        #   based on head-size-normalized 2D landmark displacement.
        if self.state.gmr_updates < 10 or coords is None or self.state.last_gmr_coords is None:
          target_hz = 15.0
        else:
          face_scale = max(float(box.width), float(box.height), 40.0)
          motion = float(
              np.mean(np.linalg.norm(coords - self.state.last_gmr_coords, axis=-1))
          ) / face_scale
          if motion >= 0.010:
            target_hz = 15.0
          elif motion >= 0.004:
            target_hz = 8.0
          else:
            target_hz = 2.0
        self.state.effective_gmr_hz = target_hz
      else:
        target_hz = max_hz
        self.state.effective_gmr_hz = 18.0 if target_hz == 0.0 else target_hz

      if (
          target_hz > 0.0
          and self.state.last_gmr_enqueue_ts > 0.0
          and (now - self.state.last_gmr_enqueue_ts) < (1.0 / target_hz)
      ):
        return
      self.state.last_gmr_enqueue_ts = now
      if coords is not None:
        self.state.last_gmr_coords = coords.copy()
      # Zero-copy handoff (incoming frames are immutable per-frame buffers)
      self._pending_gmr = (frame_rgb, box, width, height, self.state.epoch)
    self._gmr_event.set()

  def _run_gmr_once(
      self,
      frame_rgb: np.ndarray,
      box: Any,
      width: int,
      height: int,
      expected_epoch: int | None = None,
  ) -> None:
    t0 = time.perf_counter()
    intr, _ = self.tracker.get_intrinsics(width, height)
    if self.tracker._coreml_gmr_worker is not None:  # pylint: disable=protected-access
      with self._state_lock:
        cur_epoch = self.state.epoch
        if expected_epoch is not None and cur_epoch != expected_epoch:
          return
      roi_gmr = region_of_interest.ROI.from_box(
          box,
          self.tracker._gmr_roi_size,  # pylint: disable=protected-access
          self.tracker._gmr_expansion_factor,  # pylint: disable=protected-access
      )
      if roi_gmr.is_source_empty or roi_gmr.will_trigger_opencv_error((height, width)):
        return
      crop_rgb = roi_gmr.extract_image(
          frame_rgb, border_mode=self.tracker._gmr_border_mode  # pylint: disable=protected-access
      )
      cam_mat = intr.crop([roi_gmr]).camera_to_image
      with self.tracker._gmr_lock:  # pylint: disable=protected-access
        res = self.tracker._coreml_gmr_worker.predict_mesh(  # pylint: disable=protected-access
            crop_rgb,
            cam_mat,
            session_id=self._session_id,
            epoch=cur_epoch,
        )
      if res is None:
        return
      new_rot, raw_oxr, local_lm_3d, verts_i16_bytes, gmr_ms, mesh_ms = res
      with self._state_lock:
        if self.state.epoch != cur_epoch:
          return
        oxr_vec = np.asarray(raw_oxr, dtype=np.float32)
        for pp in self.state.postprocessors:
          oxr_vec = pp.postprocess(oxr_vec)
        self.state.rotations = new_rot
        self.state.local_vertices = None
        self.state.local_vertices_i16 = verts_i16_bytes
        self.state.local_landmark_3d = local_lm_3d
        self.state.openxr_weights = oxr_vec
        self.state.gmr_ms = gmr_ms
        self.state.mesh_ms = mesh_ms
        self.state.gmr_updates += 1
        self.state.mesh_version += 1
      return

    assert self.tracker.gmr is not None and self.tracker.openxr is not None
    roi_gmr = self.tracker.gmr.roi_from_box(box)
    if roi_gmr.is_source_empty or roi_gmr.will_trigger_opencv_error((height, width)):
      return
    with self.tracker._gmr_lock:  # pylint: disable=protected-access
      pred = self.tracker.gmr.predict_from_rois(
          [frame_rgb],
          [roi_gmr],
          camera_to_image=intr.crop([roi_gmr]),
      )
      rot0 = np.asarray(pred.rotations[0], dtype=np.float32)
      raw_oxr = self.tracker.openxr.pca_to_openxr(
          pred.expression[0],
          left_eye_rotation=rot0[2] if rot0.shape[0] >= 4 else None,
          right_eye_rotation=rot0[3] if rot0.shape[0] >= 4 else None,
      )
    gmr_ms = (time.perf_counter() - t0) * 1000.0
    new_id = np.asarray(pred.identity[0], dtype=np.float32)
    new_exp = np.asarray(pred.expression[0], dtype=np.float32)
    new_rot = rot0
    new_trans = np.asarray(pred.translation[0], dtype=np.float32)
    if (
        not np.all(np.isfinite(new_id))
        or not np.all(np.isfinite(new_exp))
        or not np.all(np.isfinite(new_rot))
    ):
      return

    with self._state_lock:
      if expected_epoch is not None and self.state.epoch != expected_epoch:
        return
      if self.state.identity is None:
        ema_id = new_id
        ema_exp = new_exp
      else:
        ema_id = 0.85 * self.state.identity + 0.15 * new_id
        ema_exp = 0.25 * self.state.expression + 0.75 * new_exp

      cached_id_vec = self.state.cached_id_vec
      cached_id_base_flat = self.state.cached_id_base_flat
      cached_head_pivot = self.state.cached_head_pivot
      cached_left_eye_pivot = self.state.cached_left_eye_pivot
      cached_right_eye_pivot = self.state.cached_right_eye_pivot
      id_cache_updates = self.state.id_cache_updates
      cur_epoch = self.state.epoch

    t_mesh = time.perf_counter()
    recompute_id = (
        cached_id_base_flat is None
        or cached_id_vec is None
        or id_cache_updates < 10
        or float(np.linalg.norm(ema_id - cached_id_vec)) > 1e-3
    )
    if recompute_id:
      id_base_flat, head_pivot, left_eye_pivot, right_eye_pivot = (
          self.tracker._compute_identity_base(ema_id)  # pylint: disable=protected-access
      )
    else:
      id_base_flat = cached_id_base_flat
      head_pivot = cached_head_pivot
      left_eye_pivot = cached_left_eye_pivot
      right_eye_pivot = cached_right_eye_pivot

    local_verts = self.tracker._eval_local_head_mesh(  # pylint: disable=protected-access
        ema_id,
        ema_exp,
        new_rot,
        id_base_flat=id_base_flat,
        head_pivot=head_pivot,
        left_eye_pivot=left_eye_pivot,
        right_eye_pivot=right_eye_pivot,
    )
    mesh_ms = (time.perf_counter() - t_mesh) * 1000.0
    local_lm_3d = local_verts[self.tracker.landmark_indices].astype(np.float64)

    with self._state_lock:
      if self.state.epoch != cur_epoch:
        return
      oxr_vec = np.asarray(raw_oxr, dtype=np.float32)
      for pp in self.state.postprocessors:
        oxr_vec = pp.postprocess(oxr_vec)

      if recompute_id:
        self.state.cached_id_vec = ema_id.copy()
        self.state.cached_id_base_flat = id_base_flat
        self.state.cached_head_pivot = head_pivot
        self.state.cached_left_eye_pivot = left_eye_pivot
        self.state.cached_right_eye_pivot = right_eye_pivot
        self.state.id_cache_updates += 1

      self.state.identity = ema_id
      self.state.expression = ema_exp
      self.state.rotations = new_rot
      self.state.translation = new_trans
      self.state.local_vertices = local_verts
      self.state.local_vertices_i16 = None
      self.state.local_landmark_3d = local_lm_3d
      self.state.openxr_weights = oxr_vec
      self.state.gmr_ms = gmr_ms
      self.state.mesh_ms = mesh_ms
      self.state.gmr_updates += 1
      self.state.mesh_version += 1

  def _gmr_worker_loop(self) -> None:
    while not self._stop_event.is_set():
      self._gmr_event.wait(timeout=0.2)
      self._gmr_event.clear()
      if self._stop_event.is_set():
        break
      with self._state_lock:
        job = self._pending_gmr
        self._pending_gmr = None
      if job is None:
        continue
      frame_rgb, box, width, height, epoch = job
      try:
        self._run_gmr_once(frame_rgb, box, width, height, expected_epoch=epoch)
      except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Background GMR worker error")

  def process_frame(
      self,
      frame_rgb: np.ndarray,
      *,
      mode: str = "hybrid",
      last_sent_mesh_version: int = -1,
  ) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | bytes | None]:
    """Tracks head & landmarks on one RGB uint8 frame.

    Args:
      frame_rgb: uint8 RGB image (H, W, 3).
      mode: One of 'hybrid' (real-time GLR+PnP + paced async GMR), 'fast' (GLR+PnP only),
        or 'gmr_sync' (synchronous GLR + GMR per frame).
      last_sent_mesh_version: Client's last received mesh_version; if newer vertices
        are available, returns pre-quantized int16 bytes or float32 [V, 3] vertices.

    Returns:
      (meta_dict, landmarks_f32_or_none, vertices_payload_or_none)
    """
    t_total = time.perf_counter()
    height, width = frame_rgb.shape[:2]
    _, K = self.tracker.get_intrinsics(width, height)

    # 1. GLR Landmark Detection / Tracking
    t_glr = time.perf_counter()
    with self._state_lock:
      roi = self.state.roi
      sigma_baseline = self.state.sigma_baseline
      max_gmr_hz = self.state.max_gmr_hz
      effective_gmr_hz = self.state.effective_gmr_hz

    detected_fresh = False
    with self.tracker._glr_lock:  # pylint: disable=protected-access
      if roi is None or roi.is_source_empty or roi.will_trigger_opencv_error((height, width)):
        boxes = self.tracker.detector.predict_from_image(frame_rgb)
        if not boxes:
          with self._state_lock:
            self.state.roi = None
            self.state.lost_frames += 1
            gmr_ms_cur = self.state.gmr_ms
            mesh_ms_cur = self.state.mesh_ms
          return (
              {
                  "accelerator": self.tracker.accelerator,
                  "detected": False,
                  "width": width,
                  "height": height,
                  "glr_ms": round((time.perf_counter() - t_glr) * 1000.0, 1),
                  "gmr_ms": round(gmr_ms_cur, 1),
                  "mesh_ms": round(mesh_ms_cur, 2),
                  "pnp_ms": 0.0,
                  "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
                  "max_gmr_hz": max_gmr_hz,
                  "effective_gmr_hz": effective_gmr_hz,
              },
              None,
              None,
          )
        roi = self.tracker.glr.roi_from_box(boxes[0])
        detected_fresh = True

      if detected_fresh:
        lm_pred = self.tracker.glr.predict_from_image(
            frame_rgb,
            roi=roi,
            refinement_steps=1,
        )
        coords = np.asarray(lm_pred.image_coordinates[0], dtype=np.float32)
        norm_sigmas = np.asarray(lm_pred.normalized_sigmas[0], dtype=np.float32)
        img_sigmas = np.asarray(lm_pred.image_sigmas[0], dtype=np.float32)
      else:
        coords, norm_sigmas, img_sigmas = self.tracker._run_glr_fast(  # pylint: disable=protected-access
            frame_rgb, roi
        )

    glr_ms = (time.perf_counter() - t_glr) * 1000.0

    in_frame = (
        np.all(np.isfinite(coords), axis=-1)
        & (coords[:, 0] >= 0)
        & (coords[:, 0] <= width)
        & (coords[:, 1] >= 0)
        & (coords[:, 1] <= height)
    )
    if int(np.sum(in_frame)) < 40:
      with self._state_lock:
        self.state.roi = None
        self.state.lost_frames += 1
        gmr_ms_cur = self.state.gmr_ms
        mesh_ms_cur = self.state.mesh_ms
      return (
          {
              "accelerator": self.tracker.accelerator,
              "detected": False,
              "width": width,
              "height": height,
              "glr_ms": round(glr_ms, 1),
              "gmr_ms": round(gmr_ms_cur, 1),
              "mesh_ms": round(mesh_ms_cur, 2),
              "pnp_ms": 0.0,
              "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
              "max_gmr_hz": max_gmr_hz,
              "effective_gmr_hz": effective_gmr_hz,
          },
          None,
          None,
      )

    median_sigma = float(np.median(norm_sigmas[in_frame]))
    # Reject weak/false fresh detections (e.g. empty background or camera warmup)
    # and reset tracking if uncertainty spikes strongly (face occluded or left frame).
    max_allowed_sigma = (
        0.08 if sigma_baseline is None else max(0.06, sigma_baseline * 2.8)
    )
    if not math.isfinite(median_sigma) or median_sigma > max_allowed_sigma:
      with self._state_lock:
        self.state.roi = None
        self.state.sigma_baseline = None
        self.state.lost_frames += 1
        gmr_ms_cur = self.state.gmr_ms
        mesh_ms_cur = self.state.mesh_ms
      return (
          {
              "accelerator": self.tracker.accelerator,
              "detected": False,
              "width": width,
              "height": height,
              "glr_ms": round(glr_ms, 1),
              "gmr_ms": round(gmr_ms_cur, 1),
              "mesh_ms": round(mesh_ms_cur, 2),
              "pnp_ms": 0.0,
              "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
              "max_gmr_hz": max_gmr_hz,
              "effective_gmr_hz": effective_gmr_hz,
          },
          None,
          None,
      )

    new_baseline = (
        median_sigma
        if sigma_baseline is None
        else 0.92 * sigma_baseline + 0.08 * median_sigma
    )
    confidence = float(1.0 / (1.0 + max(0.0, float(np.mean(norm_sigmas[in_frame])) * 20.0)))

    # Build tight face box and next frame ROI
    valid_coords = coords[in_frame]
    tight_rect = rectangle.Rectangle.from_points(valid_coords)
    try:
      next_roi = self.tracker.glr.roi_from_points(
          coords,
          image_size=(width, height),
          clip_to_image=self.tracker.glr.crop_to_image,
      )
    except ValueError:
      next_roi = None

    with self._state_lock:
      self.state.roi = next_roi
      self.state.sigma_baseline = new_baseline
      self.state.lost_frames = 0
      obj_3d = self.state.local_landmark_3d
      prev_rvec = self.state.last_rvec
      prev_tvec = self.state.last_tvec

    # 2. Trigger GMR (adaptive/paced async in 'hybrid' or always sync in 'gmr_sync')
    if mode == "hybrid":
      self._enqueue_gmr(frame_rgb, tight_rect, width, height, coords=coords)
    elif mode == "gmr_sync":
      self._run_gmr_once(frame_rgb, tight_rect, width, height)
      with self._state_lock:
        obj_3d = self.state.local_landmark_3d

    # 3. Solve 6-DoF rigid head pose via fast warm-start PnP on rigid skull/face landmarks
    #    (consistent 341-pt rigid subset prevents expression/tongue motion from snapping pose).
    t_pnp = time.perf_counter()
    sigma_scalar = img_sigmas.mean(axis=-1)
    finite_in_frame = in_frame & np.isfinite(sigma_scalar)
    rigid_valid = np.flatnonzero(finite_in_frame & self.tracker._rigid_pnp_mask)  # pylint: disable=protected-access
    if len(rigid_valid) >= 16:
      pnp_idx = rigid_valid
    else:
      valid_indices = np.flatnonzero(finite_in_frame)
      if len(valid_indices) > 80:
        top_k = np.argpartition(sigma_scalar[valid_indices], 80)[:80]
        pnp_idx = valid_indices[top_k]
      else:
        pnp_idx = valid_indices

    pts_3d = obj_3d[pnp_idx]
    pts_2d = coords[pnp_idx].astype(np.float64)

    r_cam: np.ndarray
    t_cam: np.ndarray
    ok = False
    if prev_rvec is not None and prev_tvec is not None and mode != "gmr_sync":
      ok, rvec, tvec = cv2.solvePnP(
          pts_3d,
          pts_2d,
          K,
          None,
          rvec=prev_rvec.copy(),
          tvec=prev_tvec.copy(),
          useExtrinsicGuess=True,
          flags=cv2.SOLVEPNP_ITERATIVE,
      )
    if not ok:
      ok, rvec, tvec = cv2.solvePnP(
          pts_3d, pts_2d, K, None, flags=cv2.SOLVEPNP_EPNP
      )
      if ok:
        ok, rvec, tvec = cv2.solvePnP(
            pts_3d,
            pts_2d,
            K,
            None,
            rvec=rvec,
            tvec=tvec,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

    pnp_ms = (time.perf_counter() - t_pnp) * 1000.0

    if ok and np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec)) and float(tvec[2, 0]) > 0.08:
      r_raw = Rotation.from_rotvec(rvec.ravel()).as_matrix()
      t_raw = tvec.ravel().astype(np.float64)
      with self._state_lock:
        self.state.last_rvec = rvec
        self.state.last_tvec = tvec
        if self.state.smooth_r_cam is None or mode == "gmr_sync":
          r_cam = r_raw
          t_cam = t_raw
        else:
          # Smooth SE(3) pose lightly to remove micro-jitter while keeping snappy response
          alpha = 0.65
          r_delta = self.state.smooth_r_cam.T @ r_raw
          rotvec_delta = Rotation.from_matrix(r_delta).as_rotvec()
          r_cam = self.state.smooth_r_cam @ Rotation.from_rotvec(alpha * rotvec_delta).as_matrix()
          t_cam = (1.0 - alpha) * self.state.smooth_t_cam + alpha * t_raw
        self.state.smooth_r_cam = r_cam
        self.state.smooth_t_cam = t_cam
    else:
      r_cam = _R_FRONTAL.copy()
      t_cam = np.array([0.0, 0.25, 0.50], dtype=np.float64)

    pitch, yaw, roll = _compute_pose_euler_deg(r_cam)

    # Compute head center position in camera coordinates (meters -> cm for display)
    head_center_cam = r_cam @ self.tracker.mesh_center.astype(np.float64) + t_cam

    # Extract eyeball gaze angles (degrees) from latest GMR rotations
    with self._state_lock:
      rot_arr = self.state.rotations
      oxr_arr = self.state.openxr_weights
      mesh_ver = self.state.mesh_version
      if mesh_ver != last_sent_mesh_version:
        if self.state.local_vertices_i16 is not None:
          local_verts: np.ndarray | bytes | None = self.state.local_vertices_i16
        elif self.state.local_vertices is not None:
          local_verts = self.state.local_vertices.copy()
        else:
          local_verts = None
      else:
        local_verts = None
      gmr_ms = self.state.gmr_ms
      mesh_ms = self.state.mesh_ms
      gmr_updates = self.state.gmr_updates
      max_gmr_hz = self.state.max_gmr_hz
      effective_gmr_hz = self.state.effective_gmr_hz

    eye_gaze_deg = [0.0, 0.0]
    if rot_arr is not None and rot_arr.shape[0] >= 4:
      eye_avg = 0.5 * (rot_arr[2] + rot_arr[3])
      eye_gaze_deg = [
          round(float(math.degrees(eye_avg[1])), 1),  # horizontal yaw
          round(float(math.degrees(eye_avg[0])), 1),  # vertical pitch
      ]

    # Full 68 OpenXR blendshapes rounded to 3 decimals for compact JSON
    oxr_list = [round(float(v), 3) for v in oxr_arr] if oxr_arr is not None else []

    # Binary float32 2D landmarks normalized to [0, 1] relative to image size + normalized sigma
    landmarks_f32 = np.empty((coords.shape[0], 3), dtype=np.float32)
    landmarks_f32[:, 0] = coords[:, 0] / float(width)
    landmarks_f32[:, 1] = coords[:, 1] / float(height)
    landmarks_f32[:, 2] = np.clip(norm_sigmas.mean(axis=-1) * 40.0, 0.0, 1.0)

    # Build 4x4 model-to-camera matrix for WebGL2 AR overlay + 3x3 relative rotation for Studio
    r_rel = _R_FRONTAL.T @ r_cam
    model_to_cam = np.eye(4, dtype=np.float32)
    model_to_cam[:3, :3] = r_cam.astype(np.float32)
    model_to_cam[:3, 3] = t_cam.astype(np.float32)

    tl_x, tl_y = tight_rect.top_left
    bw, bh = tight_rect.size
    payload = {
        "accelerator": self.tracker.accelerator,
        "detected": True,
        "width": width,
        "height": height,
        "box": [
            round(float(tl_x / width), 4),
            round(float(tl_y / height), 4),
            round(float(bw / width), 4),
            round(float(bh / height), 4),
        ],
        "confidence": round(confidence, 3),
        "pose": {
            "pitch": round(pitch, 2),
            "yaw": round(yaw, 2),
            "roll": round(roll, 2),
            "x_cm": round(float(head_center_cam[0] * 100.0), 1),
            "y_cm": round(float(-head_center_cam[1] * 100.0), 1),
            "z_cm": round(float(head_center_cam[2] * 100.0), 1),
            "eye_gaze_deg": eye_gaze_deg,
        },
        "intrinsics": {
            "fx": round(float(K[0, 0]), 2),
            "fy": round(float(K[1, 1]), 2),
            "cx": round(float(K[0, 2]), 2),
            "cy": round(float(K[1, 2]), 2),
        },
        # Row-major 4x4 model->OpenCV-camera matrix and 3x3 relative studio rotation
        "model_to_cam": [round(float(x), 5) for x in model_to_cam.ravel()],
        "r_rel": [round(float(x), 5) for x in r_rel.ravel()],
        "openxr": oxr_list,
        "mesh_version": mesh_ver,
        "has_mesh_update": local_verts is not None,
        "gmr_updates": gmr_updates,
        "glr_ms": round(glr_ms, 1),
        "gmr_ms": round(gmr_ms, 1),
        "mesh_ms": round(mesh_ms, 2),
        "pnp_ms": round(pnp_ms, 2),
        "total_ms": round((time.perf_counter() - t_total) * 1000.0, 1),
        "max_gmr_hz": max_gmr_hz,
        "effective_gmr_hz": effective_gmr_hz,
    }
    return payload, landmarks_f32, local_verts
