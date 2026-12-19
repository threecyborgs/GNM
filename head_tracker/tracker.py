"""Real-time GNM Head Tracker combining GLR (2D landmarks + 6-DoF PnP) and GMR (3D mesh + OpenXR)."""

from __future__ import annotations

import dataclasses
import logging
import math
import threading
import time
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from gnm.prediction.fitter import sample_data_loader
from gnm.prediction.models import catalog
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


def _compute_anatomical_vertex_colors(gnm_head: gnm_numpy.GNM) -> np.ndarray:
  """Computes clean per-vertex RGB colors [V, 3] in [0, 1] from GNM vertex groups."""
  n = gnm_head.num_vertices
  # Warm studio skin base
  colors = np.tile(np.array([0.84, 0.72, 0.65], dtype=np.float32), (n, 1))
  group_lookup = {name: i for i, name in enumerate(gnm_head.vertex_group_names)}

  def _paint(group_name: str, rgb: tuple[float, float, float], threshold: float = 0.5) -> None:
    idx = group_lookup.get(group_name)
    if idx is None:
      return
    mask = np.asarray(gnm_head.vertex_groups[idx]) > threshold
    colors[mask] = np.array(rgb, dtype=np.float32)

  # Subtle anatomical tinting (in painter's order)
  _paint("upper_lip", (0.76, 0.53, 0.51), 0.35)
  _paint("lower_lip", (0.76, 0.53, 0.51), 0.35)
  _paint("mouth_sock", (0.35, 0.16, 0.18), 0.5)
  _paint("gums", (0.78, 0.45, 0.48), 0.5)
  _paint("tongue", (0.74, 0.37, 0.42), 0.5)
  _paint("teeth", (0.95, 0.94, 0.90), 0.5)
  _paint("scleras", (0.94, 0.95, 0.96), 0.5)
  _paint("irises", (0.28, 0.46, 0.58), 0.5)
  _paint("pupils", (0.06, 0.07, 0.09), 0.5)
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


def _rodrigues_f32(rotvec: np.ndarray) -> np.ndarray | None:
  """Converts a 3D axis-angle vector to a 3x3 float32 rotation matrix, or None if ~zero."""
  rx = float(rotvec[0])
  ry = float(rotvec[1])
  rz = float(rotvec[2])
  theta_sq = rx * rx + ry * ry + rz * rz
  if theta_sq < 1e-16:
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
  local_landmark_3d: np.ndarray | None = None
  openxr_weights: np.ndarray | None = None
  mesh_version: int = 0
  gmr_ms: float = 0.0
  mesh_ms: float = 0.0
  gmr_updates: int = 0
  max_gmr_hz: float = 10.0
  last_gmr_enqueue_ts: float = 0.0

  # Per-session cached identity-deformed mesh base & eye pivots
  cached_id_vec: np.ndarray | None = None
  cached_id_base_flat: np.ndarray | None = None
  cached_left_eye_pivot: np.ndarray | None = None
  cached_right_eye_pivot: np.ndarray | None = None
  id_cache_updates: int = 0
  epoch: int = 0

  # Stateful OpenXR postprocessors
  postprocessors: list[Any] = dataclasses.field(default_factory=list)


class GNMHeadTracker:
  """Loads GNM Head v4, GLR, GMR, and OpenXR Mapper and tracks heads in real time."""

  def __init__(self, glr_threads: int = 4, gmr_threads: int = 6) -> None:
    logger.info("Loading GNM Head v4 shape model...")
    t0 = time.perf_counter()
    self.gnm_head = gnm_numpy.GNM.from_remote(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
    )
    logger.info("Loaded GNM Head v4 in %.1fs", time.perf_counter() - t0)

    # Load GLR (edge_xxs) and GMR (vit_large) on LiteRT Metal GPU (FP32) with CPU fallback.
    # CRITICAL: enforce_f32=True is required on GMR (FP16 causes ViT-Large overflow).
    self.accelerator: str = "cpu"
    gpu_options = tflite_backend.TFLiteOptions(
        accelerator=backend_base.Accelerator.GPU,
        enforce_f32=True,
    )
    try:
      logger.info("Loading GLR (edge_xxs) on LiteRT Metal GPU (FP32)...")
      t1 = time.perf_counter()
      self.glr = landmarks.LandmarkModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.LandmarkModelPreset.EDGE_XXS,
          backend_options=gpu_options,
      )
      self.detector = iterative_detector.IterativeDetector(
          model=self.glr,
          max_prediction_steps=3,
      )
      logger.info("Loaded GLR edge_xxs (Metal GPU) in %.1fs", time.perf_counter() - t1)

      logger.info("Loading GMR (vit_large) on LiteRT Metal GPU (FP32)...")
      t2 = time.perf_counter()
      self.gmr = gmr.GMRModel.from_remote(
          version=gnm_numpy.GNMMajorVersion.V4,
          variant=gnm_numpy.GNMVariant.HEAD,
          preset=catalog.GMRModelPreset.VIT_LARGE,
          signature="inference_with_camera_to_image",
          backend_options=gpu_options,
      )
      logger.info("Loaded GMR vit_large (Metal GPU) in %.1fs", time.perf_counter() - t2)
      self.accelerator = "metal_gpu"
    except Exception as exc:  # pylint: disable=broad-exception-caught
      logger.warning(
          "LiteRT Metal GPU init failed (%s); falling back to CPU (GLR=%d, GMR=%d threads).",
          exc,
          glr_threads,
          gmr_threads,
      )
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

    logger.info("Loading OpenXR Expression Mapper v4...")
    t3 = time.perf_counter()
    self.openxr = openxr_conversion.OpenXRConversion.from_remote(
        gnm_numpy.GNMMajorVersion.V4,
        num_threads=2,
    )
    # Trigger lazy load once at startup so tracking frames never stall on download/load.
    self.openxr.pca_to_openxr(np.zeros((self.gnm_head.expression_dim,), dtype=np.float32))
    self.openxr_names: list[str] = list(
        self.openxr._mapper.metadata.output_expression_names  # pylint: disable=protected-access
    )
    logger.info("Loaded OpenXR Mapper in %.1fs", time.perf_counter() - t3)

    # Precompute static topology & helper buffers
    self.landmark_indices = np.asarray(
        self.glr.decoder.metadata.landmark_indices, dtype=np.int32
    )
    links = self.glr.decoder.metadata.connectivity
    self.connectivity: list[list[int]] = (
        [[int(link.first), int(link.second)] for link in links] if links else []
    )
    self.triangles = np.asarray(self.gnm_head.triangles, dtype=np.uint32)
    self.template_vertices = np.asarray(
        self.gnm_head.template_vertex_positions, dtype=np.float32
    )
    self.vertex_colors = _compute_anatomical_vertex_colors(self.gnm_head)
    self.root_joint = np.asarray(
        self.gnm_head.template_joint_positions[0], dtype=np.float64
    )
    self.mesh_center = _build_mesh_center(self.template_vertices)

    # Precompute contiguous float32 2D bases for fast BLAS mesh evaluation (< 3 ms)
    self.tpl_flat = np.ascontiguousarray(
        self.template_vertices.reshape(-1), dtype=np.float32
    )
    self.id_basis_2d = np.ascontiguousarray(
        np.asarray(self.gnm_head.vertex_identity_basis, dtype=np.float32).reshape(
            self.gnm_head.identity_dim, -1
        )
    )
    self.exp_basis_2d = np.ascontiguousarray(
        np.asarray(self.gnm_head.expression_basis, dtype=np.float32).reshape(
            self.gnm_head.expression_dim, -1
        )
    )

    # Precompute eyeball vertex masks/indices & eye joint pivots + identity joint deltas
    group_lookup = {name: i for i, name in enumerate(self.gnm_head.vertex_group_names)}
    if "left_eye" in group_lookup and "right_eye" in group_lookup:
      self.left_eye_mask = np.asarray(
          self.gnm_head.vertex_groups[group_lookup["left_eye"]]
      ) > 0.5
      self.right_eye_mask = np.asarray(
          self.gnm_head.vertex_groups[group_lookup["right_eye"]]
      ) > 0.5
    else:
      self.left_eye_mask = np.asarray(self.gnm_head.skinning_weights[2]) > 0.5
      self.right_eye_mask = np.asarray(self.gnm_head.skinning_weights[3]) > 0.5
    self._left_eye_idx = np.flatnonzero(self.left_eye_mask)
    self._right_eye_idx = np.flatnonzero(self.right_eye_mask)

    self._tpl_left_eye_joint = np.asarray(
        self.gnm_head.template_joint_positions[2], dtype=np.float32
    )
    self._tpl_right_eye_joint = np.asarray(
        self.gnm_head.template_joint_positions[3], dtype=np.float32
    )
    joint_id_basis = getattr(self.gnm_head, "joint_identity_basis", None)
    if joint_id_basis is not None and joint_id_basis.shape[1] >= 4:
      self._left_eye_joint_basis: np.ndarray | None = np.ascontiguousarray(
          np.asarray(joint_id_basis[:, 2, :], dtype=np.float32)
      )
      self._right_eye_joint_basis: np.ndarray | None = np.ascontiguousarray(
          np.asarray(joint_id_basis[:, 3, :], dtype=np.float32)
      )
    else:
      self._left_eye_joint_basis = None
      self._right_eye_joint_basis = None

    # Locks protecting TFLite interpreters across threads
    self._glr_lock = threading.Lock()
    self._gmr_lock = threading.Lock()

    # Cache loaded sample videos in memory on first access
    self._sample_videos: dict[str, np.ndarray] = {}
    self._sample_lock = threading.Lock()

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

  def get_topology_payload(self) -> dict[str, Any]:
    """Returns static mesh metadata and arrays for the WebGL2 frontend."""
    return {
        "accelerator": self.accelerator,
        "num_vertices": int(self.gnm_head.num_vertices),
        "num_triangles": int(len(self.triangles)),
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
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Computes identity-deformed flattened template vertices and eye joint pivots."""
    id_f32 = np.asarray(identity, dtype=np.float32)
    id_base_flat = id_f32 @ self.id_basis_2d
    id_base_flat += self.tpl_flat
    if self._left_eye_joint_basis is not None and self._right_eye_joint_basis is not None:
      left_pivot = self._tpl_left_eye_joint + id_f32 @ self._left_eye_joint_basis
      right_pivot = self._tpl_right_eye_joint + id_f32 @ self._right_eye_joint_basis
    else:
      left_pivot = self._tpl_left_eye_joint
      right_pivot = self._tpl_right_eye_joint
    return id_base_flat, left_pivot, right_pivot

  def _eval_local_head_mesh(
      self,
      identity: np.ndarray,
      expression: np.ndarray,
      rotations: np.ndarray,
      *,
      id_base_flat: np.ndarray | None = None,
      left_eye_pivot: np.ndarray | None = None,
      right_eye_pivot: np.ndarray | None = None,
  ) -> np.ndarray:
    """Fast BLAS local head mesh evaluation (< 3 ms) preserving eyeball rotations (joints 2 & 3)."""
    if id_base_flat is None or left_eye_pivot is None or right_eye_pivot is None:
      id_base_flat, left_eye_pivot, right_eye_pivot = self._compute_identity_base(identity)

    exp_f32 = np.asarray(expression, dtype=np.float32)
    verts_flat = exp_f32 @ self.exp_basis_2d
    verts_flat += id_base_flat
    verts = verts_flat.reshape(-1, 3)

    if rotations is not None and rotations.shape[0] >= 4:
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

    return verts

  def _eval_posed_head_mesh(
      self,
      identity: np.ndarray,
      expression: np.ndarray,
      rotations: np.ndarray,
      translation: np.ndarray,
  ) -> np.ndarray:
    """Evaluates GNM Head in full camera space using exact GMR parameters."""
    verts = self.gnm_head(
        identity=identity,
        expression=expression,
        rotations=rotations,
        translation=translation,
    )
    return np.asarray(verts, dtype=np.float32)


class TrackingSession:
  """Manages per-client real-time GLR tracking + background async GMR 3D inference."""

  def __init__(self, tracker: GNMHeadTracker) -> None:
    self.tracker = tracker
    self.state = TrackingState(
        local_vertices=tracker.template_vertices.copy(),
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
    """Configures hybrid-mode GMR pacing in Hz (0.0 = uncapped, default 10.0)."""
    clamped = max(0.0, float(max_hz))
    with self._state_lock:
      self.state.max_gmr_hz = clamped

  def close(self) -> None:
    self._stop_event.set()
    self._gmr_event.set()
    if self._gmr_thread.is_alive():
      self._gmr_thread.join(timeout=2.0)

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
      self.state.cached_left_eye_pivot = None
      self.state.cached_right_eye_pivot = None
      self.state.id_cache_updates = 0
      self.state.gmr_ms = 0.0
      self.state.mesh_ms = 0.0
      self.state.gmr_updates = 0
      self.state.last_gmr_enqueue_ts = 0.0
      self.state.epoch += 1
      self.state.mesh_version += 1
      self._pending_gmr = None

  def _enqueue_gmr(
      self, frame_rgb: np.ndarray, box: Any, width: int, height: int
  ) -> None:
    now = time.perf_counter()
    with self._state_lock:
      max_hz = self.state.max_gmr_hz
      if (
          max_hz > 0.0
          and self.state.last_gmr_enqueue_ts > 0.0
          and (now - self.state.last_gmr_enqueue_ts) < (1.0 / max_hz)
      ):
        return
      self.state.last_gmr_enqueue_ts = now
      # Always replace with freshest frame so worker never falls behind.
      self._pending_gmr = (frame_rgb.copy(), box, width, height, self.state.epoch)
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
    roi_gmr = self.tracker.gmr.roi_from_box(box)
    if roi_gmr.is_source_empty or roi_gmr.will_trigger_opencv_error((height, width)):
      return
    intr = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
    with self.tracker._gmr_lock:  # pylint: disable=protected-access
      pred = self.tracker.gmr.predict_from_rois(
          [frame_rgb],
          [roi_gmr],
          camera_to_image=intr.crop([roi_gmr]),
      )
      raw_oxr = self.tracker.openxr.pca_to_openxr(pred.expression[0])

    gmr_ms = (time.perf_counter() - t0) * 1000.0
    new_id = np.asarray(pred.identity[0], dtype=np.float32)
    new_exp = np.asarray(pred.expression[0], dtype=np.float32)
    new_rot = np.asarray(pred.rotations[0], dtype=np.float32)
    new_trans = np.asarray(pred.translation[0], dtype=np.float32)

    with self._state_lock:
      if expected_epoch is not None and self.state.epoch != expected_epoch:
        return
      # Smooth identity heavily (a person's face shape is constant) and expression lightly.
      if self.state.identity is None:
        ema_id = new_id
        ema_exp = new_exp
      else:
        ema_id = 0.85 * self.state.identity + 0.15 * new_id
        ema_exp = 0.25 * self.state.expression + 0.75 * new_exp

      cached_id_vec = self.state.cached_id_vec
      cached_id_base_flat = self.state.cached_id_base_flat
      cached_left_eye_pivot = self.state.cached_left_eye_pivot
      cached_right_eye_pivot = self.state.cached_right_eye_pivot
      id_cache_updates = self.state.id_cache_updates
      cur_epoch = self.state.epoch

    # Evaluate fast BLAS local head mesh outside _state_lock so GLR never stalls.
    t_mesh = time.perf_counter()
    recompute_id = (
        cached_id_base_flat is None
        or cached_id_vec is None
        or id_cache_updates < 10
        or float(np.linalg.norm(ema_id - cached_id_vec)) > 1e-3
    )
    if recompute_id:
      id_base_flat, left_eye_pivot, right_eye_pivot = (
          self.tracker._compute_identity_base(ema_id)  # pylint: disable=protected-access
      )
    else:
      id_base_flat = cached_id_base_flat
      left_eye_pivot = cached_left_eye_pivot
      right_eye_pivot = cached_right_eye_pivot

    local_verts = self.tracker._eval_local_head_mesh(  # pylint: disable=protected-access
        ema_id,
        ema_exp,
        new_rot,
        id_base_flat=id_base_flat,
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
        self.state.cached_left_eye_pivot = left_eye_pivot
        self.state.cached_right_eye_pivot = right_eye_pivot
        self.state.id_cache_updates += 1

      self.state.identity = ema_id
      self.state.expression = ema_exp
      self.state.rotations = new_rot
      self.state.translation = new_trans
      self.state.local_vertices = local_verts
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
  ) -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    """Tracks head & landmarks on one RGB uint8 frame.

    Args:
      frame_rgb: uint8 RGB image (H, W, 3).
      mode: One of 'hybrid' (30-60 FPS GLR+PnP + paced async GMR), 'fast' (GLR+PnP only),
        or 'gmr_sync' (synchronous GLR + GMR per frame).
      last_sent_mesh_version: Client's last received mesh_version; if newer vertices
        are available, returns the float32 [V, 3] vertex array as third element.

    Returns:
      (meta_dict, landmarks_f32_or_none, vertices_f32_or_none)
    """
    t_total = time.perf_counter()
    height, width = frame_rgb.shape[:2]
    intr = camera.PinholeIntrinsics.from_image_sizes([(width, height)])
    K = intr.camera_to_image[0].astype(np.float64)

    # 1. GLR Landmark Detection / Tracking
    t_glr = time.perf_counter()
    with self._state_lock:
      roi = self.state.roi
      sigma_baseline = self.state.sigma_baseline
      max_gmr_hz = self.state.max_gmr_hz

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
              },
              None,
              None,
          )
        roi = self.tracker.glr.roi_from_box(boxes[0])
        detected_fresh = True

      lm_pred = self.tracker.glr.predict_from_image(
          frame_rgb,
          roi=roi,
          refinement_steps=1 if detected_fresh else 0,
      )

    glr_ms = (time.perf_counter() - t_glr) * 1000.0
    coords = np.asarray(lm_pred.image_coordinates[0], dtype=np.float32)
    norm_sigmas = np.asarray(lm_pred.normalized_sigmas[0], dtype=np.float32)
    img_sigmas = np.asarray(lm_pred.image_sigmas[0], dtype=np.float32)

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
          },
          None,
          None,
      )

    median_sigma = float(np.median(norm_sigmas[in_frame]))
    # Reset tracking if uncertainty spikes strongly (face occluded or left frame)
    if sigma_baseline is not None and median_sigma > max(0.06, sigma_baseline * 2.8):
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

    # 2. Trigger GMR (paced async in 'hybrid' or always sync in 'gmr_sync')
    if mode == "hybrid":
      self._enqueue_gmr(frame_rgb, tight_rect, width, height)
    elif mode == "gmr_sync":
      self._run_gmr_once(frame_rgb, tight_rect, width, height)
      with self._state_lock:
        obj_3d = self.state.local_landmark_3d

    # 3. Solve 6-DoF rigid head pose via fast warm-start PnP (80 lowest-sigma landmarks)
    t_pnp = time.perf_counter()
    sigma_scalar = img_sigmas.mean(axis=-1)
    valid_indices = np.flatnonzero(in_frame & np.isfinite(sigma_scalar))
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
      local_verts = (
          self.state.local_vertices.copy()
          if mesh_ver != last_sent_mesh_version and self.state.local_vertices is not None
          else None
      )
      gmr_ms = self.state.gmr_ms
      mesh_ms = self.state.mesh_ms
      gmr_updates = self.state.gmr_updates
      max_gmr_hz = self.state.max_gmr_hz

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
    }
    return payload, landmarks_f32, local_verts
