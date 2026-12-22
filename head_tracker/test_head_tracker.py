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

"""Lightweight unit & smoke tests for GNM Head-Tracking Studio."""

from __future__ import annotations

import json
import struct

import numpy as np

from head_tracker import glr_worker
from head_tracker import gmr_worker
from head_tracker import server


def test_ws_origin_validation() -> None:
  assert server._is_allowed_ws_origin(None, "127.0.0.1:8765")
  assert server._is_allowed_ws_origin("http://127.0.0.1:8765", "127.0.0.1:8765")
  assert server._is_allowed_ws_origin("http://localhost:8765", "127.0.0.1:8765")
  assert not server._is_allowed_ws_origin("https://evil.example", "127.0.0.1:8765")
  assert not server._is_allowed_ws_origin("http://127.0.0.1:9999", "127.0.0.1:8765")
  assert not server._is_allowed_ws_origin("javascript:alert(1)", "127.0.0.1:8765")


def test_pack_ws_packet_alignment_and_int16_roundtrip() -> None:
  rng = np.random.default_rng(0)
  lm = rng.uniform(0.0, 1.0, (729, 3)).astype(np.float32)
  verts = rng.uniform(-0.3, 0.3, (17821, 3)).astype(np.float32)
  verts[0, 0] = np.nan  # ensure NaN guard prevents cast warning

  pkt = server._pack_ws_packet({"detected": True}, lm, verts, b"\xff\xd8\xff", verts_fmt="i16")
  j_len, lm_len, v_len, img_len = struct.unpack_from("<IIII", pkt, 0)
  assert j_len % 4 == 0
  assert lm_len == 729 * 3 * 4
  assert v_len == 17821 * 3 * 2
  assert img_len == 3

  meta = json.loads(pkt[16 : 16 + j_len].decode("utf-8"))
  assert meta["verts_fmt"] == "i16"
  assert meta["verts_scale"] == gmr_worker.VERTS_I16_SCALE

  v_off = 16 + j_len + lm_len
  deq = np.frombuffer(pkt[v_off : v_off + v_len], dtype="<i2").astype(np.float32) / meta["verts_scale"]
  deq = deq.reshape(-1, 3)
  assert np.isfinite(deq).all()
  # Max quantization error for valid vertices <= 0.5 / 40000 m = 0.0125 mm
  max_err_mm = np.abs(deq[1:] - verts[1:]).max() * 1000.0
  assert max_err_mm <= 0.013


def test_pack_ws_packet_prequantized_bytes_passthrough() -> None:
  raw_i16 = np.array([0, 4000, -4000], dtype="<i2").tobytes()
  pkt_i16 = server._pack_ws_packet({"detected": True}, None, raw_i16, None, verts_fmt="i16")
  j_len, _, v_len, _ = struct.unpack_from("<IIII", pkt_i16, 0)
  assert v_len == len(raw_i16)
  assert pkt_i16[16 + j_len : 16 + j_len + v_len] == raw_i16

  pkt_f32 = server._pack_ws_packet({"detected": True}, None, raw_i16, None, verts_fmt="f32")
  j_len, _, v_len, _ = struct.unpack_from("<IIII", pkt_f32, 0)
  assert v_len == 12
  arr = np.frombuffer(pkt_f32[16 + j_len : 16 + j_len + v_len], dtype="<f4")
  np.testing.assert_allclose(arr, np.array([0.0, 0.1, -0.1], dtype=np.float32), atol=1e-5)


def test_glr_postprocess_contraction_and_variance() -> None:
  raw_xy = np.zeros((1, 729, 2), dtype=np.float32)
  raw_xy[0, 0] = [0.0, 0.0]
  raw_xy[0, 1] = [1.0, -1.0]
  raw_xy[0, 2] = [1.5, -1.5]
  log_var = np.full((1, 729, 1), -4.0, dtype=np.float32)

  coords, variances = glr_worker._postprocess_glr_outputs(raw_xy, log_var)
  assert coords.shape == (729, 2)
  assert variances.shape == (729,)
  np.testing.assert_allclose(coords[0], [223.5, 223.5], atol=1e-4)
  np.testing.assert_allclose(coords[1], [447.0, 0.0], atol=1e-4)
  # For x=1.5 (>1): sign(1.5)/(2 - 1.5) = +2.0 -> (2+1)*223.5 = 670.5
  np.testing.assert_allclose(coords[2], [670.5, -223.5], atol=1e-3)
  np.testing.assert_allclose(variances[0], np.exp(-4.0) * 50176.0, rtol=1e-5)


def test_safe_rotmats_and_rodrigues() -> None:
  eye = np.broadcast_to(np.eye(3, dtype=np.float32), (4, 3, 3)).copy()
  rv = gmr_worker._safe_rotmats_to_rotvecs(eye)
  assert rv is not None and rv.shape == (4, 3)
  np.testing.assert_allclose(rv, 0.0, atol=1e-6)

  bad = eye.copy()
  bad[0, 0, 0] = np.nan
  assert gmr_worker._safe_rotmats_to_rotvecs(bad) is None
  assert gmr_worker.rodrigues_f32(np.array([np.nan, 0.0, 0.0], dtype=np.float32)) is None
  r = gmr_worker.rodrigues_f32(np.array([0.0, 0.0, np.pi / 2], dtype=np.float32))
  assert r is not None
  np.testing.assert_allclose(r @ r.T, np.eye(3, dtype=np.float32), atol=1e-5)
