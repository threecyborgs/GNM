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

"""Reproducible A/B benchmark & MLComputePlan verification suite for GNM Head-Tracking Studio.

Usage:
  python -m head_tracker.benchmark --backends cpu litert-gpu coreml --frames 120 --json bench.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import numpy as np
import psutil

from gnm.prediction.models import catalog
from gnm.prediction.models import oss_model_loaders
from gnm.shape import gnm_numpy
from head_tracker import coreml_converter
from head_tracker.tracker import GNMHeadTracker


def _detect_hardware() -> dict[str, Any]:
  info: dict[str, Any] = {
      "platform": platform.platform(),
      "machine": platform.machine(),
      "python": platform.python_version(),
      "cpu_cores_logical": os.cpu_count(),
      "ram_gb": round(psutil.virtual_memory().total / (1024**3), 1),
  }
  if sys.platform == "darwin":
    info["macos_version"] = platform.mac_ver()[0]
    try:
      chip = subprocess.check_output(
          ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
      ).strip()
      info["chip"] = chip
    except Exception:
      pass
    try:
      sp = subprocess.check_output(
          ["system_profiler", "SPDisplaysDataType"], text=True
      )
      for line in sp.splitlines():
        if "Total Number of Cores" in line:
          info["gpu_cores"] = line.split(":", 1)[1].strip()
          break
    except Exception:
      pass
  return info


def _benchmark_backend(
    backend: str,
    sample_id: str,
    num_frames: int,
    warmup: int,
) -> dict[str, Any]:
  t_init0 = time.perf_counter()
  tracker = GNMHeadTracker(backend=backend)
  init_s = time.perf_counter() - t_init0

  frames = tracker.get_sample_video(sample_id)
  session = tracker.create_session()
  session.set_max_gmr_hz(0.0)  # uncapped concurrent GMR stress test

  last_ver = -1
  for i in range(warmup):
    meta, _, verts = session.process_frame(
        frames[i % len(frames)], mode="hybrid", last_sent_mesh_version=last_ver
    )
    if verts is not None:
      last_ver = meta["mesh_version"]
  time.sleep(0.25)

  parent = psutil.Process(os.getpid())
  children = parent.children(recursive=True)
  all_procs = [parent] + children
  for p in all_procs:
    p.cpu_percent(interval=None)

  glr_ms: list[float] = []
  pnp_ms: list[float] = []
  tot_ms: list[float] = []
  gmr_ms: list[float] = []
  mesh_ms: list[float] = []
  mesh_updates = 0

  t_wall0 = time.perf_counter()
  for k in range(num_frames):
    f = frames[(k + warmup) % len(frames)]
    meta, _, verts = session.process_frame(
        f, mode="hybrid", last_sent_mesh_version=last_ver
    )
    glr_ms.append(float(meta.get("glr_ms", 0.0)))
    pnp_ms.append(float(meta.get("pnp_ms", 0.0)))
    tot_ms.append(float(meta.get("total_ms", 0.0)))
    if meta.get("gmr_ms", 0.0) > 0.0:
      gmr_ms.append(float(meta["gmr_ms"]))
    if meta.get("mesh_ms", 0.0) > 0.0:
      mesh_ms.append(float(meta["mesh_ms"]))
    if verts is not None:
      last_ver = meta["mesh_version"]
      mesh_updates += 1
  wall_s = time.perf_counter() - t_wall0

  # Sample CPU% & RSS across main + worker processes
  proc_stats = []
  total_rss_mb = 0.0
  total_cpu_pct = 0.0
  for idx, p in enumerate(all_procs):
    try:
      rss = p.memory_info().rss / (1024**2)
      cpu = p.cpu_percent(interval=None)
      label = "main" if idx == 0 else f"worker_{idx}"
      proc_stats.append({"role": label, "pid": p.pid, "rss_mb": round(rss, 1), "cpu_pct": round(cpu, 1)})
      total_rss_mb += rss
      total_cpu_pct += cpu
    except Exception:
      pass

  main_mesh_ms = 0.0 if tracker._coreml_gmr_worker is not None else float(np.median(mesh_ms) if mesh_ms else 0.0)  # pylint: disable=protected-access
  accel = tracker.accelerator
  session.close()
  tracker.close()

  return {
      "backend_arg": backend,
      "accelerator": accel,
      "init_s": round(init_s, 2),
      "frames": num_frames,
      "wall_s": round(wall_s, 3),
      "e2e_fps": round(num_frames / max(wall_s, 1e-6), 1),
      "mesh_updates": mesh_updates,
      "gmr_hz": round(mesh_updates / max(wall_s, 1e-6), 1),
      "glr_p50_ms": round(float(np.percentile(glr_ms, 50)), 2),
      "glr_p95_ms": round(float(np.percentile(glr_ms, 95)), 2),
      "glr_p99_ms": round(float(np.percentile(glr_ms, 99)), 2),
      "pnp_p50_ms": round(float(np.percentile(pnp_ms, 50)), 2),
      "total_p50_ms": round(float(np.percentile(tot_ms, 50)), 2),
      "total_p95_ms": round(float(np.percentile(tot_ms, 95)), 2),
      "gmr_p50_ms": round(float(np.percentile(gmr_ms, 50)), 1) if gmr_ms else 0.0,
      "gmr_p95_ms": round(float(np.percentile(gmr_ms, 95)), 1) if gmr_ms else 0.0,
      "worker_mesh_p50_ms": round(float(np.percentile(mesh_ms, 50)), 2) if mesh_ms else 0.0,
      "main_mesh_p50_ms": round(main_mesh_ms, 2),
      "total_rss_mb": round(total_rss_mb, 1),
      "total_cpu_pct": round(total_cpu_pct, 1),
      "processes": proc_stats,
  }


def _verify_compute_plan() -> dict[str, int] | None:
  if sys.platform != "darwin" or platform.machine().lower() != "arm64":
    return None
  try:
    glr_spec = catalog.get_landmark_model_spec(
        version=gnm_numpy.GNMMajorVersion.V4,
        variant=gnm_numpy.GNMVariant.HEAD,
        preset=catalog.LandmarkModelPreset.EDGE_XXS,
    )
    glr_dir = oss_model_loaders.resolve_remote_checkpoint_dir(glr_spec)
    fused_pkg = coreml_converter.get_or_convert_glr_ane_fused(Path(glr_dir) / "model.tflite")
    return coreml_converter.inspect_mlcompute_plan(fused_pkg)
  except Exception as exc:
    return {"error": str(exc)}  # type: ignore[dict-item]


def main() -> None:
  parser = argparse.ArgumentParser(description="Reproducible GNM Head-Tracking Studio benchmark.")
  parser.add_argument(
      "--backends",
      nargs="+",
      default=["cpu", "litert-gpu", "coreml"],
      choices=("cpu", "litert-gpu", "coreml", "auto"),
      help="Backends to benchmark sequentially.",
  )
  parser.add_argument("--sample", default="video/set_01/clip_01.mp4", help="Bundled sample video ID.")
  parser.add_argument("--frames", type=int, default=120, help="Timed steady-state frames per backend.")
  parser.add_argument("--warmup", type=int, default=12, help="Warmup frames per backend.")
  parser.add_argument("--json", type=Path, default=None, help="Optional path to save JSON results.")
  args = parser.parse_args()

  hw = _detect_hardware()
  print("=== Hardware & Environment ===")
  for k, v in hw.items():
    print(f"  {k}: {v}")

  results: list[dict[str, Any]] = []
  for be in args.backends:
    print(f"\n--- Benchmarking backend={be} ({args.frames} frames, uncapped concurrent GMR) ---")
    try:
      res = _benchmark_backend(be, args.sample, args.frames, args.warmup)
      results.append(res)
      print(
          f"  [{res['accelerator']}] E2E={res['e2e_fps']} FPS | GLR p50/p95={res['glr_p50_ms']}/{res['glr_p95_ms']} ms "
          f"| GMR p50={res['gmr_p50_ms']} ms ({res['gmr_hz']} Hz) | MainMesh={res['main_mesh_p50_ms']} ms "
          f"| WorkerMesh={res['worker_mesh_p50_ms']} ms | RSS={res['total_rss_mb']} MB | CPU={res['total_cpu_pct']}%"
      )
    except Exception as exc:
      print(f"  Skipped backend={be}: {exc}")

  plan = _verify_compute_plan()
  if plan is not None:
    print(f"\n=== CoreML MLComputePlan (GLR edge_xxs fused) ===\n  {plan}")

  report = {
      "hardware": hw,
      "sample": args.sample,
      "frames": args.frames,
      "warmup": args.warmup,
      "results": results,
      "glr_compute_plan": plan,
  }
  if args.json is not None:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved JSON report -> {args.json}")


if __name__ == "__main__":
  main()
