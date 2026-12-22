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

"""CLI launcher for GNM Head-Tracking Studio."""

from __future__ import annotations

import argparse
import os
import threading
import time
import urllib.request
import webbrowser

import uvicorn

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _open_when_ready(url: str) -> None:
  health_url = f"{url}/api/health"
  for _ in range(120):
    try:
      with urllib.request.urlopen(health_url, timeout=1.0) as resp:
        if resp.status == 200:
          webbrowser.open(url)
          return
    except Exception:
      pass
    time.sleep(0.5)


def main() -> None:
  parser = argparse.ArgumentParser(description="Launch GNM Head-Tracking Studio.")
  parser.add_argument("--host", default="127.0.0.1", help="Host address to bind.")
  parser.add_argument("--port", type=int, default=8765, help="Port to listen on.")
  parser.add_argument(
      "--backend",
      choices=("auto", "coreml", "litert-gpu", "cpu"),
      default=None,
      help="Force inference backend (default: auto).",
  )
  parser.add_argument(
      "--open",
      action="store_true",
      help="Automatically open the Studio UI in your default browser once ready.",
  )
  parser.add_argument(
      "--allow-remote-cam",
      action="store_true",
      help="Allow native server camera capture when bound to a non-loopback host.",
  )
  args = parser.parse_args()

  if args.backend is not None:
    os.environ["GNM_BACKEND"] = args.backend
  os.environ["GNM_BIND_HOST"] = args.host
  os.environ["GNM_BIND_PORT"] = str(args.port)
  os.environ["GNM_ALLOW_REMOTE_CAM"] = "1" if args.allow_remote_cam else "0"

  display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
  url = f"http://{display_host}:{args.port}"
  print(f"\n  GNM Head-Tracking Studio -> {url}")
  if args.host not in _LOOPBACK_HOSTS and not args.allow_remote_cam:
    print(
        "  [security] Non-loopback host detected: server-side native camera is disabled "
        "(pass --allow-remote-cam to override)."
    )
  print("  First launch downloads Google GNM checkpoints & compiles CoreML cache into ~/.cache/gnm\n")

  if args.open:
    threading.Thread(target=_open_when_ready, args=(url,), daemon=True).start()

  uvicorn.run("head_tracker.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
  main()
