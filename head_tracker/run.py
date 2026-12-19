"""CLI launcher for GNM Head-Tracking Studio."""

from __future__ import annotations

import argparse
import uvicorn


def main() -> None:
  parser = argparse.ArgumentParser(description="Launch GNM Head-Tracking Studio.")
  parser.add_argument("--host", default="127.0.0.1", help="Host address to bind.")
  parser.add_argument("--port", type=int, default=8765, help="Port to listen on.")
  args = parser.parse_args()
  uvicorn.run("head_tracker.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
  main()
