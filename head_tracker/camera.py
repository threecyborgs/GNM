"""Low-latency native macOS / OpenCV camera capture with zero buffer lag."""

from __future__ import annotations

import logging
import sys
import threading
import time

import cv2
import numpy as np

logger = logging.getLogger("head_tracker.camera")


class CameraUnavailableError(RuntimeError):
  """Raised when the native camera cannot be opened or produces no frames."""


class NativeCamera:
  """Background-threaded OpenCV camera that always retains only the freshest RGB frame.

  Using a dedicated grabber thread drains the OS/OpenCV capture queue continuously so
  consumers always receive the most recent frame with zero accumulated buffer latency.
  All ``cv2.VideoCapture`` calls (open, read, release) stay confined to the grabber
  thread to avoid cross-thread AVFoundation issues on macOS.
  """

  def __init__(
      self,
      device_index: int = 0,
      width: int = 640,
      height: int = 480,
      fps: int = 30,
  ) -> None:
    self.device_index = device_index
    self.width = width
    self.height = height
    self.fps = fps

    self._cond = threading.Condition()
    self._stop_event = threading.Event()
    self._ready_event = threading.Event()
    self._thread: threading.Thread | None = None

    self._latest_frame: np.ndarray | None = None
    self._frame_seq: int = 0
    self._stopped_flag: bool = True
    self._error: str | None = None

  @property
  def is_running(self) -> bool:
    return (
        self._thread is not None
        and self._thread.is_alive()
        and not self._stop_event.is_set()
        and not self._stopped_flag
    )

  def start(self, timeout: float = 2.0) -> None:
    """Opens the camera and waits up to ``timeout`` seconds for the first RGB frame."""
    if self.is_running:
      return

    self._stop_event.clear()
    self._ready_event.clear()
    with self._cond:
      self._latest_frame = None
      self._frame_seq = 0
      self._stopped_flag = False
      self._error = None

    self._thread = threading.Thread(
        target=self._grab_loop,
        name=f"gnm-native-cam-{self.device_index}",
        daemon=True,
    )
    self._thread.start()

    if not self._ready_event.wait(timeout=timeout):
      self.stop(join_timeout=0.3)
      raise CameraUnavailableError(
          f"Native camera (device {self.device_index}) delivered no frame within "
          f"{timeout:.1f}s. Check macOS Camera permissions for your terminal."
      )

    if self._error is not None:
      err = self._error
      self.stop(join_timeout=0.5)
      raise CameraUnavailableError(err)

  def _open_capture(self) -> cv2.VideoCapture:
    if sys.platform == "darwin" and hasattr(cv2, "CAP_AVFOUNDATION"):
      return cv2.VideoCapture(self.device_index, cv2.CAP_AVFOUNDATION)
    return cv2.VideoCapture(self.device_index)

  def _grab_loop(self) -> None:
    cap: cv2.VideoCapture | None = None
    first_frame_received = False
    consecutive_failures = 0

    try:
      cap = self._open_capture()
      if self._stop_event.is_set():
        return
      if not cap.isOpened():
        self._error = (
            f"Could not open native camera device {self.device_index} "
            "(no camera found or macOS Camera permission denied)."
        )
        self._ready_event.set()
        return

      cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
      cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
      cap.set(cv2.CAP_PROP_FPS, float(self.fps))
      cap.set(cv2.CAP_PROP_BUFFERSIZE, 1.0)

      while not self._stop_event.is_set():
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
          consecutive_failures += 1
          if not first_frame_received and consecutive_failures >= 60:
            self._error = (
                f"Native camera device {self.device_index} opened but returned empty "
                "frames (check macOS Camera permissions)."
            )
            self._ready_event.set()
            return
          self._stop_event.wait(0.005)
          continue

        consecutive_failures = 0
        if frame.ndim == 2:
          rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.shape[2] == 4:
          rgb = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
        else:
          rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        with self._cond:
          self._latest_frame = rgb
          self._frame_seq += 1
          self._cond.notify_all()

        if not first_frame_received:
          first_frame_received = True
          actual_h, actual_w = rgb.shape[:2]
          logger.info(
              "NativeCamera device %d started (%dx%d)",
              self.device_index,
              actual_w,
              actual_h,
          )
          self._ready_event.set()
    except Exception as exc:  # pylint: disable=broad-exception-caught
      logger.warning("NativeCamera grab loop failed: %s", exc)
      if not first_frame_received:
        self._error = f"Native camera error: {exc}"
        self._ready_event.set()
    finally:
      if cap is not None:
        try:
          cap.release()
        except Exception:  # pylint: disable=broad-exception-caught
          pass
      with self._cond:
        self._stopped_flag = True
        self._cond.notify_all()
      self._ready_event.set()

  def get_latest_frame(
      self,
      last_seq: int = -1,
      timeout: float = 0.5,
  ) -> tuple[np.ndarray | None, int]:
    """Blocks until a frame newer than ``last_seq`` is available, or ``timeout`` elapses.

    Returns:
      ``(rgb_frame, seq)`` if a newer frame is ready, otherwise ``(None, last_seq)``.
    """
    deadline = time.monotonic() + timeout
    with self._cond:
      while (
          self._frame_seq <= last_seq
          and not self._stop_event.is_set()
          and not self._stopped_flag
      ):
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
          return None, last_seq
        self._cond.wait(timeout=remaining)

      if self._frame_seq > last_seq and self._latest_frame is not None:
        return self._latest_frame, self._frame_seq
      return None, last_seq

  def stop(self, join_timeout: float = 2.0) -> None:
    """Stops the grabber thread and releases the camera cleanly."""
    self._stop_event.set()
    with self._cond:
      self._cond.notify_all()
    thread = self._thread
    if (
        thread is not None
        and thread.is_alive()
        and threading.current_thread() is not thread
    ):
      thread.join(timeout=join_timeout)
    self._thread = None
    with self._cond:
      self._latest_frame = None
      self._stopped_flag = True

  def __enter__(self) -> "NativeCamera":
    self.start()
    return self

  def __exit__(self, _exc_type, _exc_val, _exc_tb) -> None:
    self.stop()
