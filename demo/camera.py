"""The board's USB webcam: one thread keeps the latest frame, for the live preview (MJPEG) and the scans."""

from __future__ import annotations

import io
import threading
import time

from PIL import Image


class Camera:
    """A V4L2 webcam read through OpenCV. ``available`` is False if there is no camera or no OpenCV."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.frame: Image.Image | None = None
        self.available = False
        self._lock = threading.Lock()
        if index < 0:
            return
        try:
            import cv2
        except ImportError:
            return
        self._cv2 = cv2
        self._capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self._capture.isOpened():
            return
        self._capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # USB 2: MJPEG for HD at 30 fps
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.available = True
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while True:
            ok, frame = self._capture.read()
            if not ok:
                time.sleep(0.2)
                continue
            image = Image.fromarray(self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB))
            with self._lock:
                self.frame = image

    def snapshot(self) -> Image.Image | None:
        with self._lock:
            return self.frame.copy() if self.frame is not None else None

    def mjpeg(self, fps: float = 12, max_side: int = 960):
        """multipart/x-mixed-replace chunks for an <img> tag: the browser draws the scanner on top."""
        while True:
            frame = self.snapshot()
            if frame is not None:
                frame.thumbnail((max_side, max_side))
                buffer = io.BytesIO()
                frame.save(buffer, "JPEG", quality=75)
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buffer.getvalue() + b"\r\n"
            time.sleep(1 / fps)
