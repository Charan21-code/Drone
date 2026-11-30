"""
Zero-Lag Threaded Video Capture for Raspberry Pi
Constantly flushes camera buffers in a background thread to prevent latency accumulation.
Supports OpenCV V4L2/USB (/dev/video0), PiCamera2, RTSP, and local video files.
"""

import time
import threading
from typing import Optional, Tuple
import numpy as np
import cv2


class ThreadedCamera:
    """
    Decoupled threaded camera grabber.
    Ensures zero buffer lag so inference always receives the most recent frame.
    """

    def __init__(self, source=0, width: int = 1280, height: int = 720, target_fps: float = 30.0):
        self.source = source
        self.target_width = width
        self.target_height = height
        self.target_fps = target_fps

        self.cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._latest_frame: Optional[np.ndarray] = None
        self._frame_idx: int = 0
        self._last_served_idx: int = -1
        self._last_frame_time: float = 0.0
        self._finished: bool = False
        self.is_video_file = isinstance(source, str) and not source.startswith("rtsp://") and not source.startswith("http://")

        self._init_source()

    def _init_source(self):
        src = int(self.source) if (isinstance(self.source, str) and self.source.isdigit()) else self.source
        self.cap = cv2.VideoCapture(src)

        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open camera source: {self.source}")

        if not self.is_video_file:
            # Gently set resolution request
            try:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            except Exception:
                pass

        # Test-read first frame to ensure driver and hardware capture are active
        ret, initial_frame = self.cap.read()
        if ret and initial_frame is not None:
            self._latest_frame = initial_frame
            self._frame_idx = 1
            self.actual_width = initial_frame.shape[1]
            self.actual_height = initial_frame.shape[0]
        else:
            self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.target_width
            self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.target_height

        raw_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.actual_fps = raw_fps if (raw_fps and raw_fps > 0) else self.target_fps
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.is_video_file else -1

    def start(self):
        """Starts background frame polling thread for live cameras."""
        if self._running:
            return
        self._running = True
        self._finished = False
        # For video files, we read sequentially on demand in read_latest()
        # to prevent skipping frames during offline benchmark evaluation.
        if not self.is_video_file:
            self._thread = threading.Thread(target=self._update, daemon=True, name="Camera-Grabber")
            self._thread.start()

    def _update(self):
        fail_count = 0
        while self._running:
            if not self.cap or not self.cap.isOpened():
                time.sleep(0.01)
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                fail_count += 1
                if fail_count == 1 or fail_count % 150 == 0:
                    print(f"[Camera] Warning: cap.read() returned empty frame on source {self.source}")
                time.sleep(0.02)
                continue

            fail_count = 0
            with self._lock:
                self._latest_frame = frame
                self._frame_idx += 1
                self._last_frame_time = time.time()

    def read_latest(self) -> Tuple[bool, Optional[np.ndarray], int, float]:
        """
        Retrieves frame.
        - For live cameras: returns the freshest available frame with zero buffer lag.
        - For video files: reads sequentially so no frames are dropped during evaluation.
        Returns (has_frame, frame, frame_idx, timestamp)
        """
        if self.is_video_file:
            if not self.cap or not self.cap.isOpened():
                return False, None, self._frame_idx, time.time()
            ret, frame = self.cap.read()
            if not ret:
                self._finished = True
                return False, None, self._frame_idx, time.time()
            self._frame_idx += 1
            return True, frame, self._frame_idx, time.time()

        with self._lock:
            if self._finished and self._last_served_idx >= self._frame_idx:
                return False, None, self._frame_idx, self._last_frame_time

            if self._latest_frame is None:
                return False, None, self._frame_idx, self._last_frame_time

            self._last_served_idx = self._frame_idx
            return True, self._latest_frame.copy(), self._frame_idx, self._last_frame_time

    def is_alive(self) -> bool:
        if self.is_video_file:
            return not self._finished
        with self._lock:
            if self._finished and self._last_served_idx >= self._frame_idx:
                return False
            return self._running or not self._finished

    def stop(self):
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.cap:
            self.cap.release()
