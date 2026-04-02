import cv2
import time
import threading
from typing import Optional
from app.core.config import cfg

class VideoStream:
    """
    Handles video ingestion from webcam, file, or RTSP stream.
    Uses a separate thread for reading frames to prevent I/O blocking.
    """
    def __init__(self):
        self.source = cfg["input"]["source"]
        self.running = False
        self.lock = threading.Lock()
        self.frame = None
        self.cap = cv2.VideoCapture(self.source)
        
        # Set resolution if webcam
        if isinstance(self.source, int):
            width, height = cfg["system"]["resolution"]
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.source}")

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        print(f"[INFO] Video stream started from source: {self.source}")

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.running = False
                break
            
            with self.lock:
                self.frame = frame
            
            # Small sleep to prevent CPU hogging on static files, 
            # but usually we want to go as fast as possible for real-time.
            # time.sleep(0.001) 

    def read(self) -> Optional[cv2.Mat]:
        """Returns the latest available frame."""
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join()
        self.cap.release()
        print("[INFO] Video stream stopped.")
