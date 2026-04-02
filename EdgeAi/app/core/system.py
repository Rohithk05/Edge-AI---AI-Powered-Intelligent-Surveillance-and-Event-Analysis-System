import time
import signal
import sys
import logging
from typing import List

from app.core.config import cfg
from app.ingestion.video_stream import VideoStream
from app.inference.detector import ObjectDetector
from app.tracker.manager import TrackManager
from app.rules.base import Rule
from app.rules.line_crossing import LineCrossingRule
from app.rules.zone_intrusion import ZoneIntrusionRule
from app.rules.loitering import LoiteringRule
from app.rules.loitering import LoiteringRule
from app.rules.crowd import CrowdDensityRule
from app.rules.unattended import UnattendedObjectRule
from app.privacy.anonymizer import PrivacyFilter
from app.integration.dispatcher import EventDispatcher
from app.core.alarm import trigger_alarm
import cv2
import threading

logger = logging.getLogger("EdgeAI")

class SurveillanceSystem:
    """
    The main application controller. 
    Manages the lifecycle of all components and the main execution loop.
    """
    def __init__(self):
        self.running = False
        self.thread = None
        self.latest_frame = None # For UI Stream
        self.current_fps = 0.0
        self.start_time = 0.0
        
        # Alarm State
        self.last_alarm_time = 0
        self.occupancy_threshold = cfg.get("occupancy_threshold", 5)
        self.enable_beep = cfg.get("enable_beep", False)

        self._init_components()
        self._setup_signal_handlers()

    def _init_components(self):
        logger.info("Initializing Edge AI System...")
        
        # 1. Ingestion
        self.stream = VideoStream()
        
        # 2. Inference
        self.detector = ObjectDetector()
        
        # 3. Tracking
        self.tracker = TrackManager()
        
        # 4. Rules (Loaded from Config)
        self.rules: List[Rule] = []
        self._load_rules()
        
        # 5. Privacy
        self.privacy_enabled = cfg.get("privacy", {}).get("enabled", False)
        if self.privacy_enabled:
            method = cfg["privacy"].get("method", "gaussian")
            k_size = cfg["privacy"].get("kernel_size", 31)
            self.privacy_filter = PrivacyFilter(method, k_size)
            
        # 6. Integration
        self.dispatcher = EventDispatcher()
        
        logger.info("All components initialized successfully.")

    def _load_rules(self):
        r_cfg = cfg.get("rules", {})
        
        # Line Crossing
        if r_cfg.get("line_crossing", {}).get("enabled"):
            lc = r_cfg["line_crossing"]
            self.rules.append(LineCrossingRule(lc["name"], tuple(lc["p1"]), tuple(lc["p2"])))
            
        # Zone Intrusion
        if r_cfg.get("zone_intrusion", {}).get("enabled"):
            zi = r_cfg["zone_intrusion"]
            self.rules.append(ZoneIntrusionRule(zi["name"], zi["points"]))
            
        # Loitering
        if r_cfg.get("loitering", {}).get("enabled"):
            lo = r_cfg["loitering"]
            self.rules.append(LoiteringRule(lo["name"], time_threshold=lo["time_threshold"]))
            
        # Crowd Analysis
        if r_cfg.get("crowd_analysis", {}).get("enabled"):
            ca = r_cfg["crowd_analysis"]
            self.rules.append(CrowdDensityRule(
                ca["name"], 
                ca["max_density"], 
                ca["dispersion_threshold"], 
                ca["abnormal_velocity"], 
                ca["points"]
            ))

        # Unattended Object
        if r_cfg.get("unattended_object", {}).get("enabled"):
            uo = r_cfg["unattended_object"]
            self.rules.append(UnattendedObjectRule(
                uo["name"], 
                float(uo["time_threshold"]), 
                float(uo["distance_threshold"])
            ))
            
        logger.info(f"Loaded {len(self.rules)} active rules.")

    def _setup_signal_handlers(self):
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, sig, frame):
        logger.info("Shutdown signal received.")
        self.stop()

    def start(self):
        """Blocking Start (for CLI usage)"""
        self.stream.start()
        self.running = True
        self.start_time = time.time()
        logger.info("System Started. Processing stream...")
        self._loop()

    def start_in_thread(self):
        """Non-Blocking Start (for API usage)"""
        if self.running:
            return
        
        self.stream.start()
        self.running = True
        self.start_time = time.time()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        logger.info("System Started in Background Thread.")

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join()

    def _loop(self):
        while self.running:
            loop_start = time.time()
            try:
                # A. Ingest
                frame = self.stream.read()
                if frame is None:
                    time.sleep(0.01)
                    continue

                # B. Inference (with auto-tracking)
                detections = self.detector.detect(frame, track=True)
                
                # C. Update Track State
                self.tracker.update(detections)
                
                # Alarm Check
                if self.enable_beep:
                    try:
                        # Count active people
                        if isinstance(self.tracker.tracks, dict):
                            # Dict based tracker
                            count = len([t for t in self.tracker.tracks.values() if getattr(t, 'label', 'person') == 'person'])
                        else:
                            # List based tracker
                            count = len([t for t in self.tracker.tracks if getattr(t, 'label', 'person') == 'person'])
                            
                        if count > self.occupancy_threshold:
                            now = time.time()
                            # 10s cooldown
                            if now - self.last_alarm_time > 10.0:
                                trigger_alarm(count, self.occupancy_threshold)
                                self.last_alarm_time = now
                    except Exception as e:
                        logger.error(f"Alarm logic error: {e}")

                # D. Evaluate Rules
                frame_shape = frame.shape[:2]
                for rule in self.rules:
                    events = rule.evaluate(self.tracker, frame_shape)
                    for event in events:
                        self.dispatcher.dispatch(event)

                # E. Visualization & Privacy
                display_frame = frame.copy()
                
                # Apply Privacy
                if self.privacy_enabled:
                    display_frame = self.privacy_filter.apply(display_frame, detections)
                
                # Draw Analytics
                display_frame = self.detector.annotate_frame(display_frame, detections)
                for rule in self.rules:
                    rule.draw(display_frame)
                
                # Update State for UI
                self.latest_frame = display_frame
                
                # Calculate FPS
                self.current_fps = 1.0 / (time.time() - loop_start)

                # CLI Window (Optional, if running headless set display: enabled: false)
                if cfg["display"]["enabled"]:
                    cv2.imshow(cfg["display"]["window_name"], display_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        self.stop()

            except Exception as e:
                logger.error(f"Error in main loop: {e}", exc_info=True)
                # In prod, we might restart the loop or component
                time.sleep(1.0)
                
        self._cleanup()

    def _cleanup(self):
        logger.info("Cleaning up resources...")
        self.stream.stop()
        self.dispatcher.close()
        cv2.destroyAllWindows()
        logger.info("Shutdown Complete.")
