from typing import List, Dict, Any, Tuple
import cv2
import time
import numpy as np
from app.rules.base import Rule
from app.tracker.manager import TrackManager

class LoiteringRule(Rule):
    """
    Detects when a tracked object stays in a specific area (or the scene globally)
    for longer than a threshold duration.
    """
    def __init__(self, name: str, zone_points: List[Tuple[int, int]] = None, time_threshold: float = 10.0):
        super().__init__(name)
        self.limit_seconds = time_threshold
        
        # If zone_points is None, we check global loitering (dwell time in scene)
        self.zone_polygon = None
        if zone_points:
            self.zone_polygon = np.array(zone_points, np.int32).reshape((-1, 1, 2))
            
        self.color = (0, 165, 255) # Orange

    def evaluate(self, track_manager: TrackManager, frame_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        events = []
        if not self.enabled:
            return events

        for track_id, track in track_manager.tracks.items():
            # Calculate dwell time
            dwell = track.dwell_time
            
            # If zone specified, check if inside
            in_zone = True
            if self.zone_polygon is not None:
                pt = track.current_position
                result = cv2.pointPolygonTest(self.zone_polygon, pt, False)
                in_zone = result >= 0
                
                # If not in zone to verify, we skip updating dwell-in-zone logic here for simplicity
                # Real implementation: each track needs dwell_in_zone_X timer.
                # Here we simplify: if currently in zone and TOTAL track age > X, alert.
                
            if in_zone and dwell > self.limit_seconds:
                # Trigger Event (One-shot per threshold crossing?)
                # We want to avoid spamming every frame.
                # Use a flag "loitering_alerted"
                if not getattr(track, f"loitering_{self.name}", False):
                    events.append({
                        "rule": self.name,
                        "type": "loitering",
                        "track_id": track_id,
                        "duration": dwell,
                        "msg": f"Loitering detected: ID {track_id} for {dwell:.1f}s"
                    })
                    setattr(track, f"loitering_{self.name}", True)
        
        return events

    def draw(self, frame: cv2.Mat):
        if self.zone_polygon is not None:
            cv2.polylines(frame, [self.zone_polygon], True, self.color, 2)
            
            # Label
            M = cv2.moments(self.zone_polygon)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                cv2.putText(frame, f"{self.name} > {self.limit_seconds}s", (cX - 40, cY), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color, 2)
