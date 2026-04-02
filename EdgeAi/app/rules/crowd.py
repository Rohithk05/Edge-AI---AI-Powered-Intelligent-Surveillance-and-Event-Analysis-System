from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
from app.rules.base import Rule
from app.tracker.manager import TrackManager

class CrowdDensityRule(Rule):
    """
    Detects crowd accumulation, rapid dispersion, and abnormal group motion.
    """
    def __init__(self, name: str, max_density: int, dispersion_threshold: int, 
                 abnormal_velocity: float, points: List[Tuple[int, int]]):
        super().__init__(name)
        self.max_density = max_density
        self.dispersion_threshold = dispersion_threshold
        self.abnormal_velocity = abnormal_velocity
        
        self.polygon = np.array(points, np.int32).reshape((-1, 1, 2))
        self.color = (0, 165, 255) # Orange
        
        # State
        self.previous_count = 0
        self.current_count = 0 
        self.frame_counter = 0

    def evaluate(self, track_manager: TrackManager, frame_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        events = []
        if not self.enabled:
            return events

        # 1. Count people in zone
        curr_people_tracks = []
        for track_id, track in track_manager.tracks.items():
            if track.class_id != 0: # Only count people
                continue
                
            pt = track.current_position
            if cv2.pointPolygonTest(self.polygon, pt, False) >= 0:
                curr_people_tracks.append(track)
        
        count = len(curr_people_tracks)
        self.current_count = count
        
        # 2. Check Density Threshold
        if count > self.max_density:
            # Throttle alerts? For now, we emit every frame or maybe throttle at dispatcher level.
            # We'll rely on the UI/Dispatcher to deduplicate if needed.
            events.append({
                "rule": self.name,
                "type": "crowd_density",
                "track_id": -1, # Global event
                "count": count,
                "severity": "warning",
                "msg": f"Crowd density detected: {count} people in {self.name}"
            })

        # 3. Check Dispersion (Sudden Drop)
        # We check this every frame, but maybe should smooth it?
        # If count drops by X in 1 frame, it's weird. Better to check over N frames.
        # But for MVP, simple diff is okay if tracker is stable.
        if (self.previous_count - count) >= self.dispersion_threshold:
             events.append({
                "rule": self.name,
                "type": "crowd_dispersion",
                "track_id": -1,
                "count": count,
                "severity": "critical",
                "msg": f"Sudden crowd dispersion detected! Dropped by {self.previous_count - count}"
            })
            
        # 4. Abnormal Motion (High Velocity)
        # Avg velocity of crowd > threshold
        if count > 0:
            avg_vel = sum([t.velocity for t in curr_people_tracks]) / count
            if avg_vel > self.abnormal_velocity:
                events.append({
                    "rule": self.name,
                    "type": "abnormal_motion",
                    "track_id": -1,
                    "count": count,
                    "severity": "warning", 
                    "msg": f"Abnormal crowd velocity: {avg_vel:.1f} px/frame"
                })

        self.previous_count = count
        self.frame_counter += 1
        
        return events

    def draw(self, frame: cv2.Mat):
        # Draw Polygon
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.polygon], self.color)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.polylines(frame, [self.polygon], True, self.color, 2)
        
        # Label
        M = cv2.moments(self.polygon)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            label = f"{self.name}: {self.current_count}"
            cv2.putText(frame, label, (cX - 40, cY), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
