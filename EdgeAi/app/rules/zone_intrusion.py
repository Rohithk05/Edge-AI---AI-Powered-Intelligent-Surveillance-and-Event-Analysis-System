from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
from app.rules.base import Rule
from app.tracker.manager import TrackManager

class ZoneIntrusionRule(Rule):
    """
    Detects when a tracked object enters a restricted polygon zone.
    """
    def __init__(self, name: str, polygon_points: List[Tuple[int, int]]):
        super().__init__(name)
        self.polygon = np.array(polygon_points, np.int32)
        self.polygon = self.polygon.reshape((-1, 1, 2))
        self.color = (0, 0, 255) # Red for danger/restricted

    def evaluate(self, track_manager: TrackManager, frame_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        events = []
        if not self.enabled:
            return events

        for track_id, track in track_manager.tracks.items():
            pt = track.current_position
            # Point-in-Polygon test (measureDist=False returns +1 inside, -1 outside, 0 on edge)
            result = cv2.pointPolygonTest(self.polygon, pt, False)
            
            is_inside = result >= 0
            was_inside = track_id in track.entered_zones
            
            if is_inside:
                # Mark as inside functionality handled by tracking state ideally, 
                # but we can use the set in TrackState
                track.entered_zones.add(self.name)
                
                # Trigger event - Continuous or One-shot?
                # Usually we want "Entered Restricted Zone" once.
                if not getattr(track, f"alerted_{self.name}", False):
                    events.append({
                        "rule": self.name,
                        "type": "intrusion",
                        "track_id": track_id,
                        "msg": f"Intrusion detected in {self.name} by ID {track_id}"
                    })
                    setattr(track, f"alerted_{self.name}", True)
            else:
                if self.name in track.entered_zones:
                    track.entered_zones.remove(self.name)
                    # Reset alert so if they re-enter, we alert again
                    setattr(track, f"alerted_{self.name}", False)
        
        return events

    def draw(self, frame: cv2.Mat):
        cv2.polylines(frame, [self.polygon], True, self.color, 2)
        # Calculate centroid for label
        M = cv2.moments(self.polygon)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            cv2.putText(frame, self.name, (cX - 20, cY), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.color, 2)
