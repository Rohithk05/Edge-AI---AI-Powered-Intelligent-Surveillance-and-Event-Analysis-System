from typing import List, Dict, Any, Tuple
import time
import math
import numpy as np
import cv2
from app.rules.base import Rule
from app.tracker.manager import TrackManager

class UnattendedObjectRule(Rule):
    """
    Detects objects (bags, suitcases) left unattended for a duration.
    """
    def __init__(self, name: str, time_threshold: float, distance_threshold: float):
        super().__init__(name)
        self.time_threshold = time_threshold
        self.distance_threshold = distance_threshold
        self.target_classes = {24, 26, 28} # Backpack, Handbag, Suitcase
        self.color = (0, 0, 255) # Red
        self.active_alerts = [] # List of tuples (box, label, track_id)

    def evaluate(self, track_manager: TrackManager, frame_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        events = []
        if not self.enabled:
            return events

        # Reset alerts for drawing
        self.active_alerts = []

        # Separate people and objects
        people = []
        objects = []
        
        for track in track_manager.tracks.values():
            if track.class_id == 0:
                people.append(track)
            elif track.class_id in self.target_classes:
                objects.append(track)
                
        # Check objects
        for obj in objects:
            # 1. Must be stationary (approx)
            if obj.velocity > 1.0: # Moving object is not unattended
                continue
                
            # 2. Must be present for minimum time
            if obj.dwell_time < self.time_threshold:
                continue
                
            # 3. Check proximity to any person
            is_attended = False
            obj_pos = obj.current_position
            
            if not people:
                # No people at all -> Unattended
                is_attended = False
            else:
                # Find distance to nearest person
                min_dist = float('inf')
                for person in people:
                    pps = person.current_position
                    dist = math.sqrt((obj_pos[0]-pps[0])**2 + (obj_pos[1]-pps[1])**2)
                    if dist < min_dist:
                        min_dist = dist
                
                if min_dist < self.distance_threshold:
                    is_attended = True
            
            # 4. Trigger Event
            if not is_attended:
                # Store for drawing
                if hasattr(obj, 'latest_box'):
                    self.active_alerts.append((obj.latest_box, obj.label, obj.track_id))
                
                events.append({
                    "rule": self.name,
                    "type": "unattended_object",
                    "track_id": obj.track_id,
                    "class_label": obj.label,
                    "severity": "critical",
                    "msg": f"Unattended {obj.label} (ID {obj.track_id}) detected! Time: {obj.dwell_time:.1f}s"
                })

        return events

    def draw(self, frame: cv2.Mat):
        for box, label, track_id in self.active_alerts:
            if box is None:
                continue
            x1, y1, x2, y2 = box
            
            # Draw semi-transparent red overlay? Or just thick box.
            # Thick red box
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.color, 3)
            
            # Warning Label
            cv2.putText(frame, f"UNATTENDED {label.upper()}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.color, 2)
