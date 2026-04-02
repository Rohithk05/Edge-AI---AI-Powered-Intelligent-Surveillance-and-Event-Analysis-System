from typing import Dict, List, Tuple, Deque
from collections import deque
import time
import numpy as np

class TrackState:
    """
    Maintains the state/history of a single tracked object.
    Used for calculating velocity, dwell time, and crossing events.
    """
    def __init__(self, track_id: int, class_id: int = 0, label: str = "person", max_history: int = 30):
        self.track_id = track_id
        self.class_id = class_id
        self.label = label
        self.history: Deque[Tuple[int, int]] = deque(maxlen=max_history) # Center points (x, y)
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.entered_zones = set() # Zones this track is currently inside
        
    def update(self, box: List[int]):
        """
        Update state with new bounding box [x1, y1, x2, y2]
        """
        self.last_seen = time.time()
        self.latest_box = box
        cx = int((box[0] + box[2]) / 2)
        cy = int((box[1] + box[3]) / 2)
        self.history.append((cx, cy))
    
    @property
    def current_position(self) -> Tuple[int, int]:
        if not self.history:
            return (0, 0)
        return self.history[-1]
    
    @property
    def previous_position(self) -> Tuple[int, int]:
        if len(self.history) < 2:
            return self.history[-1]
        return self.history[-2]

    @property
    def dwell_time(self) -> float:
        return self.last_seen - self.first_seen

    @property
    def velocity(self) -> float:
        """
        Calculate instantaneous velocity (pixels/frame)
        """
        if len(self.history) < 5:
            return 0.0
        # Use average over last 5 frames to smooth jitter
        p1 = self.history[-1]
        p2 = self.history[-5]
        dist = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
        return dist / 5.0

class TrackManager:
    """
    Manages the collection of all active tracks.
    Serves as the memory of the system.
    """
    def __init__(self):
        self.tracks: Dict[int, TrackState] = {}
        self.max_age_seconds = 2.0 # Remove tracks after 2s of silence
        
    def update(self, detections: List[Dict]):
        """
        Update tracks based on current frame detections.
        """
        current_time = time.time()
        active_ids = set()
        
        for det in detections:
            track_id = det.get("id")
            if track_id is None:
                continue
                
            active_ids.add(track_id)
            
            # Register new track or update existing
            if track_id not in self.tracks:
                self.tracks[track_id] = TrackState(
                    track_id, 
                    class_id=det.get("class", 0),
                    label=det.get("label", "person")
                )
            
            self.tracks[track_id].update(det["box"])
            
        # Clean up old tracks (memory management)
        # In a real SaaS prod, we might archive these to a DB before deleting
        expired_ids = []
        for tid, track in self.tracks.items():
            if current_time - track.last_seen > self.max_age_seconds:
                expired_ids.append(tid)
        
        for tid in expired_ids:
            del self.tracks[tid]
            
    def get_track(self, track_id: int) -> TrackState:
        return self.tracks.get(track_id)
