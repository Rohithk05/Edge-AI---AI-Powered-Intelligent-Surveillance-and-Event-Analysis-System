from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
from app.rules.base import Rule
from app.tracker.manager import TrackManager

class LineCrossingRule(Rule):
    """
    Detects when a tracked object crosses a virtual line.
    Useful for Entry/Exit counting.
    """
    def __init__(self, name: str, start_point: Tuple[int, int], end_point: Tuple[int, int]):
        super().__init__(name)
        self.p1 = start_point
        self.p2 = end_point
        self.counts = {"entry": 0, "exit": 0}
        self.color = (0, 255, 255) # Yellow

    def evaluate(self, track_manager: TrackManager, frame_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        events = []
        if not self.enabled:
            return events

        for track_id, track in track_manager.tracks.items():
            if len(track.history) < 2:
                continue
            
            # Check for intersection
            curr = track.current_position
            prev = track.previous_position
            
            if self._intersect(self.p1, self.p2, prev, curr):
                # Determine direction: Cross Product
                # Vector Line: AB, Vector Move: PQ
                # If AB x AP > 0 and AB x AQ < 0 (or signs differ), we might have direction logic.
                # For simplicity here, we assume:
                # Top-to-Bottom or Left-to-Right is "Entry", opposite is "Exit" based on cross product sign.
                
                direction = self._get_direction(self.p1, self.p2, prev, curr)
                
                # Simple debouncing: You could check if this track JUST crossed
                # But for this MVP, assuming intersection happens once per frame gap is okay-ish 
                # (Ideally we tag the track as 'crossed_line_X' to avoid double count)
                
                # Check if we already counted this track recently? 
                # A robust SaaS would check a "cooldown" or "has_crossed" flag in track state.
                # Adding a dynamic attribute to track state for simplicity:
                if getattr(track, f"crossed_{self.name}", False):
                   continue
                
                self.counts[direction] += 1
                setattr(track, f"crossed_{self.name}", True)
                
                events.append({
                    "rule": self.name,
                    "type": "line_crossing",
                    "direction": direction,
                    "track_id": track_id,
                    "msg": f"Person {direction}ed via {self.name}"
                })
        
        return events

    def draw(self, frame: cv2.Mat):
        cv2.line(frame, self.p1, self.p2, self.color, 2)
        cv2.putText(frame, f"{self.name}: In:{self.counts['entry']} Out:{self.counts['exit']}", 
                   (self.p1[0], self.p1[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.color, 2)

    def _intersect(self, A, B, C, D):
        """Returns True if line segment AB intersects CD."""
        return self._ccw(A,C,D) != self._ccw(B,C,D) and self._ccw(A,B,C) != self._ccw(A,B,D)

    def _ccw(self, A, B, C):
        return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

    def _get_direction(self, A, B, prev, curr):
        # Cross product to determine side
        val = (B[0] - A[0]) * (curr[1] - A[1]) - (B[1] - A[1]) * (curr[0] - A[0])
        return "entry" if val > 0 else "exit"
