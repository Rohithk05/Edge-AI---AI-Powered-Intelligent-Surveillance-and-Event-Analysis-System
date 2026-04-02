from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple
import cv2
import numpy as np
from app.tracker.manager import TrackManager, TrackState

class Rule(ABC):
    """
    Abstract Base Class for all Video Analytics Rules.
    Encourages modularity: specific rules (LineCross, Loitering) inherit from this.
    """
    def __init__(self, name: str, enabled: bool = True):
        self.name = name
        self.enabled = enabled
    
    @abstractmethod
    def evaluate(self, tracks: TrackManager, frame_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """
        Evaluates the rule against current execution state.
        Returns a list of 'Events' (dicts) if the rule is triggered.
        """
        pass

    @abstractmethod
    def draw(self, frame: cv2.Mat):
        """
        Debug visualization for the rule (drawing lines, zones).
        """
        pass
