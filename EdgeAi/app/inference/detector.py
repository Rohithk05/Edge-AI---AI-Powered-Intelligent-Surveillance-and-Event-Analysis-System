from ultralytics import YOLO
import numpy as np
import cv2
from typing import List, Dict, Any
from app.core.config import cfg

class ObjectDetector:
    """
    Wrapper for YOLOv8 inference.
    Handles model loading, inference, and result parsing.
    """
    def __init__(self):
        model_path = cfg["inference"]["model_path"]
        print(f"[INFO] Loading YOLO model from {model_path}...")
        self.model = YOLO(model_path)  # Auto-downloads if missing
        self.conf_thres = cfg["inference"]["confidence_threshold"]
        self.iou_thres = cfg["inference"]["iou_threshold"]
        self.classes = cfg["inference"]["classes"]

    def detect(self, frame: cv2.Mat, track: bool = False) -> List[Dict[str, Any]]:
        """
        Runs inference on a single frame.
        If track=True, enables Object Tracking (assigns IDs).
        Returns a list of detections: 
        [{
            'box': [x1, y1, x2, y2], 
            'conf': float, 
            'class': int, 
            'label': str, 
            'id': int (optional)
        }]
        """
        # Run inference or tracking
        if track:
            results = self.model.track(
                frame, 
                conf=self.conf_thres, 
                iou=self.iou_thres, 
                classes=self.classes,
                persist=True,  # Critical for tracking consistency
                verbose=False,
                tracker="bytetrack.yaml" # Default robust tracker
            )
        else:
            results = self.model(
                frame, 
                conf=self.conf_thres, 
                iou=self.iou_thres, 
                classes=self.classes,
                verbose=False
            )

        detections = []
        
        # Process results
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Bounding Box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Confidence
                conf = float(box.conf[0].cpu().numpy())
                
                # Class
                cls = int(box.cls[0].cpu().numpy())
                
                # Track ID (if available)
                track_id = None
                if box.id is not None:
                    track_id = int(box.id[0].cpu().numpy())

                detections.append({
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                    "conf": conf,
                    "class": cls,
                    "label": self.model.names[cls],
                    "id": track_id
                })

        return detections

    def annotate_frame(self, frame: cv2.Mat, detections: List[Dict[str, Any]]) -> cv2.Mat:
        """
        Draws bounding boxes, labels, and IDs on the frame.
        """
        annotated_frame = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            
            # Label with ID if available
            label = f"{det['label']}"
            if det.get("id") is not None:
                label += f" ID:{det['id']}"
            label += f" {det['conf']:.2f}"
            
            # Color based on ID (optional, consistent color per ID)
            color = (0, 255, 0)
            if det.get("id") is not None:
                # Generate a consistent color from the ID
                np.random.seed(det["id"])
                color = tuple(np.random.randint(0, 255, 3).tolist())
            
            # Draw rectangle
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            cv2.putText(
                annotated_frame, 
                label, 
                (x1, y1 - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.5, 
                color, 
                2
            )
        return annotated_frame
