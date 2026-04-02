import cv2
import numpy as np

class PrivacyFilter:
    """
    Handles privacy masking (blurring) for detected objects (faces/bodies).
    """
    def __init__(self, method: str = "gaussian", kernel_size: int = 51):
        self.method = method
        self.kernel_size = kernel_size
        # Ensure kernel size is odd
        if self.kernel_size % 2 == 0:
            self.kernel_size += 1

    def apply(self, frame: cv2.Mat, detections: list) -> cv2.Mat:
        """
        Apply blur to the regions specified in detections.
        """
        processed_frame = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            
            # Ensure coordinates are within frame bounds
            h, w = processed_frame.shape[:2]
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            # Extract ROI
            roi = processed_frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            # Apply Blur
            if self.method == "pixelate":
                roi = self._pixelate(roi)
            else:
                roi = cv2.GaussianBlur(roi, (self.kernel_size, self.kernel_size), 0)
                
            # Put back
            processed_frame[y1:y2, x1:x2] = roi
            
        return processed_frame

    def _pixelate(self, image, blocks=10):
        # Divide the input image into NxN blocks
        (h, w) = image.shape[:2]
        xSteps = np.linspace(0, w, blocks + 1, dtype="int")
        ySteps = np.linspace(0, h, blocks + 1, dtype="int")
        
        for i in range(1, len(ySteps)):
            for j in range(1, len(xSteps)):
                # compute the starting and ending (x, y)-coordinates
                startX = xSteps[j - 1]
                startY = ySteps[i - 1]
                endX = xSteps[j]
                endY = ySteps[i]
                
                # extract the ROI using NumPy array slicing, compute the
                # mean of the ROI, and then draw a rectangle with the
                # mean RGB values over the ROI in the original image
                roi = image[startY:endY, startX:endX]
                (B, G, R) = [int(x) for x in cv2.mean(roi)[:3]]
                cv2.rectangle(image, (startX, startY), (endX, endY),
                    (B, G, R), -1)
        return image
