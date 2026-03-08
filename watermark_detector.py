import cv2
import numpy as np

class WatermarkDetector:
    def __init__(self, canny_dir1=50, canny_dir2=150, min_area=100, max_area=50000):
        self.canny_dir1 = canny_dir1
        self.canny_dir2 = canny_dir2
        self.min_area = min_area
        self.max_area = max_area

    def detect_watermark(self, image_np):
        """
        Detect watermark using Canny edge detection and contour logic.
        Args:
            image_np: numpy array (H, W, 3) BGR image
        Returns:
            bboxes: list of (x, y, w, h)
        """
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian Blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edges = cv2.Canny(blurred, self.canny_dir1, self.canny_dir2)
        
        # Morphological operations to close gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bboxes = []
        for c in contours:
            area = cv2.contourArea(c)
            # Filter by area
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(c)
                # Advanced filtering (e.g. aspect ratio) could be added here
                bboxes.append((x, y, w, h))
                
        return bboxes
