import cv2
import numpy as np

class MaskGenerator:
    def __init__(self, padding=5):
        self.padding = padding

    def generate_mask(self, image_np, bboxes):
        """
        Generates a binary mask based on detected bounding boxes.
        Args:
            image_np: original BGR image to get dimensions
            bboxes: list of (x, y, w, h) bounding boxes
        Returns:
            mask: binary mask (H, W) where 255 is watermark, 0 is background
        """
        h, w = image_np.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        for (bx, by, bw, bh) in bboxes:
            # Add padding
            x_start = max(0, bx - self.padding)
            y_start = max(0, by - self.padding)
            x_end = min(w, bx + bw + self.padding)
            y_end = min(h, by + bh + self.padding)
            
            # Fill the mask with white (255) in watermark regions
            cv2.rectangle(mask, (x_start, y_start), (x_end, y_end), 255, -1)
            
        return mask

    def manual_mask(self, image_np):
        """
        Fallback method that Opens a GUI to allow user to draw a mask.
        Args:
            image_np: BGR image
        Returns:
            mask: drawn binary mask
        """
        clone = image_np.copy()
        mask = np.zeros(image_np.shape[:2], dtype=np.uint8)
        drawing = False
        brush_size = 20

        def draw_brush(event, x, y, flags, param):
            nonlocal drawing, clone, mask, brush_size
            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True
                cv2.circle(clone, (x, y), brush_size, (0, 0, 255), -1)
                cv2.circle(mask, (x, y), brush_size, 255, -1)
            elif event == cv2.EVENT_MOUSEMOVE:
                if drawing:
                    cv2.circle(clone, (x, y), brush_size, (0, 0, 255), -1)
                    cv2.circle(mask, (x, y), brush_size, 255, -1)
            elif event == cv2.EVENT_LBUTTONUP:
                drawing = False
                cv2.circle(clone, (x, y), brush_size, (0, 0, 255), -1)
                cv2.circle(mask, (x, y), brush_size, 255, -1)

        window_name = "Manual Mask - Draw over Watermark. Press 'Enter' or 'Space' when done."
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, draw_brush)

        print("Draw the mask manually. Press 'Enter' or 'Space' to finish.")
        while True:
            cv2.imshow(window_name, clone)
            key = cv2.waitKey(1) & 0xFF
            if key in (13, 32):  # Enter or Space
                break
                
        cv2.destroyWindow(window_name)
        return mask
