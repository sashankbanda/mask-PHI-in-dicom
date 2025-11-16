"""
Creates pixel-accurate masks for text regions
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class MaskCreator:
    """Creates masks for text regions to be inpainted."""
    
    def __init__(self, expansion_pixels: int = 3):
        """
        Initialize mask creator.
        
        Args:
            expansion_pixels: Pixels to expand mask around detected text
        """
        self.expansion_pixels = expansion_pixels
    
    def create_mask_from_bboxes(self, image_shape: Tuple[int, int], 
                                bboxes: List[List[Tuple[int, int]]]) -> np.ndarray:
        """
        Create a binary mask from bounding boxes.
        Also merges nearby boxes on the same line to ensure complete coverage.
        
        Args:
            image_shape: Shape of the image (height, width)
            bboxes: List of bounding boxes, each as 4 corner points
            
        Returns:
            Binary mask (uint8, 0 or 255)
        """
        mask = np.zeros(image_shape[:2], dtype=np.uint8)
        
        if not bboxes:
            return mask
        
        # Group boxes by line (y-coordinate) to merge horizontally aligned text
        line_groups = self._group_boxes_by_line(bboxes, tolerance=15)
        
        for group in line_groups:
            if len(group) == 1:
                # Single box - use it directly
                bbox = group[0]
                xs = [point[0] for point in bbox]
                ys = [point[1] for point in bbox]
                
                x_min = max(0, int(min(xs) - self.expansion_pixels))
                x_max = min(image_shape[1], int(max(xs) + self.expansion_pixels))
                y_min = max(0, int(min(ys) - self.expansion_pixels))
                y_max = min(image_shape[0], int(max(ys) + self.expansion_pixels))
                
                mask[y_min:y_max, x_min:x_max] = 255
            else:
                # Multiple boxes on same line - merge them
                all_xs = []
                all_ys = []
                for bbox in group:
                    all_xs.extend([p[0] for p in bbox])
                    all_ys.extend([p[1] for p in bbox])
                
                x_min = max(0, int(min(all_xs) - self.expansion_pixels))
                x_max = min(image_shape[1], int(max(all_xs) + self.expansion_pixels))
                y_min = max(0, int(min(all_ys) - self.expansion_pixels))
                y_max = min(image_shape[0], int(max(all_ys) + self.expansion_pixels))
                
                # Fill entire merged region
                mask[y_min:y_max, x_min:x_max] = 255
        
        return mask
    
    def _group_boxes_by_line(self, bboxes: List[List[Tuple[int, int]]], tolerance: int = 15) -> List[List[List[Tuple[int, int]]]]:
        """Group bounding boxes that are on the same line (similar y-coordinates)."""
        if not bboxes:
            return []
        
        groups = []
        used = set()
        
        for i, bbox in enumerate(bboxes):
            if i in used:
                continue
            
            # Get y-center of this box
            ys = [p[1] for p in bbox]
            y_center = (min(ys) + max(ys)) / 2
            
            # Start a new group
            group = [bbox]
            used.add(i)
            
            # Find all boxes on the same line
            for j, other_bbox in enumerate(bboxes):
                if j in used or j == i:
                    continue
                
                other_ys = [p[1] for p in other_bbox]
                other_y_center = (min(other_ys) + max(other_ys)) / 2
                
                if abs(y_center - other_y_center) <= tolerance:
                    group.append(other_bbox)
                    used.add(j)
            
            groups.append(group)
        
        return groups
    
    def create_mask_from_detections(self, image_shape: Tuple[int, int], 
                                    detections: List[Dict],
                                    image: Optional[np.ndarray] = None,
                                    use_precise: bool = True,
                                    text_threshold: float = 0.3) -> np.ndarray:
        """
        Create mask from text detections.
        Can create precise masks that only cover actual text pixels.
        
        Args:
            image_shape: Shape of the image (height, width)
            detections: List of detection dictionaries with 'bbox' key
            image: Original image for precise text pixel detection
            use_precise: If True, only mask actual text pixels, not entire bounding boxes
            text_threshold: Threshold for detecting text pixels (0-1)
            
        Returns:
            Binary mask (uint8, 0 or 255)
        """
        if use_precise and image is not None:
            return self.create_precise_text_mask(image, detections, text_threshold)
        else:
            bboxes = [det['bbox'] for det in detections]
            return self.create_mask_from_bboxes(image_shape, bboxes)
    
    def create_precise_text_mask(self, image: np.ndarray, detections: List[Dict],
                                 text_threshold: float = 0.3) -> np.ndarray:
        """
        Create a precise mask that only covers actual text pixels, not entire bounding boxes.
        This preserves medical scan data by only masking text.
        
        Args:
            image: Input image
            detections: List of text detections
            text_threshold: Threshold for text pixel detection
            
        Returns:
            Binary mask (uint8, 0 or 255)
        """
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        
        if not detections:
            return mask
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()
        
        # Normalize to 0-1 for thresholding
        gray_norm = gray.astype(np.float32) / 255.0
        
        for det in detections:
            bbox = det['bbox']
            
            # Get bounding box bounds
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            
            x_min = max(0, int(min(xs)))
            x_max = min(image.shape[1], int(max(xs)))
            y_min = max(0, int(min(ys)))
            y_max = min(image.shape[0], int(max(ys)))
            
            if x_max <= x_min or y_max <= y_min:
                continue
            
            # Extract region of interest
            roi = gray_norm[y_min:y_max, x_min:x_max]
            
            if roi.size == 0:
                continue
            
            # Detect text pixels within this region
            # Text typically has high contrast edges
            # Method 1: Use edge detection
            roi_uint8 = (roi * 255).astype(np.uint8)
            edges = cv2.Canny(roi_uint8, 50, 150)
            
            # Method 2: Detect high contrast regions (text is usually darker or lighter than background)
            # Calculate local contrast
            kernel_size = 5
            kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
            local_mean = cv2.filter2D(roi, -1, kernel)
            local_contrast = np.abs(roi - local_mean)
            
            # Method 3: Detect pixels that are significantly different from local background
            # Text pixels have high local variance
            local_variance = cv2.filter2D((roi - local_mean)**2, -1, kernel)
            
            # Combine methods: text pixels have edges AND high local variance
            # Normalize variance
            if local_variance.max() > 0:
                variance_norm = local_variance / local_variance.max()
            else:
                variance_norm = local_variance
            
            # Create text pixel mask for this region
            # Text pixels: have edges AND high variance
            edges_binary = (edges > 0).astype(np.float32)
            variance_binary = (variance_norm > text_threshold).astype(np.float32)
            
            # Combine: text is where we have both edges and variance
            text_mask_roi = (edges_binary * variance_binary) > 0.3
            
            # Also include pixels that are very different from local mean (strong text)
            contrast_binary = (local_contrast > text_threshold).astype(np.float32)
            text_mask_roi = np.logical_or(text_mask_roi, contrast_binary > 0.5)
            
            # Dilate slightly to ensure we cover text completely
            text_mask_roi_uint8 = (text_mask_roi.astype(np.uint8) * 255)
            kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            text_mask_roi_uint8 = cv2.dilate(text_mask_roi_uint8, kernel_small, iterations=1)
            
            # Add to main mask
            mask[y_min:y_max, x_min:x_max] = np.maximum(
                mask[y_min:y_max, x_min:x_max],
                text_mask_roi_uint8
            )
        
        # Refine the precise mask - close small gaps but don't expand too much
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
        
        # Remove very small isolated regions (noise)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        
        return mask
    
    def refine_mask(self, mask: np.ndarray, image: np.ndarray, is_precise: bool = False) -> np.ndarray:
        """
        Refine mask using morphological operations.
        For precise masks, use minimal refinement to preserve scan data.
        
        Args:
            mask: Binary mask
            image: Original image for reference
            is_precise: If True, mask is already precise and needs minimal refinement
            
        Returns:
            Refined binary mask
        """
        if is_precise:
            # For precise masks, use minimal refinement to avoid affecting scan data
            # Only close very small gaps
            kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            mask_refined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=1)
            
            # Remove tiny noise
            kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            mask_refined = cv2.morphologyEx(mask_refined, cv2.MORPH_OPEN, kernel_open)
            
            return mask_refined
        else:
            # For bounding box masks, use more aggressive refinement
            kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            
            # Close small gaps between text fragments
            mask_refined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)
            
            # Dilate to ensure full coverage of partial text
            mask_refined = cv2.dilate(mask_refined, kernel_dilate, iterations=2)
            
            # Remove small isolated noise
            kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            mask_refined = cv2.morphologyEx(mask_refined, cv2.MORPH_OPEN, kernel_open)
            
            return mask_refined

