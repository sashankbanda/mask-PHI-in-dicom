"""
Text detection and PHI identification using OCR
"""

import cv2
import numpy as np
import easyocr
import re
from typing import List, Tuple, Dict
import logging
import config

logger = logging.getLogger(__name__)


class TextDetector:
    """Detects text in images and identifies PHI-related content."""
    
    def __init__(self, phi_keywords: List[str], confidence_threshold: float = 0.5, languages: List[str] = ['en']):
        """
        Initialize the text detector.
        
        Args:
            phi_keywords: List of PHI keywords to detect
            confidence_threshold: Minimum confidence for OCR detection
            languages: Languages for OCR
        """
        self.phi_keywords = [kw.lower() for kw in phi_keywords]
        self.confidence_threshold = confidence_threshold
        self.reader = easyocr.Reader(languages, gpu=config.OCR_GPU)
        logger.info("Initialized EasyOCR reader")
    
    def detect_text(self, image: np.ndarray) -> List[Dict]:
        """
        Detect all text in the image using OCR.
        
        Args:
            image: Input image (uint8, grayscale or RGB)
            
        Returns:
            List of dictionaries with 'bbox', 'text', 'confidence' keys
        """
        # Convert to RGB if grayscale
        if len(image.shape) == 2:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image_rgb = image.copy()
        
        images_to_read = [("original", image_rgb)]
        if config.USE_OCR_PREPROCESSING:
            variants = self._generate_preprocessed_images(image_rgb)
            max_variants = max(0, config.OCR_PREPROCESS_VARIANTS)
            images_to_read.extend(variants[:max_variants])
        
        detections = []
        seen = set()
        
        for variant_name, variant_image in images_to_read:
            results = self.reader.readtext(variant_image)
            variant_count = 0
            for (bbox, text, confidence) in results:
                if confidence < self.confidence_threshold:
                    continue
                bbox_key = tuple((int(p[0]), int(p[1])) for p in bbox)
                text_key = text.strip().lower()
                dedup_key = (bbox_key, text_key)
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                detections.append({
                    'bbox': bbox,
                    'text': text.strip(),
                    'confidence': confidence,
                    'variant': variant_name
                })
                variant_count += 1
            logger.debug(f"OCR variant '{variant_name}' detected {variant_count} regions")
        
        logger.debug(f"Detected {len(detections)} total unique text regions")
        return detections
    
    def is_phi_related(self, text: str) -> bool:
        """
        Check if text contains PHI keywords.
        
        Args:
            text: Text to check
            
        Returns:
            True if PHI-related, False otherwise
        """
        text_lower = text.lower()
        
        # Check for direct keyword matches
        for keyword in self.phi_keywords:
            if keyword in text_lower:
                return True
        
        # Check for patterns like "Name: John" or "DOB: 01/01/2000"
        phi_patterns = [
            r'\b(name|patient\s+name|id|mrn|dob|ssn|date\s+of\s+birth)\s*:',
            r'\b\d{3}-\d{2}-\d{4}\b',  # SSN pattern
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',  # Date pattern
        ]
        
        for pattern in phi_patterns:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return True
        
        return False
    
    def find_phi_text_regions(self, image: np.ndarray, try_inverted: bool = True, 
                             detect_nearby: bool = True, nearby_distance: int = 50,
                             detect_same_line: bool = True, line_tolerance: int = 15) -> List[Dict]:
        """
        Find all text regions that are PHI-related.
        Uses dual-pass detection: tries original image first, then inverted if needed.
        
        Args:
            image: Input image (original, will be preserved)
            try_inverted: If True, try inverted version if original gives poor results
            
        Returns:
            List of PHI text detections with bbox, text, and confidence
        """
        # First pass: try original image
        all_detections_original = self.detect_text(image)
        phi_detections_original = []
        
        for detection in all_detections_original:
            if self.is_phi_related(detection['text']):
                phi_detections_original.append(detection)
        
        # Calculate average confidence for original detections
        avg_confidence_original = (
            sum(d['confidence'] for d in phi_detections_original) / len(phi_detections_original)
            if phi_detections_original else 0.0
        )
        
        logger.debug(f"Original image: Found {len(phi_detections_original)} PHI regions "
                    f"(avg confidence: {avg_confidence_original:.2f})")
        
        # Second pass: try inverted image if enabled
        phi_detections_inverted = []
        if try_inverted:
            logger.debug("Trying inverted image for better text detection...")
            inverted_image = 255 - image
            
            all_detections_inverted = self.detect_text(inverted_image)
            
            for detection in all_detections_inverted:
                if self.is_phi_related(detection['text']):
                    phi_detections_inverted.append(detection)
            
            # Calculate average confidence for inverted detections
            avg_confidence_inverted = (
                sum(d['confidence'] for d in phi_detections_inverted) / len(phi_detections_inverted)
                if phi_detections_inverted else 0.0
            )
            
            logger.debug(f"Inverted image: Found {len(phi_detections_inverted)} PHI regions "
                        f"(avg confidence: {avg_confidence_inverted:.2f})")
            
            # Use inverted results if they're better
            if (len(phi_detections_inverted) > len(phi_detections_original) or
                (len(phi_detections_inverted) > 0 and avg_confidence_inverted > avg_confidence_original + 0.1)):
                logger.info(f"Using inverted image detections (better results: {len(phi_detections_inverted)} regions)")
        
        # Combine original and inverted detections if both have results
        all_phi_detections = phi_detections_original.copy()
        if try_inverted and len(phi_detections_inverted) > 0:
            # Merge detections, avoiding duplicates
            for inv_det in phi_detections_inverted:
                # Check if similar detection already exists
                is_duplicate = False
                for orig_det in all_phi_detections:
                    # Check if bboxes overlap significantly
                    if self._bboxes_overlap(inv_det['bbox'], orig_det['bbox'], threshold=0.5):
                        is_duplicate = True
                        # Keep the one with higher confidence
                        if inv_det['confidence'] > orig_det['confidence']:
                            all_phi_detections.remove(orig_det)
                            all_phi_detections.append(inv_det)
                        break
                if not is_duplicate:
                    all_phi_detections.append(inv_det)
        
        # If enabled, also detect all text near PHI labels (to catch values like "Salley Roussos")
        if detect_nearby and len(all_phi_detections) > 0:
            # Get all text detections (not just PHI-related) with very low threshold
            all_text_detections = self.detect_text(image)
            if try_inverted:
                all_text_detections_inv = self.detect_text(255 - image)
                all_text_detections.extend(all_text_detections_inv)
            
            # Find text near PHI labels
            nearby_detections = self._find_nearby_text(all_phi_detections, all_text_detections, nearby_distance)
            all_phi_detections.extend(nearby_detections)
            logger.info(f"Found {len(nearby_detections)} additional text regions near PHI labels")
            
            # If enabled, also detect all text on the same line/row as PHI labels
            if detect_same_line:
                same_line_detections = self._find_same_line_text(all_phi_detections, all_text_detections, line_tolerance)
                all_phi_detections.extend(same_line_detections)
                logger.info(f"Found {len(same_line_detections)} additional text regions on same line as PHI labels")
        
        # Return all detections
        for detection in all_phi_detections:
            logger.debug(f"Found PHI text: '{detection['text']}' (confidence: {detection['confidence']:.2f})")
        return all_phi_detections
    
    def _generate_preprocessed_images(self, image_rgb: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        variants = []
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        
        # CLAHE for contrast enhancement
        clahe = cv2.createCLAHE(
            clipLimit=max(0.1, config.CLAHE_CLIP_LIMIT),
            tileGridSize=(config.CLAHE_TILE_GRID, config.CLAHE_TILE_GRID)
        ).apply(gray)
        variants.append(("clahe", cv2.cvtColor(clahe, cv2.COLOR_GRAY2RGB)))
        
        # Sharpening to emphasize edges
        blur = cv2.GaussianBlur(gray, (0, 0), max(0.1, config.SHARPEN_SIGMA))
        sharpened = cv2.addWeighted(
            gray, 1 + config.SHARPEN_AMOUNT,
            blur, -config.SHARPEN_AMOUNT,
            0
        )
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        variants.append(("sharpen", cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)))
        
        # Gamma correction for brightness adjustments
        gamma = max(0.1, config.GAMMA_CORRECTION)
        gamma_corrected = np.power(gray / 255.0, gamma)
        gamma_corrected = np.clip(gamma_corrected * 255, 0, 255).astype(np.uint8)
        variants.append(("gamma", cv2.cvtColor(gamma_corrected, cv2.COLOR_GRAY2RGB)))
        
        return variants
    
    def _bboxes_overlap(self, bbox1: List[Tuple[int, int]], bbox2: List[Tuple[int, int]], threshold: float = 0.5) -> bool:
        """Check if two bounding boxes overlap significantly."""
        # Get bounding rectangles
        x1_min = min(p[0] for p in bbox1)
        x1_max = max(p[0] for p in bbox1)
        y1_min = min(p[1] for p in bbox1)
        y1_max = max(p[1] for p in bbox1)
        
        x2_min = min(p[0] for p in bbox2)
        x2_max = max(p[0] for p in bbox2)
        y2_min = min(p[1] for p in bbox2)
        y2_max = max(p[1] for p in bbox2)
        
        # Calculate intersection
        x_overlap = max(0, min(x1_max, x2_max) - max(x1_min, x2_min))
        y_overlap = max(0, min(y1_max, y2_max) - max(y1_min, y2_min))
        intersection = x_overlap * y_overlap
        
        # Calculate union
        area1 = (x1_max - x1_min) * (y1_max - y1_min)
        area2 = (x2_max - x2_min) * (y2_max - y2_min)
        union = area1 + area2 - intersection
        
        if union == 0:
            return False
        
        iou = intersection / union
        return iou >= threshold
    
    def _find_nearby_text(self, phi_detections: List[Dict], all_detections: List[Dict], 
                         distance: int) -> List[Dict]:
        """Find all text detections near PHI labels."""
        nearby = []
        
        for phi_det in phi_detections:
            phi_center = self._get_bbox_center(phi_det['bbox'])
            
            for det in all_detections:
                # Skip if already in PHI detections
                if det in phi_detections:
                    continue
                
                # Skip if it's already PHI-related
                if self.is_phi_related(det['text']):
                    continue
                
                det_center = self._get_bbox_center(det['bbox'])
                
                # Calculate distance
                dist = np.sqrt((phi_center[0] - det_center[0])**2 + (phi_center[1] - det_center[1])**2)
                
                if dist <= distance:
                    nearby.append(det)
                    logger.debug(f"Found nearby text: '{det['text']}' (distance: {dist:.1f}px)")
        
        # Remove duplicates
        unique_nearby = []
        seen_bboxes = set()
        for det in nearby:
            bbox_key = tuple(sorted([(int(p[0]), int(p[1])) for p in det['bbox']]))
            if bbox_key not in seen_bboxes:
                seen_bboxes.add(bbox_key)
                unique_nearby.append(det)
        
        return unique_nearby
    
    def _get_bbox_center(self, bbox: List[Tuple[int, int]]) -> Tuple[int, int]:
        """Get center point of bounding box."""
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        return (int(sum(xs) / len(xs)), int(sum(ys) / len(ys)))
    
    def _get_bbox_bounds(self, bbox: List[Tuple[int, int]]) -> Tuple[int, int, int, int]:
        """Get bounding box bounds (x_min, x_max, y_min, y_max)."""
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        return (int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys)))
    
    def _find_same_line_text(self, phi_detections: List[Dict], all_detections: List[Dict], 
                             line_tolerance: int) -> List[Dict]:
        """Find all text detections on the same line/row as PHI labels."""
        same_line = []
        
        for phi_det in phi_detections:
            phi_x_min, phi_x_max, phi_y_min, phi_y_max = self._get_bbox_bounds(phi_det['bbox'])
            phi_y_center = (phi_y_min + phi_y_max) / 2
            
            for det in all_detections:
                # Skip if already in PHI detections
                if det in phi_detections:
                    continue
                
                # Skip if it's already PHI-related
                if self.is_phi_related(det['text']):
                    continue
                
                det_x_min, det_x_max, det_y_min, det_y_max = self._get_bbox_bounds(det['bbox'])
                det_y_center = (det_y_min + det_y_max) / 2
                
                # Check if on same line (vertical alignment within tolerance)
                if abs(phi_y_center - det_y_center) <= line_tolerance:
                    # Also check if horizontally near (within reasonable distance)
                    # Text on same line should be within a reasonable horizontal distance
                    if (det_x_max >= phi_x_min - 200 and det_x_min <= phi_x_max + 200):
                        same_line.append(det)
                        logger.debug(f"Found same-line text: '{det['text']}' (y-diff: {abs(phi_y_center - det_y_center):.1f}px)")
        
        # Remove duplicates
        unique_same_line = []
        seen_bboxes = set()
        for det in same_line:
            bbox_key = tuple(sorted([(int(p[0]), int(p[1])) for p in det['bbox']]))
            if bbox_key not in seen_bboxes:
                seen_bboxes.add(bbox_key)
                unique_same_line.append(det)
        
        return unique_same_line
    
    def expand_bbox(self, bbox: List[Tuple[int, int]], expansion: int) -> List[Tuple[int, int]]:
        """
        Expand bounding box by specified pixels.
        
        Args:
            bbox: List of 4 corner points [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
            expansion: Pixels to expand in each direction
            
        Returns:
            Expanded bounding box
        """
        # Get min/max coordinates
        xs = [point[0] for point in bbox]
        ys = [point[1] for point in bbox]
        
        x_min = max(0, int(min(xs) - expansion))
        x_max = int(max(xs) + expansion)
        y_min = max(0, int(min(ys) - expansion))
        y_max = int(max(ys) + expansion)
        
        # Return expanded rectangle as 4 corners
        return [
            (x_min, y_min),
            (x_max, y_min),
            (x_max, y_max),
            (x_min, y_max)
        ]

