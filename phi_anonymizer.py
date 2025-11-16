"""
Main DICOM PHI Anonymizer - Orchestrates all components
"""

import os
import logging
import numpy as np
import cv2
from pathlib import Path
from typing import Optional

from dicom_utils import read_dicom, save_dicom, normalize_to_uint8
from text_detector import TextDetector
from mask_creator import MaskCreator
from inpainter import Inpainter
from debug_visualizer import DebugVisualizer
import config

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DICOMPHIAnonymizer:
    """Main class for anonymizing DICOM files by removing burnt-in PHI text."""
    
    def __init__(self, 
                 phi_keywords: Optional[list] = None,
                 confidence_threshold: float = None,
                 expansion_pixels: int = None,
                 inpaint_method: str = None,
                 inpaint_radius: int = None):
        """
        Initialize the anonymizer.
        
        Args:
            phi_keywords: List of PHI keywords (uses config default if None)
            confidence_threshold: OCR confidence threshold (uses config default if None)
            expansion_pixels: Pixels to expand mask (uses config default if None)
            inpaint_method: Inpainting method (uses config default if None)
            inpaint_radius: Inpainting radius (uses config default if None)
        """
        self.phi_keywords = phi_keywords or config.PHI_KEYWORDS
        self.confidence_threshold = confidence_threshold or config.TEXT_CONFIDENCE_THRESHOLD
        self.expansion_pixels = expansion_pixels or config.TEXT_EXPANSION_PIXELS
        self.inpaint_method = inpaint_method or config.INPAINT_METHOD
        self.inpaint_radius = inpaint_radius or config.INPAINT_RADIUS
        
        # Initialize components
        logger.info("Initializing DICOM PHI Anonymizer components...")
        self.text_detector = TextDetector(
            self.phi_keywords,
            self.confidence_threshold,
            config.OCR_LANGUAGES
        )
        self.mask_creator = MaskCreator(self.expansion_pixels)
        self.inpainter = Inpainter(
            self.inpaint_method, 
            self.inpaint_radius,
            config.INPAINT_ITERATIONS
        )
        
        # Initialize debug visualizer if enabled
        self.debug_visualizer = None
        if config.DEBUG_MODE:
            self.debug_visualizer = DebugVisualizer(config.DEBUG_OUTPUT_FOLDER)
            logger.info(f"Debug mode enabled - previews will be saved to {config.DEBUG_OUTPUT_FOLDER}")
        
        logger.info("DICOM PHI Anonymizer initialized successfully")
    
    def process_dicom(self, input_path: str, output_path: str) -> bool:
        """
        Process a single DICOM file.
        
        Args:
            input_path: Path to input DICOM file
            output_path: Path to save anonymized DICOM file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Processing: {input_path}")
            
            # Read DICOM
            ds, pixel_array, original_photometric, original_min, original_max, original_dtype = read_dicom(input_path)
            
            # pixel_array is already normalized to uint8 from read_dicom
            pixel_array_uint8 = pixel_array.copy()
            
            # Handle multi-frame DICOMs
            # pydicom typically returns: (frames, height, width) or (height, width, frames)
            # or for color: (frames, height, width, samples) or (height, width, frames, samples)
            if len(pixel_array_uint8.shape) == 3:
                # Check if it's multi-frame: (frames, h, w) or (h, w, frames)
                if pixel_array_uint8.shape[0] < pixel_array_uint8.shape[2]:
                    # Likely (height, width, frames) format
                    num_frames = pixel_array_uint8.shape[2]
                    if config.PROCESS_ALL_FRAMES and num_frames > 1:
                        logger.info(f"Processing multi-frame DICOM with {num_frames} frames (h, w, frames format)")
                        processed_frames = []
                        input_name = Path(input_path).stem
                        for frame_idx in range(num_frames):
                            frame = pixel_array_uint8[:, :, frame_idx]
                            frame_name = f"{input_name}_frame_{frame_idx}" if config.DEBUG_MODE else ""
                            processed_frame = self._process_single_frame(frame, frame_name)
                            processed_frames.append(processed_frame)
                        pixel_array_processed = np.stack(processed_frames, axis=2)
                    else:
                        # Single frame or process first only
                        frame = pixel_array_uint8[:, :, 0] if num_frames > 1 else pixel_array_uint8
                        frame_name = Path(input_path).stem if config.DEBUG_MODE else ""
                        pixel_array_processed = self._process_single_frame(frame, frame_name)
                        if num_frames > 1:
                            pixel_array_processed = np.stack([pixel_array_processed] * num_frames, axis=2)
                elif pixel_array_uint8.shape[0] > pixel_array_uint8.shape[2]:
                    # Likely (frames, height, width) format
                    num_frames = pixel_array_uint8.shape[0]
                    if config.PROCESS_ALL_FRAMES and num_frames > 1:
                        logger.info(f"Processing multi-frame DICOM with {num_frames} frames (frames, h, w format)")
                        processed_frames = []
                        input_name = Path(input_path).stem
                        for frame_idx in range(num_frames):
                            frame = pixel_array_uint8[frame_idx, :, :]
                            frame_name = f"{input_name}_frame_{frame_idx}" if config.DEBUG_MODE else ""
                            processed_frame = self._process_single_frame(frame, frame_name)
                            processed_frames.append(processed_frame)
                        pixel_array_processed = np.stack(processed_frames, axis=0)
                    else:
                        # Single frame or process first only
                        frame = pixel_array_uint8[0, :, :] if num_frames > 1 else pixel_array_uint8[0, :, :]
                        frame_name = Path(input_path).stem if config.DEBUG_MODE else ""
                        pixel_array_processed = self._process_single_frame(frame, frame_name)
                        if num_frames > 1:
                            pixel_array_processed = np.stack([pixel_array_processed] * num_frames, axis=0)
                else:
                    # Ambiguous - treat as single frame
                    frame_name = Path(input_path).stem if config.DEBUG_MODE else ""
                    pixel_array_processed = self._process_single_frame(pixel_array_uint8, frame_name)
            elif len(pixel_array_uint8.shape) == 4:
                # Color multi-frame: (frames, h, w, samples) or (h, w, frames, samples)
                logger.warning("4D DICOM detected (likely color multi-frame). Processing first frame only.")
                if pixel_array_uint8.shape[0] < pixel_array_uint8.shape[2]:
                    # (h, w, frames, samples)
                    frame = pixel_array_uint8[:, :, 0, :]
                else:
                    # (frames, h, w, samples)
                    frame = pixel_array_uint8[0, :, :, :]
                # Convert to grayscale for processing
                if frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                frame_name = Path(input_path).stem if config.DEBUG_MODE else ""
                pixel_array_processed = self._process_single_frame(frame, frame_name)
            else:
                # Single frame (2D)
                frame_name = Path(input_path).stem if config.DEBUG_MODE else ""
                pixel_array_processed = self._process_single_frame(pixel_array_uint8, frame_name)
            
            # Save anonymized DICOM
            save_dicom(
                ds,
                pixel_array_processed,
                output_path,
                original_min,
                original_max,
                original_dtype,
                original_photometric
            )
            
            logger.info(f"Successfully processed: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error processing {input_path}: {str(e)}", exc_info=True)
            return False
    
    def _process_single_frame(self, image: np.ndarray, frame_name: str = "") -> np.ndarray:
        """
        Process a single frame/image.
        Uses dual-pass detection: tries original, then inverted if needed for better OCR.
        Always processes the original image to preserve colors.
        
        Args:
            image: Input image (uint8, grayscale) - original pixel values preserved
            
        Returns:
            Processed image with PHI text removed (same colors as input)
        """
        # Detect PHI text (may try inverted version internally for better detection)
        # But always returns detections that work on the original image coordinates
        phi_detections = self.text_detector.find_phi_text_regions(
            image, 
            try_inverted=config.USE_DUAL_PASS_DETECTION,
            detect_nearby=config.DETECT_ALL_TEXT_NEAR_PHI,
            nearby_distance=config.NEARBY_TEXT_DISTANCE,
            detect_same_line=config.DETECT_SAME_LINE_TEXT,
            line_tolerance=config.LINE_TOLERANCE
        )
        
        if not phi_detections:
            logger.debug("No PHI text detected in this frame")
            return image
        
        logger.info(f"Found {len(phi_detections)} PHI text region(s)")
        
        # Create mask on original image (bbox coordinates are the same regardless of detection method)
        # Use precise text pixel detection to preserve medical scan data
        use_precise = config.USE_PRECISE_TEXT_MASK
        mask = self.mask_creator.create_mask_from_detections(
            image.shape, 
            phi_detections,
            image=image if use_precise else None,
            use_precise=use_precise,
            text_threshold=config.TEXT_PIXEL_THRESHOLD
        )
        mask = self.mask_creator.refine_mask(mask, image, is_precise=use_precise)
        
        # Check if mask is empty
        if np.sum(mask > 0) == 0:
            logger.debug("Mask is empty, returning original image")
            return image
        
        # Inpaint masked regions on original image (preserves original colors)
        inpainted = self.inpainter.inpaint(image, mask)
        
        # Post-process to remove any remaining text traces
        remaining_text_mask = None
        if config.CLEANUP_REMAINING_TEXT:
            remaining_text_mask = self.mask_creator.detect_remaining_text(
                inpainted, mask, config.CLEANUP_SENSITIVITY
            )
            
            if np.sum(remaining_text_mask > 0) > 0:
                logger.info(f"Found {np.sum(remaining_text_mask > 0)} remaining text pixels, cleaning up...")
                # Inpaint remaining text with very conservative settings
                inpainted = self.inpainter.inpaint(inpainted, remaining_text_mask)
        
        # Generate debug previews if enabled
        if config.DEBUG_MODE and self.debug_visualizer is not None:
            # Combine original mask with remaining text mask for visualization
            combined_mask = mask.copy()
            if remaining_text_mask is not None and np.sum(remaining_text_mask > 0) > 0:
                combined_mask = np.maximum(combined_mask, remaining_text_mask)
            
            self.debug_visualizer.create_preview_images(
                image,
                phi_detections,
                combined_mask,
                inpainted,
                frame_name
            )
        
        return inpainted
    
    def process_folder(self, input_folder: str, output_folder: str):
        """
        Process all DICOM files in a folder.
        
        Args:
            input_folder: Path to input folder containing DICOM files
            output_folder: Path to output folder for anonymized DICOMs
        """
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        
        # Create output folder if it doesn't exist
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all DICOM files
        dicom_files = list(input_path.glob("*.dcm"))
        
        if not dicom_files:
            logger.warning(f"No .dcm files found in {input_folder}")
            return
        
        logger.info(f"Found {len(dicom_files)} DICOM file(s) to process")
        
        # Process each file
        success_count = 0
        for dicom_file in dicom_files:
            output_file = output_path / dicom_file.name
            if self.process_dicom(str(dicom_file), str(output_file)):
                success_count += 1
        
        logger.info(f"Processing complete: {success_count}/{len(dicom_files)} files processed successfully")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="DICOM PHI Anonymizer - Removes burnt-in PHI text from DICOM images"
    )
    parser.add_argument(
        "input_folder",
        type=str,
        help="Path to folder containing input DICOM files"
    )
    parser.add_argument(
        "output_folder",
        type=str,
        help="Path to folder for anonymized output DICOM files"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help=f"OCR confidence threshold (default: {config.TEXT_CONFIDENCE_THRESHOLD})"
    )
    parser.add_argument(
        "--expansion",
        type=int,
        default=None,
        help=f"Pixels to expand mask around text (default: {config.TEXT_EXPANSION_PIXELS})"
    )
    
    args = parser.parse_args()
    
    # Initialize anonymizer
    anonymizer = DICOMPHIAnonymizer(
        confidence_threshold=args.confidence,
        expansion_pixels=args.expansion
    )
    
    # Process folder
    anonymizer.process_folder(args.input_folder, args.output_folder)


if __name__ == "__main__":
    main()

