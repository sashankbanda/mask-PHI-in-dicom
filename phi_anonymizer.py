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
        
        self.output_settings = {
            'inpainted': {
                'enabled': config.OUTPUT_INPAINTED,
                'folder_name': config.OUTPUT_DIR_INPAINTED
            },
            'solid_mask': {
                'enabled': config.OUTPUT_SOLID_MASK,
                'folder_name': config.OUTPUT_DIR_SOLID_MASK
            },
            'blurred': {
                'enabled': config.OUTPUT_BLURRED,
                'folder_name': config.OUTPUT_DIR_BLURRED
            },
        }
        self.enabled_outputs = {name for name, info in self.output_settings.items() if info['enabled']}
        self.mask_fill_value = int(np.clip(config.MASK_FILL_VALUE, 0, 255))
        self.blur_kernel_size = config.BLUR_KERNEL_SIZE if config.BLUR_KERNEL_SIZE % 2 == 1 else config.BLUR_KERNEL_SIZE + 1
        self.blur_sigma = max(0, config.BLUR_SIGMA)
        
        # Initialize debug visualizer if enabled
        self.debug_visualizer = None
        if config.DEBUG_MODE:
            self.debug_visualizer = DebugVisualizer(config.DEBUG_OUTPUT_FOLDER)
            logger.info(f"Debug mode enabled - previews will be saved to {config.DEBUG_OUTPUT_FOLDER}")
        
        logger.info("DICOM PHI Anonymizer initialized successfully")
    
    def process_dicom(self, input_path: str, file_name: str, output_paths: dict) -> bool:
        """
        Process a single DICOM file.
        
        Args:
            input_path: Path to input DICOM file
            file_name: Original file name for saving outputs
            output_paths: Mapping of output version names to directories
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Processing: {input_path}")
            
            # Read DICOM
            ds, pixel_array, original_photometric, original_min, original_max, original_dtype = read_dicom(input_path)
            
            # pixel_array is already normalized to uint8 from read_dicom
            pixel_array_uint8 = pixel_array.copy()
            
            version_frames = {name: [] for name in output_paths.keys()}
            stack_axis = None
            frame_base_name = Path(file_name).stem if file_name else ""
            
            # Handle multi-frame DICOMs
            # pydicom typically returns: (frames, height, width) or (height, width, frames)
            # or for color: (frames, height, width, samples) or (height, width, frames, samples)
            if len(pixel_array_uint8.shape) == 3:
                if pixel_array_uint8.shape[0] < pixel_array_uint8.shape[2]:
                    # (height, width, frames)
                    num_frames = pixel_array_uint8.shape[2]
                    if config.PROCESS_ALL_FRAMES and num_frames > 1:
                        logger.info(f"Processing multi-frame DICOM with {num_frames} frames (h, w, frames format)")
                        stack_axis = 2
                        for frame_idx in range(num_frames):
                            frame = pixel_array_uint8[:, :, frame_idx]
                            frame_name = f"{frame_base_name}_frame_{frame_idx}" if config.DEBUG_MODE else ""
                            inpainted_frame, combined_mask, _ = self._process_single_frame(frame, frame_name)
                            self._accumulate_frame_versions(version_frames, frame, inpainted_frame, combined_mask)
                    else:
                        stack_axis = 2 if num_frames > 1 else None
                        frame = pixel_array_uint8[:, :, 0] if num_frames > 1 else pixel_array_uint8
                        frame_name = frame_base_name if config.DEBUG_MODE else ""
                        inpainted_frame, combined_mask, _ = self._process_single_frame(frame, frame_name)
                        repeat = num_frames if num_frames > 1 else 1
                        for _ in range(repeat):
                            self._accumulate_frame_versions(
                                version_frames, frame, inpainted_frame, combined_mask, replicate=(repeat > 1)
                            )
                elif pixel_array_uint8.shape[0] > pixel_array_uint8.shape[2]:
                    # (frames, height, width)
                    num_frames = pixel_array_uint8.shape[0]
                    if config.PROCESS_ALL_FRAMES and num_frames > 1:
                        logger.info(f"Processing multi-frame DICOM with {num_frames} frames (frames, h, w format)")
                        stack_axis = 0
                        for frame_idx in range(num_frames):
                            frame = pixel_array_uint8[frame_idx, :, :]
                            frame_name = f"{frame_base_name}_frame_{frame_idx}" if config.DEBUG_MODE else ""
                            inpainted_frame, combined_mask, _ = self._process_single_frame(frame, frame_name)
                            self._accumulate_frame_versions(version_frames, frame, inpainted_frame, combined_mask)
                    else:
                        stack_axis = 0 if num_frames > 1 else None
                        frame = pixel_array_uint8[0, :, :] if num_frames > 1 else pixel_array_uint8[0, :, :]
                        frame_name = frame_base_name if config.DEBUG_MODE else ""
                        inpainted_frame, combined_mask, _ = self._process_single_frame(frame, frame_name)
                        repeat = num_frames if num_frames > 1 else 1
                        for _ in range(repeat):
                            self._accumulate_frame_versions(
                                version_frames, frame, inpainted_frame, combined_mask, replicate=(repeat > 1)
                            )
                else:
                    frame_name = frame_base_name if config.DEBUG_MODE else ""
                    inpainted_frame, combined_mask, _ = self._process_single_frame(pixel_array_uint8, frame_name)
                    self._accumulate_frame_versions(version_frames, pixel_array_uint8, inpainted_frame, combined_mask)
            elif len(pixel_array_uint8.shape) == 4:
                logger.warning("4D DICOM detected (likely color multi-frame). Processing first frame only.")
                if pixel_array_uint8.shape[0] < pixel_array_uint8.shape[2]:
                    frame = pixel_array_uint8[:, :, 0, :]
                else:
                    frame = pixel_array_uint8[0, :, :, :]
                if frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                frame_name = frame_base_name if config.DEBUG_MODE else ""
                inpainted_frame, combined_mask, _ = self._process_single_frame(frame, frame_name)
                self._accumulate_frame_versions(version_frames, frame, inpainted_frame, combined_mask)
            else:
                frame_name = frame_base_name if config.DEBUG_MODE else ""
                inpainted_frame, combined_mask, _ = self._process_single_frame(pixel_array_uint8, frame_name)
                self._accumulate_frame_versions(version_frames, pixel_array_uint8, inpainted_frame, combined_mask)
            
            version_arrays = self._assemble_version_arrays(version_frames, stack_axis)
            if not version_arrays:
                logger.warning("No output generated; defaulting to original image.")
                version_arrays['inpainted'] = pixel_array_uint8
            
            for version_name, array in version_arrays.items():
                if version_name not in output_paths:
                    continue
                ds_copy = ds.copy()
                output_file = output_paths[version_name] / file_name
                save_dicom(
                    ds_copy,
                    array,
                    str(output_file),
                    original_min,
                    original_max,
                    original_dtype,
                    original_photometric
                )
            
            logger.info(f"Successfully processed: {file_name}")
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
            Tuple of (inpainted_image, combined_mask, detections)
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
        
        return inpainted, combined_mask, phi_detections
    
    def _prepare_output_paths(self, base_output_path: Path) -> dict:
        paths = {}
        base_output_path.mkdir(parents=True, exist_ok=True)
        for name, info in self.output_settings.items():
            if not info['enabled']:
                continue
            target_dir = base_output_path / info['folder_name']
            target_dir.mkdir(parents=True, exist_ok=True)
            paths[name] = target_dir
        return paths
    
    def _accumulate_frame_versions(
        self,
        storage: dict,
        original_frame: np.ndarray,
        inpainted_frame: np.ndarray,
        mask: np.ndarray,
        replicate: bool = False
    ):
        outputs = self._build_frame_outputs(storage.keys(), original_frame, inpainted_frame, mask)
        for name, frame in outputs.items():
            storage[name].append(frame.copy() if replicate else frame)
    
    def _build_frame_outputs(
        self,
        target_versions,
        original_frame: np.ndarray,
        inpainted_frame: np.ndarray,
        mask: np.ndarray
    ) -> dict:
        targets = set(target_versions)
        outputs = {}
        if 'inpainted' in targets:
            outputs['inpainted'] = inpainted_frame.copy()
        if 'solid_mask' in targets:
            outputs['solid_mask'] = self._apply_solid_mask(original_frame, mask)
        if 'blurred' in targets:
            outputs['blurred'] = self._apply_blur(original_frame, mask)
        return outputs
    
    def _apply_solid_mask(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = image.copy()
        if np.sum(mask > 0) == 0:
            return result
        mask_binary = mask > 0
        if len(result.shape) == 2:
            result[mask_binary] = self.mask_fill_value
        else:
            mask_3d = mask_binary[:, :, None]
            result[mask_3d] = self.mask_fill_value
        return result
    
    def _apply_blur(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        result = image.copy()
        if np.sum(mask > 0) == 0:
            return result
        blurred = cv2.GaussianBlur(
            image,
            (self.blur_kernel_size, self.blur_kernel_size),
            self.blur_sigma
        )
        mask_binary = mask > 0
        if len(result.shape) == 2:
            result[mask_binary] = blurred[mask_binary]
        else:
            mask_3d = mask_binary[:, :, None]
            result = np.where(mask_3d, blurred, result)
        return result
    
    def _assemble_version_arrays(self, version_frames: dict, stack_axis: Optional[int]) -> dict:
        arrays = {}
        for name, frames in version_frames.items():
            if not frames:
                continue
            if stack_axis is None:
                arrays[name] = frames[0]
            else:
                arrays[name] = np.stack(frames, axis=stack_axis)
        return arrays
    
    def process_folder(self, input_folder: str, output_folder: str):
        """
        Process all DICOM files in a folder.
        
        Args:
            input_folder: Path to input folder containing DICOM files
            output_folder: Path to output folder for anonymized DICOMs
        """
        input_path = Path(input_folder)
        base_output_path = Path(output_folder)
        output_paths = self._prepare_output_paths(base_output_path)
        
        if not output_paths:
            logger.error("No output versions enabled. Enable at least one output flag in config.py.")
            return
        
        # Find all DICOM files
        dicom_files = list(input_path.glob("*.dcm"))
        
        if not dicom_files:
            logger.warning(f"No .dcm files found in {input_folder}")
            return
        
        logger.info(f"Found {len(dicom_files)} DICOM file(s) to process")
        
        # Process each file
        success_count = 0
        for dicom_file in dicom_files:
            if self.process_dicom(str(dicom_file), dicom_file.name, output_paths):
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

