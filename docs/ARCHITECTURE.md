# Architecture

Technical documentation for engineers and contributors.

## System Overview

```mermaid
graph TB
    subgraph "Core Components"
        A[DICOMPHIAnonymizer<br/>Orchestrator]
        B[TextDetector<br/>OCR & PHI Matching]
        C[MaskCreator<br/>Precise Masking]
        D[Inpainter<br/>Text Removal]
        E[DICOMUtils<br/>File I/O]
    end
    
    subgraph "Supporting Modules"
        F[Config<br/>Settings]
        G[DebugVisualizer<br/>Preview Generation]
    end
    
    A --> B
    A --> C
    A --> D
    A --> E
    A --> G
    B --> F
    C --> F
    D --> F
    
    style A fill:#4a90e2
    style B fill:#50c878
    style C fill:#ff6b6b
    style D fill:#ffa500
    style E fill:#9b59b6
```

## Module Structure

### 1. DICOMPHIAnonymizer (`phi_anonymizer.py`)

**Role:** Main orchestrator and entry point

**Responsibilities:**
- Coordinates all processing steps
- Handles file I/O
- Manages multi-frame DICOMs
- Error handling and logging

**Key Methods:**
```python
process_dicom(input_path, output_path) -> bool
process_folder(input_folder, output_folder)
_process_single_frame(image) -> np.ndarray
```

**Dependencies:**
- All other modules
- Config for settings

### 2. TextDetector (`text_detector.py`)

**Role:** Text detection and PHI identification

**Responsibilities:**
- OCR using EasyOCR
- Dual-pass detection (original + inverted)
- PHI keyword matching
- Nearby text detection
- Same-line text detection

**Key Methods:**
```python
detect_text(image) -> List[Dict]
find_phi_text_regions(image, ...) -> List[Dict]
is_phi_related(text) -> bool
_find_nearby_text(phi_detections, all_detections) -> List[Dict]
_find_same_line_text(phi_detections, all_detections) -> List[Dict]
```

**Dependencies:**
- EasyOCR
- Config (keywords, thresholds)

### 3. MaskCreator (`mask_creator.py`)

**Role:** Precise text pixel masking

**Responsibilities:**
- Create masks from bounding boxes
- Precise text pixel detection
- Mask refinement
- Line-based grouping
- Remaining text detection

**Key Methods:**
```python
create_mask_from_detections(image_shape, detections, ...) -> np.ndarray
create_precise_text_mask(image, detections) -> np.ndarray
detect_remaining_text(image, original_mask) -> np.ndarray
refine_mask(mask, image, is_precise) -> np.ndarray
```

**Detection Methods:**
- Canny edge detection
- Local variance analysis
- Gradient magnitude
- Adaptive thresholding

### 4. Inpainter (`inpainter.py`)

**Role:** Text removal via inpainting

**Responsibilities:**
- Apply inpainting algorithms
- Handle grayscale and color images
- Multiple iterations if needed
- Preserve image quality

**Key Methods:**
```python
inpaint(image, mask) -> np.ndarray
```

**Algorithms:**
- Navier-Stokes (default)
- Telea (alternative)

### 5. DICOMUtils (`dicom_utils.py`)

**Role:** DICOM file operations

**Responsibilities:**
- Read DICOM files
- Extract pixel arrays
- Preserve metadata
- Save anonymized DICOMs
- Handle photometric interpretation

**Key Functions:**
```python
read_dicom(file_path) -> (dataset, pixel_array, ...)
save_dicom(dataset, pixel_array, output_path, ...)
normalize_to_uint8(pixel_array) -> np.ndarray
denormalize_from_uint8(pixel_array_uint8, ...) -> np.ndarray
```

**Dependencies:**
- pydicom
- numpy

### 6. DebugVisualizer (`debug_visualizer.py`)

**Role:** Debug preview generation

**Responsibilities:**
- Create visualization images
- Highlight detected text
- Generate overlay images
- Save preview files

**Key Methods:**
```python
create_preview_images(original, detections, mask, inpainted, filename)
_draw_text_regions(image, detections, mask) -> np.ndarray
```

## Data Structures

### Detection Dictionary

```python
{
    'bbox': List[Tuple[int, int]],  # 4 corner points
    'text': str,                    # Detected text
    'confidence': float             # OCR confidence (0-1)
}
```

### Configuration Structure

```python
# config.py
PHI_KEYWORDS: List[str]
TEXT_CONFIDENCE_THRESHOLD: float
TEXT_EXPANSION_PIXELS: int
USE_PRECISE_TEXT_MASK: bool
INPAINT_METHOD: str
INPAINT_RADIUS: int
DEBUG_MODE: bool
```

## Technology Stack

```mermaid
graph LR
    A[Python 3.8+] --> B[Core Libraries]
    B --> C[pydicom<br/>DICOM I/O]
    B --> D[OpenCV<br/>Image Processing]
    B --> E[EasyOCR<br/>Text Detection]
    B --> F[NumPy<br/>Array Operations]
    
    style A fill:#4a90e2
    style C fill:#50c878
    style D fill:#ff6b6b
    style E fill:#ffa500
    style F fill:#9b59b6
```

**Dependencies:**
- `pydicom >= 2.4.0` - DICOM file handling
- `opencv-python >= 4.8.0` - Image processing, inpainting
- `easyocr >= 1.7.0` - OCR engine
- `numpy >= 1.24.0` - Array operations
- `Pillow >= 10.0.0` - Image utilities
- `scikit-image >= 0.21.0` - Additional image processing

## Processing Pipeline Architecture

```mermaid
sequenceDiagram
    participant User
    participant Anonymizer
    participant DICOMUtils
    participant TextDetector
    participant MaskCreator
    participant Inpainter
    participant DebugViz

    User->>Anonymizer: process_dicom()
    Anonymizer->>DICOMUtils: read_dicom()
    DICOMUtils-->>Anonymizer: pixel_array, metadata
    
    Anonymizer->>TextDetector: find_phi_text_regions()
    TextDetector->>TextDetector: detect_text() [original]
    TextDetector->>TextDetector: detect_text() [inverted]
    TextDetector->>TextDetector: is_phi_related()
    TextDetector->>TextDetector: _find_nearby_text()
    TextDetector-->>Anonymizer: phi_detections
    
    Anonymizer->>MaskCreator: create_mask_from_detections()
    MaskCreator->>MaskCreator: create_precise_text_mask()
    MaskCreator-->>Anonymizer: mask
    
    Anonymizer->>Inpainter: inpaint()
    Inpainter-->>Anonymizer: inpainted_image
    
    Anonymizer->>MaskCreator: detect_remaining_text()
    MaskCreator-->>Anonymizer: remaining_mask
    Anonymizer->>Inpainter: inpaint() [cleanup]
    
    opt DEBUG_MODE
        Anonymizer->>DebugViz: create_preview_images()
    end
    
    Anonymizer->>DICOMUtils: save_dicom()
    DICOMUtils-->>Anonymizer: success
    Anonymizer-->>User: complete
```

## Key Design Decisions

### 1. Precise Pixel Masking

**Why:** Preserves medical scan data
- Only masks actual text pixels
- Uses multiple detection methods
- Avoids affecting anatomical structures

### 2. Dual-Pass Detection

**Why:** Improves accuracy
- Some text clearer in inverted form
- Merges results from both passes
- Handles varying image characteristics

### 3. Post-Processing Cleanup

**Why:** Removes remaining traces
- Detects faint text after first inpainting
- Conservative second pass
- Only checks previously masked regions

### 4. Configuration-Driven

**Why:** Flexibility and customization
- All parameters in config.py
- Easy to tune for different use cases
- No code changes needed for adjustments

## Extension Points

### Adding New PHI Keywords

Edit `config.py`:
```python
PHI_KEYWORDS = [
    # ... existing keywords
    "new_keyword",
]
```

### Custom Detection Methods

Extend `MaskCreator.create_precise_text_mask()`:
```python
# Add new detection method
new_method_result = your_detection_method(roi)
# Combine with existing methods
text_mask_roi = np.logical_or(text_mask_roi, new_method_result)
```

### Alternative Inpainting

Modify `Inpainter.inpaint()`:
```python
# Use different algorithm
inpainted = cv2.inpaint(image, mask, radius, cv2.INPAINT_YOUR_METHOD)
```

## Performance Characteristics

### Time Complexity

- **OCR:** O(n) where n = image pixels
- **Mask Creation:** O(m) where m = detection regions
- **Inpainting:** O(k) where k = masked pixels
- **Overall:** O(n + m + k) ≈ O(n) for typical images

### Space Complexity

- **Image Storage:** O(n) for pixel arrays
- **Masks:** O(n) for binary masks
- **Detections:** O(d) where d = number of detections
- **Overall:** O(n) dominated by image size

## Testing Strategy

```mermaid
graph TD
    A[Unit Tests] --> B[Component Tests]
    B --> C[Integration Tests]
    C --> D[End-to-End Tests]
    
    A --> A1[TextDetector]
    A --> A2[MaskCreator]
    A --> A3[Inpainter]
    
    C --> C1[DICOM I/O]
    C --> C2[Full Pipeline]
    
    D --> D1[Sample DICOMs]
    D --> D2[Batch Processing]
    
    style D fill:#c8e6c9
```

## Future Architecture Considerations

- **Parallel Processing:** Process multiple files concurrently
- **GPU Acceleration:** Use GPU for OCR and inpainting
- **Streaming:** Process large files without full memory load
- **API Service:** REST API for remote processing
- **Database Integration:** Track processed files and metadata

---

**Next:** See [Planning](PLANNING.md) for roadmap and future improvements.

