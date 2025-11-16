# Pipeline / System Flow

This document explains what happens behind the scenes when processing a DICOM file.

## High-Level Pipeline

```mermaid
graph TD
    A[DICOM Input] --> B[Read & Normalize]
    B --> C[Text Detection]
    C --> D[PHI Identification]
    D --> E[Mask Creation]
    E --> F[Inpainting]
    F --> G[Cleanup Pass]
    G --> H[Save DICOM]
    
    C --> C1[Original Image]
    C --> C2[Inverted Image]
    C1 --> C3[Merge Results]
    C2 --> C3
    
    E --> E1[Precise Pixel Detection]
    E1 --> E2[Mask Refinement]
    
    F --> F1[First Inpaint]
    G --> G1[Detect Remaining]
    G1 --> G2[Second Inpaint]
    
    style A fill:#e1f5ff
    style H fill:#c8e6c9
    style D fill:#fff9c4
    style E1 fill:#ccccff
```

## Detailed Pipeline Stages

### Stage 1: DICOM Reading

```mermaid
flowchart LR
    A[.dcm File] --> B[Read Metadata]
    B --> C[Extract Pixel Array]
    C --> D[Get Photometric Interpretation]
    D --> E[Normalize to uint8]
    E --> F[Ready for Processing]
    
    style A fill:#e1f5ff
    style F fill:#c8e6c9
```

**What happens:**
- Reads DICOM file using pydicom
- Extracts pixel data (handles various bit depths)
- Preserves photometric interpretation (MONOCHROME1/2)
- Normalizes to 0-255 range for processing
- Stores original properties for restoration

### Stage 2: Dual-Pass Text Detection

```mermaid
flowchart TD
    A[Original Image] --> B[OCR Pass 1]
    B --> C{Good Results?}
    C -->|Yes| D[Use Original]
    C -->|No| E[Invert Image]
    E --> F[OCR Pass 2]
    F --> G[Compare Results]
    G --> H[Use Best/Merge]
    D --> I[All Text Detections]
    H --> I
    
    style C fill:#fff9c4
    style I fill:#c8e6c9
```

**Why dual-pass?**
- Some text is clearer in inverted form
- Improves detection accuracy
- Catches faint or blended text

**Detection methods:**
- EasyOCR for robust text recognition
- Confidence threshold filtering
- Bounding box extraction

### Stage 3: PHI Identification

```mermaid
flowchart TD
    A[All Text Detections] --> B[Check Keywords]
    B --> C[Check Patterns]
    C --> D[Find Nearby Text]
    D --> E[Find Same-Line Text]
    E --> F[PHI Text Regions]
    
    B --> B1[Direct Match]
    B --> B2[Case Insensitive]
    
    C --> C1[Date Patterns]
    C --> C2[SSN Patterns]
    C --> C3[ID Patterns]
    
    style F fill:#ffcccc
```

**Identification strategies:**
1. **Keyword matching** - Direct PHI keyword detection
2. **Pattern matching** - Regex for dates, SSN, IDs
3. **Nearby detection** - Text within 100px of PHI labels
4. **Same-line detection** - Text on same horizontal line

### Stage 4: Precise Mask Creation

```mermaid
flowchart TD
    A[PHI Detections] --> B[For Each Detection]
    B --> C[Extract ROI]
    C --> D[Edge Detection]
    C --> E[Variance Analysis]
    C --> F[Gradient Analysis]
    C --> G[Adaptive Threshold]
    
    D --> H[Combine Methods]
    E --> H
    F --> H
    G --> H
    
    H --> I[Text Pixel Mask]
    I --> J[Group by Line]
    J --> K[Merge Masks]
    K --> L[Refine Mask]
    
    style I fill:#ccccff
    style L fill:#c8e6c9
```

**Precise detection methods:**
- **Canny edge detection** - Finds text edges
- **Local variance** - High variance = text
- **Gradient magnitude** - Strong gradients = text
- **Adaptive thresholding** - Handles varying backgrounds

**Result:** Mask only covers actual text pixels, not background

### Stage 5: Inpainting

```mermaid
flowchart LR
    A[Original Image] --> B[Apply Mask]
    B --> C[Inpaint Algorithm]
    C --> D[First Result]
    D --> E{Cleanup Needed?}
    E -->|Yes| F[Detect Remaining]
    F --> G[Second Inpaint]
    G --> D
    E -->|No| H[Final Image]
    
    style C fill:#ccccff
    style H fill:#c8e6c9
```

**Inpainting process:**
- Uses Navier-Stokes algorithm (default)
- Small radius (3px) to preserve scan data
- Single iteration to minimize interference
- Optional cleanup pass for remaining traces

### Stage 6: Cleanup & Save

```mermaid
flowchart TD
    A[Inpainted Image] --> B[Detect Remaining Text]
    B --> C{Found?}
    C -->|Yes| D[Create Cleanup Mask]
    D --> E[Second Inpaint]
    E --> A
    C -->|No| F[Restore Original Range]
    F --> G[Preserve Metadata]
    G --> H[Save DICOM]
    
    style H fill:#c8e6c9
```

**Final steps:**
- Detect any remaining text traces
- Inpaint cleanup regions if needed
- Convert back to original pixel range
- Preserve photometric interpretation
- Save with new SOP Instance UID

## Data Flow Diagram

```mermaid
graph LR
    subgraph Input
        A[DICOM File]
    end
    
    subgraph Processing
        B[Pixel Array<br/>uint8]
        C[Text Detections<br/>List of bboxes]
        D[PHI Detections<br/>Filtered list]
        E[Text Mask<br/>Binary image]
        F[Inpainted Image<br/>uint8]
    end
    
    subgraph Output
        G[Anonymized DICOM]
    end
    
    A --> B
    B --> C
    C --> D
    D --> E
    B --> E
    E --> F
    B --> F
    F --> G
    
    style A fill:#e1f5ff
    style G fill:#c8e6c9
    style E fill:#ccccff
```

## Performance Considerations

### Processing Time

```mermaid
graph TD
    A[File Size] --> B[Processing Time]
    C[Text Amount] --> B
    D[Image Resolution] --> B
    E[OCR Speed] --> B
    
    B --> F[Typical: 5-30s per file]
    
    style F fill:#fff9c4
```

**Factors affecting speed:**
- Image resolution (larger = slower)
- Number of text regions
- OCR processing time
- Inpainting complexity

### Memory Usage

- Stores full image in memory during processing
- Typical usage: 100-500 MB per file
- Multi-frame DICOMs processed sequentially

## Error Handling

```mermaid
flowchart TD
    A[Process File] --> B{Read Success?}
    B -->|No| C[Log Error]
    B -->|Yes| D{OCR Success?}
    D -->|No| E[Skip File]
    D -->|Yes| F{Inpaint Success?}
    F -->|No| G[Log Error]
    F -->|Yes| H[Save File]
    
    C --> I[Continue Next]
    E --> I
    G --> I
    H --> I
    
    style C fill:#ffcccc
    style E fill:#ffcccc
    style G fill:#ffcccc
    style H fill:#c8e6c9
```

**Error recovery:**
- Continues processing other files on error
- Logs detailed error messages
- Preserves original files on failure

---

**Next:** Explore the [Architecture](ARCHITECTURE.md) for technical details.

