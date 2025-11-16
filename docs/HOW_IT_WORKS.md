# How It Works

## The Problem

Medical DICOM images often contain **burnt-in text** - patient information that's directly embedded in the pixel data. This text can include:

- Patient names
- Medical record numbers (MRN)
- Dates of birth
- Study dates
- Institution names
- And many other Protected Health Information (PHI) fields

Simply removing DICOM metadata tags isn't enough - the text is literally drawn on the image itself, making it visible to anyone who views the scan.

## The Solution

**DICOM PHI Anonymizer** automatically:

1. **Detects** all text in DICOM images using advanced OCR
2. **Identifies** which text contains PHI using keyword matching
3. **Masks** only the text pixels (preserving medical scan data)
4. **Removes** the text using intelligent inpainting
5. **Preserves** the original image quality and colors

The result? Clean, anonymized DICOM files with all PHI text removed, while keeping the medical image intact and diagnostically useful.

## High-Level Flow

```mermaid
graph LR
    A[DICOM File<br/>with PHI Text] --> B[Read Image]
    B --> C[Detect All Text<br/>OCR]
    C --> D[Identify PHI Text<br/>Keyword Matching]
    D --> E[Create Precise Mask<br/>Text Pixels Only]
    E --> F[Inpaint Text<br/>Remove & Fill]
    F --> G[Clean Anonymized<br/>DICOM File]
    
    style A fill:#ffcccc
    style G fill:#ccffcc
    style D fill:#ffffcc
    style E fill:#ccccff
```

## Key Features

### 🎯 **Precise Detection**
- Uses EasyOCR for robust text detection
- Tries both original and inverted images for better accuracy
- Detects faint, blended, or partial text

### 🎨 **Smart Masking**
- Only masks actual text pixels, not entire regions
- Preserves medical scan structures
- Handles multi-line text and nearby values

### 🖼️ **Natural Inpainting**
- Uses Navier-Stokes algorithm for smooth results
- Maintains original image colors
- Minimal interference with scan data

### 🔄 **Batch Processing**
- Processes entire folders automatically
- Handles single and multi-frame DICOMs
- Preserves original metadata

## What Makes It Different?

Unlike simple cropping or blacking out regions, this system:

- ✅ **Preserves diagnostic quality** - Only removes text, not medical structures
- ✅ **Pixel-accurate** - Masks exactly what needs to be removed
- ✅ **Intelligent** - Understands context and relationships between labels and values
- ✅ **Configurable** - Customize keywords, thresholds, and methods
- ✅ **Production-ready** - Handles edge cases and various DICOM formats

## Use Cases

- **Research**: Share medical images without PHI
- **Training**: Create datasets for ML models
- **Compliance**: Meet HIPAA and GDPR requirements
- **Collaboration**: Share scans with external partners safely

## Next Steps

Want to dive deeper? Check out:

- **[Process Flow](PROCESS.md)** - Step-by-step user guide
- **[Pipeline Details](PIPELINE.md)** - What happens behind the scenes
- **[Architecture](ARCHITECTURE.md)** - Technical deep dive
- **[Planning](PLANNING.md)** - Future improvements

---

**Ready to get started?** See the [README](../README.md) for installation and quick start instructions.

