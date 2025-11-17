"""
Configuration file for DICOM PHI anonymizer
"""

# PHI keywords to detect (case-insensitive)
PHI_KEYWORDS = [
    "lob",
    "insured",
    "dba",
    "policynumber",
    "effdate",
    "expdate",
    "carrier",
    "valueddate",
    "claimnumber",
    "claimant",
    "claimstatus",
    "closeddate",
    "reporteddate",
    "dateofloss",
    "lossdescription",
    "losslocation",
    "state",
    "city",
    "medicalpaid",
    "medicalpaid2",
    "medicalpaid3",
    "medicalreserves",
    "medicalreserves2",
    "medicalreserves3",
    "indemnitypaid",
    "indemnitypaid2",
    "indemnitypaid3",
    "indemnitypaid4",
    "indemnitypaid5",
    "indemnitypaid6",
    "indemnityreserves",
    "indemnityreserves2",
    "indemnityreserves3",
    "indemnityreserves4",
    "indemnityreserves5",
    "indemnityreserves6",
    "expensespaid",
    "expensespaid2",
    "expensespaid3",
    "expensespaid4",
    "expensespaid5",
    "expensespaid6",
    "expensesreserves",
    "expensesreserves2",
    "expensesreserves3",
    "expensesreserves4",
    "expensesreserves5",
    "expensesreserves6",
    "totalpaid",
    "totalpaid2",
    "totalreserve",
    "totalreserve2",
    "totalincurredsource",
    "recoveries",
    "recoveries2",
    "recoveries3",
    "recoveries4",
    "recoveries5",
    "recoveries6",
    "totalmedical",
    "totalindemnity",
    "totalexpenses",
    "inferredcurrency",
    "pagenumber",
    "sheetname",
    "name",
    "patient",
    "patientname",
    "patient id",
    "patientid",
    "mrn",
    "medicalrecordnumber",
    "medical record number",
    "accession",
    "accessionnumber",
    "accession number",
    "studyid",
    "study id",
    "identifier",
    "id",
    "uid",
    "hospitalnumber",
    "hospital number",
    "dob",
    "dateofbirth",
    "date of birth",
    "birthdate",
    "birth date",
    "age",
    "sex",
    "gender",
    "examdate",
    "exam date",
    "scandate",
    "scan date",
    "study date",
    "date",
    "time",
    "timestart",
    "time start",
    "timeend",
    "time end",
    "physician",
    "referringphysician",
    "referring physician",
    "doctor",
    "radiologist",
    "institution",
    "hospital",
    "clinic",
    "department",
    "stationname",
    "station name",
    "technician",
    "operator",
    "address",
    "street",
    "zipcode",
    "zip code",
    "phone",
    "contact",
    "location",
    "room",
    "bed",
    "policy",
    "policy number",
    "claim id",
    "claimid",
    "member id",
    "memberid",
    "group id",
    "groupid",
    "payer",
    "insurance",
    "subscriber",
    "coverage",
    "ssn",
    "social security",
    "email",
]

# OCR settings
OCR_LANGUAGES = ['en']  # Add more languages if needed
OCR_GPU = True  # Set to True if you have GPU support
USE_OCR_PREPROCESSING = True  # Try enhanced versions of the image for low-quality scans
OCR_PREPROCESS_VARIANTS = 3  # Max number of preprocessed variants to try
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = 8
SHARPEN_SIGMA = 1.0
SHARPEN_AMOUNT = 0.6
GAMMA_CORRECTION = 0.85

# Text detection settings
TEXT_CONFIDENCE_THRESHOLD = 0.2  # Very low threshold to catch faint/partial text
TEXT_EXPANSION_PIXELS = 8  # More expansion to ensure full text coverage
USE_DUAL_PASS_DETECTION = True  # Try inverted image if original gives poor results
DETECT_ALL_TEXT_NEAR_PHI = True  # Detect all text near PHI labels, not just labeled text
NEARBY_TEXT_DISTANCE = 100  # Pixels - detect text within this distance of PHI labels
DETECT_SAME_LINE_TEXT = True  # Detect all text on the same line/row as PHI labels
LINE_TOLERANCE = 15  # Pixels - vertical tolerance for "same line" detection

# Inpainting settings
INPAINT_METHOD = 'ns'  # 'telea' or 'ns' (Navier-Stokes) - 'ns' generally gives better results
INPAINT_RADIUS = 3  # Smaller radius to preserve medical scan data
INPAINT_ITERATIONS = 1  # Single iteration to minimize interference
USE_PRECISE_TEXT_MASK = True  # Only mask actual text pixels, not entire bounding boxes
TEXT_PIXEL_THRESHOLD = 0.2  # Lower threshold for more sensitive text detection
CLEANUP_REMAINING_TEXT = True  # Post-process to remove any remaining text traces
CLEANUP_SENSITIVITY = 0.15  # Sensitivity for detecting remaining text (0-1, lower = more sensitive)

# Output versions
OUTPUT_INPAINTED = True  # Save inpainted version
OUTPUT_SOLID_MASK = True  # Save solid-color masked version
OUTPUT_BLURRED = True  # Save blurred version

OUTPUT_DIR_INPAINTED = "inpainted"
OUTPUT_DIR_SOLID_MASK = "masked"
OUTPUT_DIR_BLURRED = "blurred"

MASK_FILL_VALUE = 0  # Fill value (0-255) for solid mask version
BLUR_KERNEL_SIZE = 11  # Gaussian blur kernel size (must be odd)
BLUR_SIGMA = 10  # Gaussian blur sigma (0 = auto). Increase for stronger blur

# Processing settings
PROCESS_ALL_FRAMES = True  # For multi-frame DICOMs
VERBOSE = True  # Print progress messages

# Debug settings
DEBUG_MODE = True  # If True, generates preview images showing detected text
DEBUG_OUTPUT_FOLDER = "output_previews"  # Folder for debug preview images

