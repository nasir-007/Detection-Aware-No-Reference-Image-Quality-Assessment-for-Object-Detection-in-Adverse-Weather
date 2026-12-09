"""Constants of the benchmark construction (paper Section III and Table `tab:detector-settings`)."""

CONDITIONS = ("Day", "Night", "Rain", "Fog")
ZONES = ("Close", "Mid", "Long", "Far")

# Stage 1 detector (YOLOv8n, COCO-pretrained)
SELECTION_MODEL = "yolov8n.pt"
IMGSZ = 640
NMS_IOU = 0.7
CONF_PASS1 = 0.50
CONF_PASS2 = 0.20

# COCO indices: person, bicycle, car, motorcycle, bus, truck
TARGET_CLASSES = (0, 1, 2, 3, 5, 7)
CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Eq. (zone): normalized bounding-box area a = (w*h)/(W*H)
#   Close 0.05 <= a <= 1.00 | Mid 0.015 <= a < 0.05 | Long 0.005 <= a < 0.015 | Far 0.001 <= a < 0.005
ZONE_BOUNDS = {
    "Close": (0.05, 1.00),
    "Mid": (0.015, 0.05),
    "Long": (0.005, 0.015),
    "Far": (0.001, 0.005),
}

# Quality filter (Section III-C2)
MIN_WIDTH, MIN_HEIGHT = 400, 300
BRIGHTNESS_OPEN_RANGE = (10.0, 248.0)  # mean gray must lie strictly inside
MIN_STD = 5.0
MIN_LAPLACIAN_VAR = 5.0

# Centeredness: detection centre inside [0.10, 0.90] x [0.10, 0.90]
CENTER_RANGE = (0.10, 0.90)

# Day/Night auto-classification (Section III-C3)
NIGHT_BRIGHTNESS_THRESHOLD = 60.0

# Per-cell target (Section III-C4)
TARGET_PER_CELL = 125

# Stage 2 deduplication (Section III-D)
PHASH_SIZE = 16             # 16 x 16 -> 256-bit hash
PHASH_MAX_HAMMING = 8       # reject if distance <= 8

# Output
JPEG_QUALITY = 95
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
