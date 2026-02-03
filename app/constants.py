"""
Application constants
"""

# API Version
API_V1_PREFIX = "/api/v1"

# Model Constants
DEFAULT_MODEL_PATH = "models/yolov11n-pose.onnx"
# DEFAULT_MODEL_PATH = "models/best.pt"
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_IOU_THRESHOLD = 0.8

# Image Processing
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/jpg"}
SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Pose Keypoints (COCO format - 17 keypoints)
POSE_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle"
]

# Pose Skeleton Connections (for visualization)
POSE_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # Face
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Upper body
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # Lower body
    (5, 11), (6, 12)  # Torso
]

