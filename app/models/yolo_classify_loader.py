import numpy as np
import cv2
import os
from ultralytics import YOLO

class YoloPoseClassify:
    PATH = os.environ.get("YOLO_WEIGHTS_PATH", "models/best (2).pt")
    CONF_THRESH = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.70"))

    def __init__(self, chunked: bytes = None):
        """Initializes a YOLO classification model"""
        self._bytes = chunked
        self.model = YOLO(YoloPoseClassify.PATH)

    async def __call__(self):
        """Main callable for classification inference"""
        frame = self._get_image_from_chunked()

        # --- Run inference ---
        results = self.model.predict(frame, task="classify", conf=YoloPoseClassify.CONF_THRESH)

        if not results:
            return frame, [{"label": "Unknown", "confidence": 0.0}]

        r = results[0]
        probs = r.probs
        top1 = probs.top1
        conf = float(probs.top1conf.item())
        label = self.model.names[top1]

        # --- Draw label on frame ---
        frame = self.plot_label(frame, label, conf)

        # --- Return frame and JSON-like result ---
        return frame, [{"label": label, "confidence": conf}]

    def _get_image_from_chunked(self):
        """Convert raw bytes to OpenCV image (numpy array)"""
        arr = np.asarray(bytearray(self._bytes), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img

    def score_frame(self, frame):
        """Run inference for classification model"""
        results = self.model.predict(frame, task="classify", conf=YoloPoseClassify.CONF_THRESH)

        if not results:
            return "Unknown", 0.0

        r = results[0]
        probs = r.probs
        top1 = probs.top1
        conf = float(probs.top1conf.item())
        label = self.model.names[top1]

        return label, conf
    
    def extract_detections(self, label, conf):
        """Return detection-style JSON (compatible with old format)"""
        return [{
            "label": label,
            "confidence": conf,
            "bbox": None,
            "keypoints": []
        }]

    def plot_label(self, frame, label, conf):
        """Draw predicted label and confidence on the image"""
        text = f"{label}: {conf:.2f}"
        cv2.putText(frame, text, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        return frame

    def crop_person_by_bbox(image: np.ndarray, bbox: list):
        # --- Validate ảnh ---
        if image is None or len(image.shape) < 2:
            raise ValueError("Invalid input image")

        if not bbox or len(bbox) != 4:
            raise ValueError("Bounding box must be [x1, y1, x2, y2]")

        # --- Scale cố định ---
        scale = 1.6

        h_img, w_img = image.shape[:2]
        x1, y1, x2, y2 = map(int, bbox)

        # --- Clamp lại biên ảnh ---
        x1 = max(0, min(x1, w_img - 1))
        y1 = max(0, min(y1, h_img - 1))
        x2 = max(0, min(x2, w_img))
        y2 = max(0, min(y2, h_img))

        # --- Tính tâm bbox ---
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        # --- Kích thước bbox gốc ---
        w = x2 - x1
        h = y2 - y1

        # --- Mở rộng theo scale ---
        new_w = w * scale
        new_h = h * scale

        # --- Tạo bbox mới từ tâm ---
        x1_new = int(cx - new_w / 2)
        y1_new = int(cy - new_h / 2)
        x2_new = int(cx + new_w / 2)
        y2_new = int(cy + new_h / 2)

        # --- Chặn không vượt biên ---
        x1_new = max(0, x1_new)
        y1_new = max(0, y1_new)
        x2_new = min(w_img, x2_new)
        y2_new = min(h_img, y2_new)

        # --- Crop ảnh ---
        cropped = image[y1_new:y2_new, x1_new:x2_new]

        if cropped.size == 0:
            print("⚠️ Warning: Cropped region is empty.")
            return None

        return cropped
