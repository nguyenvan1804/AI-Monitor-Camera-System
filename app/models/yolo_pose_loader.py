import numpy as np
import cv2
import os
import onnxruntime as ort
from ultralytics import YOLO
import logging
import platform
import torch 
import sys

logger = logging.getLogger(__name__)

class YoloPose:
    PATH = os.environ.get("YOLO_WEIGHTS_PATH", "models/yolo11m-pose.onnx")
    CONF_THRESH = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.8"))
    IOU_THRESH = float(os.environ.get("YOLO_IOU_THRESHOLD", "0.8"))

    def __init__(self, chunked: bytes = None):
        self._bytes = chunked
        self.model = YOLO(YoloPose.PATH)
        self.device = self._get_device()
        self.classes = self.model.names

    def _get_device(self):
        """Gets best device for your system."""
        system = platform.system().lower()

        # có CUDA
        if torch.cuda.is_available():
            return "cuda"
        else:
            # không có CUDA, là Mac
            if system == "darwin":
                # Kiểm tra hỗ trợ MPS
                if torch.backends.mps.is_available() and torch.backends.mps.is_built():
                    return "mps"
                else:
                    # Mac không có MPS (Mac Intel) → CPU
                    return "cpu"
            else:
                # 3. Không phải Mac, không có CUDA → CPU
                return "cpu"


    async def __call__(self):
        """Main callable for inference"""
        frame = self._get_image_from_chunked()
        results = self.score_frame(frame)
        frame, labels = self.plot_boxes(results, frame)
        return frame, labels

    def _get_image_from_chunked(self):
        """Convert raw bytes to OpenCV image (numpy array)"""
        arr = np.asarray(bytearray(self._bytes), dtype=np.uint8)
        img = cv2.imdecode(arr, -1)
        return img

    def score_frame(self, frame):
        """Run ONNX inference using Ultralytics' ONNX Runtime"""
        from app.services.preprocessing import check_image_quality, auto_resize_for_inference
        
        # --- Preprocessing pipeline ---
        frame = auto_resize_for_inference(frame) 
        quality_ok = check_image_quality(frame)   
        
        if not quality_ok:
            logger.warning("Image failed quality check — results may be unreliable.")
        
        # --- Model inference ---
        frame = [frame]
        results = self.model(
            frame,
            conf=YoloPose.CONF_THRESH,
            save_conf=True,
            iou=YoloPose.IOU_THRESH,
        )
        return results


    def extract_detections(self, results):
        detections = []
        for r in results:
            boxes = r.boxes
            keypoints = getattr(r, "keypoints", None)

            for i, box in enumerate(boxes):
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = self.model.names[cls]

                kp_list = []
                if keypoints is not None:
                    kp_xy = keypoints.xy[i].tolist()
                    kp_list = [(float(x), float(y)) for x, y in kp_xy]

                detections.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": xyxy,
                    "keypoints": kp_list
                })
        return detections

    def plot_boxes(self, results, frame):
        labels = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                c = box.cls
                l = self.model.names[int(c)]
                labels.append(l)

            if hasattr(r, "keypoints") and r.keypoints is not None:
                for kp in r.keypoints.xy:
                    for x, y in kp:
                        cv2.circle(frame, (int(x), int(y)), 3, (0,255,0), -1)

        frame = results[0].plot()
        return frame, labels
    
    def estimate_posture(self, results):
        from app.services.postprocessing import run_demo

        postures = []
        for r in results:
            keypoints = r.get("keypoints")
            bbox = r.get("bbox", None)
            if not keypoints or len(keypoints) == 0:
                logger.warning("⚠️ Không tìm thấy keypoints hợp lệ trong một detection.")
                continue

            if not bbox or len(bbox) != 4:
                logger.warning("⚠️ Không tìm thấy bbox hợp lệ trong một detection.")
                continue

            posture = run_demo(keypoints, bbox=bbox)
            postures.append({"posture":posture})

        if not postures:
            logger.warning("⚠️ Không tìm thấy keypoints hợp lệ trong results")
        return postures
    
    def draw_labels(self, frame, detections):
        """
        Draw bounding boxes and keypoints on the frame
        """
        import cv2

        for det in detections:
            # Nếu là dict, lấy theo key
            if isinstance(det, dict):
                bbox = det.get("bbox", [0, 0, 0, 0])
                conf = det.get("confidence", 0)
                cls_id = det.get("class_id", -1)
                keypoints = det.get("keypoints", [])
            else:
                # Nếu là list/array, fallback kiểu cũ
                bbox = det[:4]
                conf = det[4] if len(det) > 4 else 0
                cls_id = int(det[5]) if len(det) > 5 else -1
                keypoints = det[6:] if len(det) > 6 else []

            x1, y1, x2, y2 = map(int, bbox)

            # Vẽ bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Hiển thị tên class và độ tin cậy
            cv2.putText(
                frame,
                f"ID:{cls_id} {conf:.2f}",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # Vẽ keypoints (nếu có)
            for i in range(0, len(keypoints), 2):
                x, y = int(keypoints[i]), int(keypoints[i + 1])
                cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)

        return frame