import torch
import numpy as np
import cv2
import os 
import platform
from ultralytics import YOLO

class YoloPose:
    PATH        = os.environ.get("YOLO_WEIGHTS_PATH", "/Users/nguyenhongvan/Documents/Đồ án tôt nghiệp/datn-2026/notebooks/vannguyenhong/yolo11n-pose.pt")
    CONF_THRESH = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.70"))

    def __init__(self, chunked: bytes = None):
        """Initializes a yolov11n-pose detector with a binary image, chunked (bytes): A binary image representation"""

        self._bytes = chunked
        self.model = self._load_model()
        self.device = self._get_device()
        self.classes = self.model.names

    def _get_device(self):
        """Gets best device for your system
        Returns:
            device (str): The device to use for YOLO for your system
        """
        if platform.system().lower() == "darwin":
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _load_model(self):
        model = YOLO(YoloPose.PATH)
        return model


    async def __call__(self):
        """This function is called when class is executed.
        It analyzes a single image passed to its constructor
        and returns the annotated image and its labels
        
        Returns:
            frame (numpy.ndarray): Frame with bounding boxes and labels ploted on it.
            labels (list(str)): The corresponding labels that were found
        """
        frame = self._get_image_from_chunked()
        results = self.score_frame(frame)
        frame, labels = self.plot_boxes(results, frame)
        return frame, set(labels)
    
    def _get_image_from_chunked(self):
        """Loads an openCV image from the raw image bytes passed by the API.

        Returns: 
            img (numpy.ndarray): opencv2 image object from the raw binary
        """
        arr = np.asarray(bytearray(self._bytes), dtype=np.uint8)
        img = cv2.imdecode(arr, -1)
        return img
    
    def score_frame(self, frame):
        """Scores a single image with a YoloPose model

        Arguments:
            frame (numpy.ndarray): input frame in numpy/list/tuple format.

        Returns:
            results list(ultralytics.engine.results.Results)): Labels and Coordinates of objects detected by model in the frame.
        """
        self.model.to(self.device)
        frame = [frame]
        results = self.model(
            frame, 
            conf=YoloPose.CONF_THRESH, 
            save_conf=True
        )
        return results

    def class_to_label(self, x):
        """For a given label value, return corresponding string label.
        Arguments:
            x (int): numeric label

        Returns:   
            class (str): corresponding string label
        """
        return self.classes[int(x)]

    def extract_detections(self, results):
        detections = []
        for r in results:
            boxes = r.boxes
            keypoints = getattr(r, "keypoints", None)

            for i, box in enumerate(boxes):
                xyxy = box.xyxy[0].tolist()   # [x1, y1, x2, y2]
                conf = float(box.conf[0])
                cls  = int(box.cls[0])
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
        """
        Plot bounding boxes + skeleton keypoints for pose estimation.
        """
        labels = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                c = box.cls
                l = self.model.names[int(c)]
                labels.append(l)

            if hasattr(r, "keypoints") and r.keypoints is not None:
                for kp in r.keypoints.xy:   # xy: tọa độ keypoints
                    for x, y in kp:
                        cv2.circle(frame, (int(x), int(y)), 3, (0,255,0), -1)

        # dùng built-in plot() để vẽ khung + keypoints luôn
        frame = results[0].plot()
        return frame, labels

