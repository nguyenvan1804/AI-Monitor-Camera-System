# Convert to .onnx format
from ultralytics import YOLO
model = YOLO("models/yolo11x-pose.pt")
model.export(format="onnx")