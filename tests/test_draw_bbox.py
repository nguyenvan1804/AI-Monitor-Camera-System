import cv2
import numpy as np
from ultralytics import YOLO
import requests


# ==========================
#  HÀM LOAD ẢNH (local + URL)
# ==========================
def load_image(path):
    if path.startswith("http://") or path.startswith("https://"):
        resp = requests.get(path)
        img_arr = np.frombuffer(resp.content, np.uint8)
        return cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    return cv2.imread(path)


# ==========================
#  FIX KEYPOINTS (tự động reshape)
# ==========================
def normalize_kps(kps, w, h):
    kps = np.array(kps, dtype=float)

    if kps.ndim == 3 and kps.shape[1] == 1:
        kps = kps.reshape(kps.shape[0], kps.shape[2])

    # nếu normalized (0..1) thì scale lên pixel
    if np.max(kps[:, :2]) <= 1.01:
        kps[:, 0] *= w
        kps[:, 1] *= h

    return kps


# ==========================
#  BBOX / QUAD / SKELETON UTILS
# ==========================
def normalize_box_coords(x1, y1, x2, y2):
    return int(min(x1, x2)), int(min(y1, y2)), int(max(x1, x2)), int(max(y1, y2))


def draw_bbox(img, bbox, color, thickness=2):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)


def draw_quad(img, pts, color, thickness=2):
    pts = pts.astype(int)
    for i in range(4):
        p1 = tuple(pts[i])
        p2 = tuple(pts[(i + 1) % 4])
        cv2.line(img, p1, p2, color, thickness)


COCO_SKELETON = [
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 6),
    (11, 12),
    (5, 11), (6, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]


def draw_skeleton(img, kps, color=(0, 165, 255), thickness=2):
    # kps: numpy array (K, >=2)
    for a, b in COCO_SKELETON:
        if a < len(kps) and b < len(kps):
            x1, y1 = kps[a][:2]
            x2, y2 = kps[b][:2]
            cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)


def draw_text(img, text, org, scale=0.6, color=(255, 255, 255), thickness=1, bgcolor=(0, 0, 0)):
    # vẽ text với background nhỏ để dễ đọc
    x, y = int(org[0]), int(org[1])
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + 4), bgcolor, -1)
    cv2.putText(img, text, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


# ==========================
#  MAIN
# ==========================
def process_image(input_path, output_path, model_path="models/yolo11m-pose.pt"):
    img = load_image(input_path)
    assert img is not None, f"Không thể đọc ảnh: {input_path}"

    h, w = img.shape[:2]
    model = YOLO(model_path)
    result = model(img)[0]  # lấy frame đầu tiên / single image

    # --- Lấy detection boxes (nếu có)
    det_boxes = []
    det_scores = []
    if hasattr(result, "boxes") and result.boxes is not None and len(result.boxes) > 0:
        boxes_obj = result.boxes
        # Thử lấy xyxy và conf dưới nhiều dạng
        if hasattr(boxes_obj, "xyxy"):
            xyxy = boxes_obj.xyxy.cpu().numpy() if hasattr(boxes_obj.xyxy, "cpu") else np.array(boxes_obj.xyxy)
            det_boxes = [tuple(map(float, b)) for b in xyxy]  # list of (x1,y1,x2,y2)
        if hasattr(boxes_obj, "conf"):
            confs = boxes_obj.conf.cpu().numpy() if hasattr(boxes_obj.conf, "cpu") else np.array(boxes_obj.conf)
            det_scores = [float(c) for c in confs]
        # if conf not available, fill with 1.0
        if len(det_scores) != len(det_boxes):
            det_scores = [1.0] * len(det_boxes)

    # Vẽ detection boxes (model bbox)
    for i, box in enumerate(det_boxes):
        x1, y1, x2, y2 = map(int, box)
        draw_bbox(img, (x1, y1, x2, y2), color=(255, 255, 0), thickness=2)  # cyan-ish (BGR: blue+green)
        label = f"{det_scores[i]:.2f}"
        draw_text(img, label, (x1, y1 - 6), scale=0.5, color=(0, 0, 0), thickness=1, bgcolor=(255, 255, 0))

    # --- Lấy keypoints (nếu có)
    kp_list = []
    if hasattr(result, "keypoints") and result.keypoints is not None and len(result.keypoints) > 0:
        # result.keypoints có thể là list-like; chuẩn hóa về list numpy
        raw_kps = result.keypoints
        # raw_kps[i] có thể có thuộc tính .xy hoặc .xyx hoặc .xy (tùy version)
        for entry in raw_kps:
            # cố gắng truy xuất nhiều cách
            if hasattr(entry, "xy") and entry.xy is not None:
                arr = entry.xy.cpu().numpy() if hasattr(entry.xy, "cpu") else np.array(entry.xy)
                # arr shape có thể (1, K, 3) hoặc (K,3)
                if arr.ndim == 3:
                    arr = arr[0]
                kp_list.append(arr)
            elif hasattr(entry, "xyxy") and entry.xyxy is not None:
                # fallback (ít khả năng)
                arr = entry.xyxy.cpu().numpy() if hasattr(entry.xyxy, "cpu") else np.array(entry.xyxy)
                if arr.ndim == 3:
                    arr = arr[0]
                kp_list.append(arr)
            else:
                # nếu entry bản thân đã là list/np.array
                arr = np.array(entry)
                if arr.ndim == 3 and arr.shape[0] == 1:
                    arr = arr[0]
                kp_list.append(arr)

    # Nếu không có keypoints ở result.keypoints, nhưng boxes có thể có keypoints bên trong boxes.keypoints (rare)
    if len(kp_list) == 0 and hasattr(result, "boxes") and hasattr(result.boxes, "keypoints") and result.boxes.keypoints is not None:
        raw = result.boxes.keypoints
        arr = raw.cpu().numpy() if hasattr(raw, "cpu") else np.array(raw)
        # arr shape (N, K, 3)
        for r in arr:
            kp_list.append(r)

    # --- Duyệt kp_list và vẽ per-person (kèm 3 bbox vùng thân)
    for idx, raw_kps in enumerate(kp_list):
        # chuẩn hóa về (K,3) hoặc (K,2)
        kps = normalize_kps(raw_kps, w, h)

        # vẽ skeleton và keypoints
        draw_skeleton(img, kps, color=(0, 165, 255), thickness=3)
        for pt in kps[:, :2]:
            cv2.circle(img, (int(pt[0]), int(pt[1])), 5, (0, 0, 255), -1)

        # tạo 3 bbox vùng thân theo index COCO
        # chú ý: nếu một keypoint không tin cậy (nan hoặc inf) thì skip
        # lấy x,y an toàn bằng điều kiện len và finite
        def safe_xy(kps_arr, i):
            if i < 0 or i >= len(kps_arr):
                return None
            x = float(kps_arr[i][0]); y = float(kps_arr[i][1])
            if np.isfinite(x) and np.isfinite(y):
                return (x, y)
            return None

        # lấy các điểm
        p6 = safe_xy(kps, 6)   # R-shoulder
        p11 = safe_xy(kps, 11) # L-hip
        p12 = safe_xy(kps, 12) # R-hip
        p13 = safe_xy(kps, 13) # L-knee
        p14 = safe_xy(kps, 14) # R-knee
        p15 = safe_xy(kps, 15) # L-ankle

        # upper
        if p6 is not None and p11 is not None:
            bbox_upper = normalize_box_coords(p6[0], p6[1], p11[0], p11[1])
            draw_bbox(img, bbox_upper, (0, 0, 255), 4)   # đỏ

        # middle
        if p12 is not None and p13 is not None:
            bbox_middle = normalize_box_coords(p12[0], p12[1], p13[0], p13[1])
            draw_bbox(img, bbox_middle, (0, 255, 0), 4)    # xanh lá

        # lower
        if p14 is not None and p15 is not None:
            bbox_lower = normalize_box_coords(p14[0], p14[1], p15[0], p15[1])
            draw_bbox(img, bbox_lower, (255, 0, 0), 4)     # xanh dương

    # lưu kết quả
    cv2.imwrite(output_path, img)
    # print("Saved:", output_path)


# ==========================
#  CLI
# ==========================
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        # print("Usage: python pose_regions_draw.py input.jpg output.jpg [model_path]")
        exit()

    inp = sys.argv[1]
    out = sys.argv[2]
    model_path = sys.argv[3] if len(sys.argv) >= 4 else "models/yolo11m-pose.pt"

    process_image(inp, out, model_path)
