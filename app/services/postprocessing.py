"""
Result postprocessing utilities
"""

import numpy as np
from typing import List, Dict, Any
import logging
import math

from app.constants import POSE_KEYPOINTS

logger = logging.getLogger(__name__)

def postprocess_results(results, image_shape: tuple = None) -> List[Dict[str, Any]]:
    """
    Convert YOLO-Pose results to structured JSON format
    
    Args:
        results: YOLO model prediction results
        image_shape: Original image shape (height, width)
        
    Returns:
        List of detection dictionaries
    """
    detections = []
    
    try:
        # results is a list, get first item
        result = results[0] if isinstance(results, list) else results
        
        # Check if any detections
        if result.keypoints is None or len(result.keypoints) == 0:
            logger.info("No pose detections found")
            return detections
        
        # Get keypoints data
        keypoints_data = result.keypoints.data.cpu().numpy()  # Shape: (N, 17, 3)
        boxes = result.boxes.xyxy.cpu().numpy()  # Bounding boxes
        confidences = result.boxes.conf.cpu().numpy()  # Confidence scores
        
        # Process each detection
        for person_id, (kpts, bbox, conf) in enumerate(zip(keypoints_data, boxes, confidences)):
            detection = {
                "person_id": int(person_id),
                "confidence": float(conf),
                "bbox": bbox.tolist(),
                "keypoints": []
            }
            
            # Process each keypoint
            for kpt_idx, (x, y, kpt_conf) in enumerate(kpts):
                if kpt_idx < len(POSE_KEYPOINTS):
                    keypoint = {
                        "name": POSE_KEYPOINTS[kpt_idx],
                        "x": float(x),
                        "y": float(y),
                        "confidence": float(kpt_conf)
                    }
                    detection["keypoints"].append(keypoint)
            
            detections.append(detection)
        
        # logger.info(f"Processed {len(detections)} pose detections")
        return detections
        
    except Exception as e:
        logger.error(f"Error postprocessing results: {str(e)}")
        raise


def filter_low_confidence_keypoints(
    detections: List[Dict[str, Any]],
    min_confidence: float = 0.3
) -> List[Dict[str, Any]]:
    """
    Filter out keypoints with low confidence
    
    Args:
        detections: List of detection dictionaries
        min_confidence: Minimum confidence threshold
        
    Returns:
        Filtered detections
    """
    filtered_detections = []
    
    for detection in detections:
        filtered_keypoints = [
            kpt for kpt in detection["keypoints"]
            if kpt["confidence"] >= min_confidence
        ]
        
        if filtered_keypoints:  # Only include if has valid keypoints
            detection["keypoints"] = filtered_keypoints
            filtered_detections.append(detection)
    
    return filtered_detections

def normalize_keypoints(keypoints, orig_w, orig_h):
    return [[x / orig_w, y / orig_h] for x, y in keypoints]

def compute_body_bounding_boxes(keypoints):
    def get_xy(i):
        kp = keypoints[i]
        return float(kp[0]), float(kp[1])

    def normalize_box_coords(x1, y1, x2, y2):
        xmin = min(x1, x2)
        xmax = max(x1, x2)
        ymin = min(y1, y2)
        ymax = max(y1, y2)
        return (xmin, ymin, xmax, ymax)

    x0, y0 = get_xy(0)

    x6, y6 = get_xy(6)
    x11, y11 = get_xy(11)
    bbox_upper = normalize_box_coords(x6, y6, x11, y11)

    x12, y12 = get_xy(12)
    x13, y13 = get_xy(13)
    bbox_middle = normalize_box_coords(x12, y12, x13, y13)

    x14, y14 = get_xy(14)
    x15, y15 = get_xy(15)
    bbox_lower = normalize_box_coords(x14, y14, x15, y15)

    x5, y5 = get_xy(5)
    x16, y16 = get_xy(16)
    bbox_full = normalize_box_coords(x5, y5, x16, y16)

    hip_L = get_xy(11)
    knee_L = get_xy(13)
    ankle_L = get_xy(15)
    hip_R = get_xy(12)
    knee_R = get_xy(14)
    ankle_R = get_xy(16)

    # Thêm tai trái & phải
    ear_L = get_xy(3)
    ear_R = get_xy(4)

    # Trung điểm ankle (mid)
    ankle_mid_x = (ankle_L[0] + ankle_R[0]) / 2.0
    ankle_mid_y = (ankle_L[1] + ankle_R[1]) / 2.0
    ankle_mid = (ankle_mid_x, ankle_mid_y)

    # print("\n--- [compute_body_bounding_boxes] (direct-corner mode) ---")
    # print(f"Nose: ({x0:.4f}, {y0:.4f}), Ankle_mid: {ankle_mid}")
    # print(f"Upper Box : {bbox_upper}")
    # print(f"Middle Box: {bbox_middle}")
    # print(f"Lower Box : {bbox_lower}")
    # print(f"Full Box  : {bbox_full}")

    return {
        "nose": (x0, y0),
        "ear_L": ear_L,       # 👈 thêm dòng này
        "ear_R": ear_R,       # 👈 và dòng này
        "ankle_mid": ankle_mid,
        "upper": bbox_upper,
        "middle": bbox_middle,
        "lower": bbox_lower,
        "full": bbox_full,
        "hip_L": hip_L, "knee_L": knee_L, "ankle_L": ankle_L,
        "hip_R": hip_R, "knee_R": knee_R, "ankle_R": ankle_R
    }

def compute_body_parameters(boxes, bbox=None):
    def wh_from_box(box):
        x1, y1, x2, y2 = box
        return abs(x2 - x1), abs(y2 - y1)

    def center_from_box(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def distance(p1, p2):
        return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) ** 0.5

    def avg_point(p1, p2):
        return ((p1[0]+p2[0]) / 2.0, (p1[1]+p2[1]) / 2.0)

    def safe_div(a, b): 
        return a / b if b != 0 else 0.0

    # --- Lấy kích thước box ---
    wub, hub = wh_from_box(boxes["upper"])
    wmb, hmb = wh_from_box(boxes["middle"])
    wlb, hlb = wh_from_box(boxes["lower"])
    wb, hb = wh_from_box(boxes["full"])

    cub = center_from_box(boxes["upper"])
    cmb = center_from_box(boxes["middle"])
    clb = center_from_box(boxes["lower"])

    # --- Aspect ratios ---
    ARub = safe_div(wub, hub)
    ARmb = safe_div(wmb, hmb)
    ARlb = safe_div(wlb, hlb)
    ARb = safe_div((wub + wmb + wlb), (hub + hmb + hlb))
    ARfull = safe_div(wb, hb)

    # --- Góc thân người ---
    (x1, y1), (x2, y2), (x3, y3) = cub, cmb, clb
    def arctan_angle(y2, y1, x2, x1): 
        return math.atan2(y2 - y1, x2 - x1)
    theta_b = math.degrees(arctan_angle(y2, y1, x2, x1) - arctan_angle(y3, y1, x3, x1))

    def delta_h_percent(h1, h2):
        m = max(h1, h2)
        return abs(h1 - h2) * 100.0 / m if m != 0 else 0.0

    Δh_ub_mb = delta_h_percent(hub, hmb)
    Δh_mb_lb = delta_h_percent(hmb, hlb)

    # --- Góc gập đầu gối ---
    def knee_angle(hip, knee, ankle):
        ux, uy = hip[0] - knee[0], hip[1] - knee[1]
        vx, vy = ankle[0] - knee[0], ankle[1] - knee[1]
        dot = ux * vx + uy * vy
        nu, nv = math.sqrt(ux**2 + uy**2), math.sqrt(vx**2 + vy**2)
        if nu == 0 or nv == 0: return 0.0
        cos_theta = max(min(dot / (nu * nv), 1.0), -1.0)
        return math.degrees(math.acos(cos_theta))

    hip_L, knee_L, ankle_L = boxes["hip_L"], boxes["knee_L"], boxes["ankle_L"]
    hip_R, knee_R, ankle_R = boxes["hip_R"], boxes["knee_R"], boxes["ankle_R"]
    left_knee_angle = knee_angle(hip_L, knee_L, ankle_L)
    right_knee_angle = knee_angle(hip_R, knee_R, ankle_R)
    knee_flex = min(left_knee_angle, right_knee_angle)

    # --- Tính chiều dài cơ thể trung bình (ear → shoulder → hip → knee → ankle) ---
    # Dựa theo trung bình 2 bên (L/R)
    ear = avg_point(boxes.get("ear_L", boxes["hip_L"]), boxes.get("ear_R", boxes["hip_R"]))
    shoulder = avg_point(boxes["upper"][:2], boxes["upper"][2:])
    hip = avg_point(boxes["hip_L"], boxes["hip_R"])
    knee = avg_point(boxes["knee_L"], boxes["knee_R"])
    ankle = avg_point(boxes["ankle_L"], boxes["ankle_R"])

    body_length = (
        distance(ear, shoulder) +
        distance(shoulder, hip) +
        distance(hip, knee) +
        distance(knee, ankle)
    )

    # --- Khoảng cách dọc giữa nose và mắt cá ---
    nose, ankle_mid = boxes.get("nose"), boxes.get("ankle_mid")
    if nose is not None and ankle_mid is not None:
        vertical_distance = abs(nose[1] - ankle_mid[1])
        d_head_ankle = vertical_distance / body_length if body_length > 0 else 0.0
    else:
        d_head_ankle = 0.0

    # --- In kết quả ---
    # print("\n--- [compute_body_parameters] ---")
    # print(f"hub: {hub:.2f}, hmb: {hmb:.2f}, hlb: {hlb:.2f}")
    # print(f"ARub: {ARub:.3f}, ARmb: {ARmb:.3f}, ARlb: {ARlb:.3f}, ARb: {ARb:.3f}, ARfull: {ARfull:.3f}")
    # print(f"theta_b: {theta_b:.2f}° | Δh_ub_mb: {Δh_ub_mb:.2f}% | Δh_mb_lb: {Δh_mb_lb:.2f}%")
    # print(f"knee_flex: {knee_flex:.2f}° (L: {left_knee_angle:.2f}°, R: {right_knee_angle:.2f}°)")
    # print(f"body_length: {body_length:.2f}")
    # print(f"d_head_ankle (normalized): {d_head_ankle:.3f}\n")

    return {
        "hub": hub, "hmb": hmb, "hlb": hlb,
        "wub": wub, "wmb": wmb, "wlb": wlb,
        "cub": cub, "cmb": cmb, "clb": clb,
        "ARub": ARub, "ARmb": ARmb, "ARlb": ARlb, "ARb": ARb, "ARfull": ARfull,
        "theta_b": theta_b,
        "Δh_ub_mb": Δh_ub_mb, "Δh_mb_lb": Δh_mb_lb,
        "knee_flex": knee_flex,
        "right_knee_angle": right_knee_angle,
        "body_length": body_length,
        "d_head_ankle": d_head_ankle,
    }

def compute_vsta(params, Δv=1.0, previous_pose=None):

    # Lấy các biến cần thiết
    ARb = params["ARb"]
    ARub = params["ARub"]
    ARmb = params["ARmb"]
    ARfull = params["ARfull"]
    hub = params["hub"]
    hmb = params["hmb"]
    hlb = params["hlb"]
    wub = params["wub"]
    wmb = params["wmb"]
    wlb = params["wlb"]
    θb = params["theta_b"]
    Δh_ub_mb = params["Δh_ub_mb"]
    Δh_mb_lb = params["Δh_mb_lb"]
    right_knee_angle = params["right_knee_angle"]
    d_head_ankle = params.get("d_head_ankle", 0.0)

    # --- Ngưỡng (theo paper Table 2) ---
    ARsta_b = 0.4
    ARsta_bmin, ARsta_bmax = 0.08, 0.36
    ARsta_ubmin, ARsta_ubmax = 0.2, 0.7
    ARsta_mbmin, ARsta_mbmax = 0.17, 0.65
    θsta_bmin, θsta_bmax = -3.0, 2.0
    Δhsta_mb_lbmin, Δhsta_mb_lbmax = 12.0, 25.0
    Δhsta_ub_mbmax = 25.0 
    knee_sta_min, knee_sta_max = 160.0, 180.0  # gập vừa phải ~ ngồi ghế

    # --- (8) Check full body aspect ratio ---
    vsta = 0.0
    if ARb <= ARsta_b:
        vsta = 10 * Δv  # Standing mạnh mẽ
    else:
        # --- (9) Các heuristic về AR, chiều cao, chiều rộng ---
        if ARsta_bmin < ARb <= ARsta_bmax:
            vsta += Δv
        if ARsta_ubmin < ARub <= ARsta_ubmax:
            vsta += Δv
        if ARsta_mbmin < ARmb <= ARsta_mbmax:
            vsta += Δv
        if hub > (hmb / 2):
            vsta += Δv
        if hub > hlb:
            vsta += Δv
        if hmb >= hlb:
            vsta += Δv
        if hmb - hlb < 6:
            vsta += 2 * Δv
        if wub < (wmb / 2):
            vsta += Δv
        if wub < wlb:
            vsta += Δv
        if wmb < wlb:
            vsta += Δv

    # --- (10) Góc giữa 3 tâm ---
    if θsta_bmin <= θb <= θsta_bmax:
        vsta += Δv

    # --- (11) Chênh lệch chiều cao ---
    if Δhsta_mb_lbmin < Δh_mb_lb < Δhsta_mb_lbmax:
        vsta += 2 * Δv
    elif Δh_ub_mb <= Δhsta_ub_mbmax:
        vsta += 1.5 * Δv

    if 0 <= ARfull <= 0.4:
        vsta += 10 * Δv

    if knee_sta_min <= right_knee_angle <= knee_sta_max:
        vsta += 5.0 * Δv
        # print(f"[KneeFlex] {right_knee_angle:.2f}° → Standing range")
    # else:
    #     print(f"[KneeFlex] {right_knee_angle:.2f}° → outside Standing range")

    # --- (HEAD-ANKLE heuristic) ---
    if 0.3 <= d_head_ankle <= 0.6 or 0.78 < d_head_ankle:
        vsta += 6.0 * Δv
        # print(f"[HeadAnkle] {d_head_ankle:.3f} → favors Standing (+2Δv)")

    # --- (12) Thưởng nếu tư thế trước cũng là Standing ---
    if previous_pose == "Standing":
        vsta += 0.25 * Δv

    return vsta

def compute_vsit(params, Δv=1.0, previous_pose=None):

    # --- Lấy tham số từ dict ---
    ARb = params["ARb"]
    ARub = params["ARub"]
    ARmb = params["ARmb"]
    ARfull = params["ARfull"]
    hub = params["hub"]
    hmb = params["hmb"]
    hlb = params["hlb"]
    wub = params["wub"]
    wmb = params["wmb"]
    wlb = params["wlb"]
    θb = params["theta_b"]
    Δh_ub_mb = params["Δh_ub_mb"]
    Δh_mb_lb = params["Δh_mb_lb"]
    knee_flex = params.get("knee_flex", 0.0)  # góc gập đầu gối tính trước
    d_head_ankle = params.get("d_head_ankle", 0.0)

    # --- Ngưỡng (theo Table 2 trong paper + knee flexion) ---
    AR_not_sta_b = 1.0        
    ARsit_bmin, ARsit_bmax = 0.17, 0.48
    ARsit_ubmin, ARsit_ubmax = 0.9, 5.0
    ARsit_mbmin, ARsit_mbmax = 0.3, 2.0
    θsit_bmin, θsit_bmax = -13.0, 8.0
    Δhsit_mb_lbmin, Δhsit_mb_lbmax = 25.0, 80.0
    Δhsit_ub_mbmin, Δhsit_ub_mbmax = 25.0, 80.0
    knee_sit_min, knee_sit_max = 80.0, 150.0  # gập vừa phải ~ ngồi ghế

    # --- (13) Full body AR check ---
    vsit = 0.0
    if ARb >= AR_not_sta_b:
        vsit = 5 * Δv  # trường hợp chắc chắn Sitting
    else:
        # --- (14) Các điều kiện heuristics ---
        if ARsit_bmin < ARb <= ARsit_bmax:
            vsit += Δv
        if ARsit_ubmin < ARub <= ARsit_ubmax:
            vsit += Δv
        if ARsit_mbmin < ARmb <= ARsit_mbmax:
            vsit += Δv
        if hub > hmb:
            vsit += Δv
        if hub > hlb:
            vsit += Δv
        if hmb <= hlb:
            vsit += Δv
        if wub < wmb:
            vsit += Δv
        if wub < wlb:
            vsit += Δv
        if wmb > wlb:
            vsit += Δv

    # --- (15) Góc giữa 3 tâm ---
    if θsit_bmin <= θb <= θsit_bmax:
        vsit += Δv

    # --- (16) Δh phần trăm chênh lệch ---
    if Δhsit_mb_lbmin < Δh_mb_lb < Δhsit_mb_lbmax:
        vsit += 2 * Δv
    if Δhsit_ub_mbmin < Δh_ub_mb <= Δhsit_ub_mbmax:
        vsit += 1.5 * Δv

    # --- (17) Aspect Ratio toàn thân ---
    if 0.02 < ARfull <= 0.8:
        vsit += 5 * Δv

    # --- (18) Góc gập đầu gối (đặc trưng mạnh cho Sitting) ---
    if knee_sit_min <= knee_flex <= knee_sit_max:
        vsit += 5.0 * Δv
        # print(f"[KneeFlex] {knee_flex:.2f}° → Sitting range (+2Δv)")
    # else:
        # print(f"[KneeFlex] {knee_flex:.2f}° → outside sitting range")

    # --- (HEAD-ANKLE heuristic) ---
    # head-ankle lớn cũng có thể cho thấy người đứng/sitting;
    # nhẹ cân cho Sitting (chưa mạnh như Standing)
    if 0.77 <= d_head_ankle <= 0.965 or 0.625 <= d_head_ankle < 0.645 or 0.35 <= d_head_ankle <= 0.52:
        vsit += 10.0 * Δv
        # print(f"[HeadAnkle] {d_head_ankle:.3f} → favors Sitting (+1Δv)")

    # --- (19) Thưởng nếu tư thế trước cũng là Sitting ---
    if previous_pose == "Sitting":
        vsit += 0.25 * Δv

    return vsit

def compute_vlyi(params, Δv=1.0, previous_pose=None):

    # --- Lấy tham số từ dict ---
    ARb = params["ARb"]
    ARmb = params["ARmb"]
    ARfull = params["ARfull"]
    hub = params["hub"]
    hmb = params["hmb"]
    hlb = params["hlb"]
    wub = params["wub"]
    wmb = params["wmb"]
    wlb = params["wlb"]
    Δh_ub_mb = params["Δh_ub_mb"]
    Δh_mb_lb = params["Δh_mb_lb"]
    right_knee_angle = params["right_knee_angle"]
    d_head_ankle = params.get("d_head_ankle", 0.0)

    # --- Ngưỡng (theo Table 2) ---
    AR_not_sta_b = 0.6
    ARlyi_bmin, ARlyi_bmax = 0.4, 1.0
    ARlyi_mbmin, ARlyi_mbmax = 2.6, 48.0
    Δhlyi_mb_lbmin = 50.0
    Δhlyi_ub_mbmin = 40.0
    knee_lyi_min, knee_lyi_max = 100.0, 180.0  # gập vừa phải ~ ngồi ghế

    # --- (18) Full body aspect ratio check ---
    vlyi = 0.0
    if ARb >= AR_not_sta_b:
        vlyi = 10 * Δv  # Lying mạnh mẽ
    else:
        # --- (19) Các điều kiện heuristics ---
        if ARlyi_bmin < ARb <= ARlyi_bmax:
            vlyi += Δv
        if ARlyi_mbmin < ARmb <= ARlyi_mbmax:
            vlyi += Δv

        if (hub > hmb):
            vlyi += Δv
        if (hub < hlb):
            vlyi += Δv
        if (hmb < hlb):
            vlyi += Δv
        if (wub < wmb):
            vlyi += Δv
        if (wub < wlb):
            vlyi += Δv
        if (wmb > wlb):
            vlyi += Δv

    # --- (20) Δh conditions ---  (tách riêng, luôn áp dụng)
    if Δh_mb_lb >= Δhlyi_mb_lbmin:
        vlyi += 2.5 * Δv
    if Δh_ub_mb > Δhlyi_ub_mbmin:
        vlyi += 1.5 * Δv
    
    if ARfull > 8.0:
        vlyi += 8 * Δv

    if knee_lyi_min <= right_knee_angle <= knee_lyi_max:
        vlyi += 5.0 * Δv
        # print(f"[KneeFlex] {right_knee_angle:.2f}° → Lying range")
    # else:
        # print(f"[KneeFlex] {right_knee_angle:.2f}° → outside Lying range")

    # --- (HEAD-ANKLE heuristic for Lying) ---
    if 0.625 >= d_head_ankle or 0.7 <= d_head_ankle <= 0.78:
        vlyi += 7.0 * Δv
        # print(f"[HeadAnkle] {d_head_ankle:.3f} → favors Lying (+3Δv)")

    # --- (21) Thưởng nếu tư thế trước cũng là Lying --- (luôn áp dụng)
    if previous_pose == "Lying":
        vlyi += 0.25 * Δv

    return vlyi

def compute_posture_result(vsta, vsit, vlyi):

    vmax = max(vsta, vsit, vlyi, 1e-6)  # tránh chia 0

    # (22) Normalization
    nvsta = (vsta * 100.0) / vmax
    nvsit = (vsit * 100.0) / vmax
    nvlyi = (vlyi * 100.0) / vmax

    # (23) Classification
    if nvsta > nvsit and nvsta > nvlyi:
        current_pose = "Standing"
    elif nvsit > nvsta and nvsit > nvlyi:
        current_pose = "Sitting"
    elif nvlyi > nvsta and nvlyi > nvsit:
        current_pose = "Lying"
    else:
        # Trường hợp hoà điểm: chọn cái có giá trị thô lớn nhất
        max_val = max(
            (vsta, "Standing"),
            (vsit, "Sitting"),
            (vlyi, "Lying"),
            key=lambda x: x[0]
        )
        current_pose = max_val[1]

    # (24) Update PreviousPose
    previous_pose = current_pose

    return {
        "normalized": {
            "Standing": nvsta,
            "Sitting": nvsit,
            "Lying": nvlyi,
        },
        "CurrentPose": current_pose,
        "PreviousPose": previous_pose
    }
# excel_writer = PostureExcelWriter()

def run_demo(keypoints, bbox=None):

    orig_w, orig_h = 640, 480

    keypoint_norm = normalize_keypoints(keypoints, orig_w, orig_h)
    # print("✅ Keypoints chuẩn hóa (0–1):")
    # for kp in keypoint_norm:
    #     print(kp, ",")

    # ======== Chạy pipeline theo paper ========
    boxes = compute_body_bounding_boxes([[x, y, 1.0] for x, y in keypoint_norm])
    params = compute_body_parameters(boxes, bbox=bbox)

    vsta = compute_vsta(params)
    vsit = compute_vsit(params)
    vlyi = compute_vlyi(params)

    result = compute_posture_result(vsta, vsit, vlyi)
    # current_pose = result["CurrentPose"]

    # excel_writer.append(
    #     params=params,
    #     pose=current_pose
    # )


    # ======== In kết quả ========
    # print("===== Posture Recognition Result =====")
    # print(f"vsta (Standing): {vsta:.2f}")
    # print(f"vsit (Sitting):  {vsit:.2f}")
    # print(f"vlyi (Lying):    {vlyi:.2f}")
    # print("---------------------------------------")
    # print(f"Normalized scores: {result['normalized']}")
    # print(f"Predicted Pose:    {result['CurrentPose']}")
    # print("=======================================")

    return result["CurrentPose"]
