import numpy as np
import math

# MediaPipe Pose
# def compute_body_bounding_boxes(keypoints):

#     def get_xy(i):
#         # trả về (x,y) cho index i, nếu thiếu thì raise IndexError rõ ràng
#         kp = keypoints[i]
#         return float(kp[0]), float(kp[1])

#     def normalize_box_coords(x1, y1, x2, y2):
#         # đảm bảo trả về (x_min, y_min, x_max, y_max)
#         xmin = min(x1, x2)
#         xmax = max(x1, x2)
#         ymin = min(y1, y2)
#         ymax = max(y1, y2)
#         return (xmin, ymin, xmax, ymax)

#     x12, y12 = get_xy(12)
#     x23, y23 = get_xy(23)
#     bbox_upper = normalize_box_coords(x12, y12, x23, y23)

#     x24, y24 = get_xy(24)
#     x25, y25 = get_xy(25)
#     bbox_middle = normalize_box_coords(x24, y24, x25, y25)

#     x26, y26 = get_xy(26)
#     x27, y27 = get_xy(27)
#     bbox_lower = normalize_box_coords(x26, y26, x27, y27)

#     xs = [bbox_upper[0], bbox_upper[2], bbox_middle[0], bbox_middle[2], bbox_lower[0], bbox_lower[2]]
#     ys = [bbox_upper[1], bbox_upper[3], bbox_middle[1], bbox_middle[3], bbox_lower[1], bbox_lower[3]]
#     bbox_full = (min(xs), min(ys), max(xs), max(ys))

#     print("\n--- [compute_body_bounding_boxes] (direct-corner mode) ---")
#     print(f"Upper Box : {bbox_upper}")
#     print(f"Middle Box: {bbox_middle}")
#     print(f"Lower Box : {bbox_lower}")
#     print(f"Full Box  : {bbox_full}")

#     return {
#         'upper': bbox_upper,
#         'middle': bbox_middle,
#         'lower': bbox_lower,
#         'full': bbox_full
#     }

def normalize_keypoints(keypoints, orig_w, orig_h):
    return [[x / orig_w, y / orig_h] for x, y in keypoints]

# Yolo-Pose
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

    x6, y6 = get_xy(6)
    x11, y11 = get_xy(11)
    bbox_upper = normalize_box_coords(x6, y6, x11, y11)

    x12, y12 = get_xy(12)
    x13, y13 = get_xy(13)
    bbox_middle = normalize_box_coords(x12, y12, x13, y13)

    x14, y14 = get_xy(14)
    x15, y15 = get_xy(15)
    bbox_lower = normalize_box_coords(x14, y14, x15, y15)

    xs = [bbox_upper[0], bbox_upper[2], bbox_middle[0], bbox_middle[2], bbox_lower[0], bbox_lower[2]]
    ys = [bbox_upper[1], bbox_upper[3], bbox_middle[1], bbox_middle[3], bbox_lower[1], bbox_lower[3]]
    bbox_full = (min(xs), min(ys), max(xs), max(ys))

    # print("\n--- [compute_body_bounding_boxes] (direct-corner mode) ---")
    # print(f"Upper Box : {bbox_upper}")
    # print(f"Middle Box: {bbox_middle}")
    # print(f"Lower Box : {bbox_lower}")
    # print(f"Full Box  : {bbox_full}")

    return {
        'upper': bbox_upper,
        'middle': bbox_middle,
        'lower': bbox_lower,
        'full': bbox_full
    }

def compute_body_parameters(boxes):

    def wh_from_box(box):
        x1, y1, x2, y2 = box
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        return w, h

    def center_from_box(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    # Kích thước từng box
    wub, hub = wh_from_box(boxes["upper"])
    wmb, hmb = wh_from_box(boxes["middle"])
    wlb, hlb = wh_from_box(boxes["lower"])

    # Tâm từng box
    cub = center_from_box(boxes["upper"])
    cmb = center_from_box(boxes["middle"])
    clb = center_from_box(boxes["lower"])

    # Aspect Ratios (theo công thức (1)-(4))
    def safe_div(a, b):
        return a / b if b != 0 else 0.0

    ARub = safe_div(wub, hub)
    ARmb = safe_div(wmb, hmb)
    ARlb = safe_div(wlb, hlb)
    ARb = safe_div((wub + wmb + wlb), (hub + hmb + hlb))

    # Góc giữa 3 tâm (công thức (5))
    (x1, y1) = cub
    (x2, y2) = cmb
    (x3, y3) = clb

    def arctan_angle(y2, y1, x2, x1):
        return math.atan2(y2 - y1, x2 - x1)

    θb = math.degrees(arctan_angle(y2, y1, x2, x1) - arctan_angle(y3, y1, x3, x1))

    # Δh (công thức (6), (7))
    def delta_h_percent(h1, h2):
        m = max(h1, h2)
        if m == 0:
            return 0.0
        return abs(h1 - h2) * 100.0 / m

    Δh_ub_mb = delta_h_percent(hub, hmb)
    Δh_mb_lb = delta_h_percent(hmb, hlb)

    # print("\n--- [compute_body_parameters] ---")
    # print(f"Widths : upper={wub:.4f}, middle={wmb:.4f}, lower={wlb:.4f}")
    # print(f"Heights: upper={hub:.4f}, middle={hmb:.4f}, lower={hlb:.4f}")
    # print(f"Centers: U={cub}, M={cmb}, L={clb}")
    # print(f"Aspect Ratios: ARub={ARub:.3f}, ARmb={ARmb:.3f}, ARlb={ARlb:.3f}, ARb={ARb:.3f}")
    # print(f"θb (deg) = {θb:.3f}")
    # print(f"Δh_ub_mb = {Δh_ub_mb:.2f}%, Δh_mb_lb = {Δh_mb_lb:.2f}%")

    return {
        "hub": hub, "hmb": hmb, "hlb": hlb,
        "wub": wub, "wmb": wmb, "wlb": wlb,
        "cub": cub, "cmb": cmb, "clb": clb,
        "ARub": ARub, "ARmb": ARmb, "ARlb": ARlb, "ARb": ARb,
        "theta_b": θb,
        "Δh_ub_mb": Δh_ub_mb,
        "Δh_mb_lb": Δh_mb_lb
    }

def compute_vsta(params, Δv=1.0, previous_pose=None):

    # Lấy các biến cần thiết
    ARb = params["ARb"]
    ARub = params["ARub"]
    ARmb = params["ARmb"]
    hub = params["hub"]
    hmb = params["hmb"]
    hlb = params["hlb"]
    wub = params["wub"]
    wmb = params["wmb"]
    wlb = params["wlb"]
    θb = params["theta_b"]
    Δh_ub_mb = params["Δh_ub_mb"]
    Δh_mb_lb = params["Δh_mb_lb"]

    # --- Ngưỡng (theo paper Table 2) ---
    ARsta_b = 0.2
    ARsta_bmin, ARsta_bmax = 0.08, 0.36
    ARsta_ubmin, ARsta_ubmax = 0.2, 0.7
    ARsta_mbmin, ARsta_mbmax = 0.17, 0.65
    θsta_bmin, θsta_bmax = -3.0, 2.0
    Δhsta_mb_lbmin, Δhsta_mb_lbmax = 12.0, 30.0
    Δhsta_ub_mbmax = 40.0  # paper ghi "≤ Δhsta_ub,mbmin", hiểu là ≤ giới hạn này

    # --- (8) Check full body aspect ratio ---
    if ARb <= ARsta_b:
        return 10 * Δv  # Standing mạnh mẽ

    vsta = 0.0  # nếu không thì xét các heuristics còn lại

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
    if hmb - hlb < 0.06:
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

    # --- (12) Thưởng nếu tư thế trước cũng là Standing ---
    if previous_pose == "Standing":
        vsta += 0.25 * Δv

    return vsta

def compute_vsit(params, Δv=1.0, previous_pose=None):

    # --- Lấy tham số từ dict ---
    ARb = params["ARb"]
    ARub = params["ARub"]
    ARmb = params["ARmb"]
    hub = params["hub"]
    hmb = params["hmb"]
    hlb = params["hlb"]
    wub = params["wub"]
    wmb = params["wmb"]
    wlb = params["wlb"]
    θb = params["theta_b"]
    Δh_ub_mb = params["Δh_ub_mb"]
    Δh_mb_lb = params["Δh_mb_lb"]

    # --- Ngưỡng (theo Table 2 trong paper) ---
    AR_not_sta_b = 1.0                # AR¬sta_b (ngưỡng ngược với Standing)
    ARsit_bmin, ARsit_bmax = 0.17, 0.48
    ARsit_ubmin, ARsit_ubmax = 0.9, 5.0
    ARsit_mbmin, ARsit_mbmax = 0.2, 1.2
    θsit_bmin, θsit_bmax = -13.0, 8.0
    Δhsit_mb_lbmin, Δhsit_mb_lbmax = 30.0, 71.0
    Δhsit_ub_mbmin, Δhsit_ub_mbmax = 40.0, 76.0

    # --- (13) Full body AR check ---
    if ARb >= AR_not_sta_b:
        return 5 * Δv  # trường hợp chắc chắn Sitting

    vsit = 0.0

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
        vsit += Δv
    if Δhsit_ub_mbmin < Δh_ub_mb <= Δhsit_ub_mbmax:
        vsit += 1.5 * Δv

    # --- (17) Thưởng nếu tư thế trước cũng là Sitting ---
    if previous_pose == "Sitting":
        vsit += 0.25 * Δv

    return vsit

def compute_vlyi(params, Δv=1.0, previous_pose=None):

    # --- Lấy tham số từ dict ---
    ARb = params["ARb"]
    ARub = params["ARub"]
    hub = params["hub"]
    hmb = params["hmb"]
    hlb = params["hlb"]
    wub = params["wub"]
    wmb = params["wmb"]
    wlb = params["wlb"]
    Δh_ub_mb = params["Δh_ub_mb"]
    Δh_mb_lb = params["Δh_mb_lb"]

    # --- Ngưỡng (theo Table 2) ---
    AR_not_sta_b = 0.8
    ARlyi_bmin, ARlyi_bmax = 0.55, 1
    ARlyi_ubmin, ARlyi_ubmax = 2.6, 48.0
    Δhlyi_mb_lbmin = 71.0
    Δhlyi_ub_mbmin = 76.0

    # --- (18) Full body aspect ratio check ---
    if ARb >= AR_not_sta_b:
        return 10 * Δv

    vlyi = 0.0

    # --- (19) Các điều kiện heuristics ---
    if ARlyi_bmin < ARb <= ARlyi_bmax:
        vlyi += Δv
    if ARlyi_ubmin < ARub <= ARlyi_ubmax:
        vlyi += Δv

    # Nhóm điều kiện về chiều cao
    cond_h = (hub > hmb) and (hub < hlb) and (hmb < hlb)
    if cond_h:
        vlyi += 3 * Δv

    # Nhóm điều kiện về chiều rộng
    cond_w = (wub < wmb) and (wub < wlb) and (wmb > wlb)
    if cond_w:
        vlyi += 3 * Δv

    # --- (20) Δh conditions ---
    if Δh_mb_lb >= Δhlyi_mb_lbmin:
        vlyi += 2.5 * Δv
    if Δh_ub_mb > Δhlyi_ub_mbmin:
        vlyi += 1.5 * Δv

    # --- (21) Thưởng nếu tư thế trước cũng là Lying ---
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
            "Lying": nvlyi
        },
        "CurrentPose": current_pose,
        "PreviousPose": previous_pose
    }

def run_demo():
    # ======== Keypoints đầu vào (đã chuẩn hóa 0–1 hoặc tọa độ pixel) ========
    keypoints = [
        [
          359.6405334472656,
          284.0369567871094
        ],
        [
          365.28759765625,
          285.18408203125
        ],
        [
          358.732177734375,
          279.0489196777344
        ],
        [
          368.7131652832031,
          295.7243347167969
        ],
        [
          351.4087219238281,
          283.9089660644531
        ],
        [
          353.13818359375,
          317.419189453125
        ],
        [
          338.0975341796875,
          291.9053039550781
        ],
        [
          329.08685302734375,
          345.0544738769531
        ],
        [
          314.5361328125,
          301.2363586425781
        ],
        [
          300.18206787109375,
          349.3175354003906
        ],
        [
          306.6350402832031,
          303.5633544921875
        ],
        [
          282.7977294921875,
          338.1183166503906
        ],
        [
          272.2065124511719,
          320.7892150878906
        ],
        [
          233.94253540039062,
          349.8941650390625
        ],
        [
          229.60299682617188,
          330.9980163574219
        ],
        [
          188.2413330078125,
          366.41864013671875
        ],
        [
          187.43496704101562,
          348.6768493652344
        ]
    ]

    orig_w, orig_h = 640, 480

    keypoint_norm = normalize_keypoints(keypoints, orig_w, orig_h)
    # print("✅ Keypoints chuẩn hóa (0–1):")
    # for kp in keypoint_norm:
    #     print(kp, ",")

    # ======== Chạy pipeline theo paper ========
    boxes = compute_body_bounding_boxes([[x, y, 1.0] for x, y in keypoint_norm])
    params = compute_body_parameters(boxes)

    vsta = compute_vsta(params)
    vsit = compute_vsit(params)
    vlyi = compute_vlyi(params)

    result = compute_posture_result(vsta, vsit, vlyi)

    # ======== In kết quả ========
    # print("===== Posture Recognition Result =====")
    # print(f"vsta (Standing): {vsta:.2f}")
    # print(f"vsit (Sitting):  {vsit:.2f}")
    # print(f"vlyi (Lying):    {vlyi:.2f}")
    # print("---------------------------------------")
    # print(f"Normalized scores: {result['normalized']}")
    # print(f"Predicted Pose:    {result['CurrentPose']}")
    # print("=======================================")

    return result


if __name__ == "__main__":
    run_demo()
