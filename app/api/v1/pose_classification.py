from fastapi import (
    APIRouter, UploadFile, Response, status, HTTPException, Form
)
from app.models import yolo_classify_loader
from app.models.schemas import ImageClassification, ImageDetectionsResponse
import cv2
import time
import numpy as np
import json

router = APIRouter(
    tags=["Image Upload and Classification"]
)

images = []
classifications_list = []


@router.post(
    "/from_detection",
    status_code=status.HTTP_201_CREATED,
    response_model=ImageClassification,
    responses={201: {"description": "Classify using bbox from detection result."}},
)
async def classify_with_bbox(
    file: UploadFile,
    detection_data: str = Form(...)
) -> ImageClassification:
    """
    Nhận ảnh + JSON detection_data (bbox từ YOLO Pose),
    crop vùng người và chạy YOLO Classify trên từng vùng.
    """
    try:
        # Parse dữ liệu detection JSON
        detection_obj = ImageDetectionsResponse(**json.loads(detection_data))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid detection JSON: {e}")

    # Đọc và decode ảnh upload
    contents = await file.read()
    arr = np.asarray(bytearray(contents), dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    start_time = time.time()
    h, w = image.shape[:2]
    cropped_results = []

    # Lặp qua các bbox
    for det in detection_obj.detections:
        bbox = det.bbox
        x1 = max(0, min(int(bbox[0]), w - 1))
        y1 = max(0, min(int(bbox[1]), h - 1))
        x2 = max(0, min(int(bbox[2]), w))
        y2 = max(0, min(int(bbox[3]), h))

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        # Encode crop và chạy model classification
        success, encoded_crop = cv2.imencode(".jpg", crop)
        if not success:
            continue

        classifier = yolo_classify_loader.YoloPoseClassify(chunked=encoded_crop.tobytes())
        _, classifications = await classifier()

        images.append(encoded_crop)
        # Ghi kết quả vào list
        cropped_results.append({
            "bbox": bbox,
            "label": classifications[0]["label"],
            "confidence": classifications[0]["confidence"]
        })

    processing_time = round(time.time() - start_time, 3)
    classifications_list.append(cropped_results)

    return ImageClassification(
        id=len(images),
        classifications=cropped_results,
        processing_time=processing_time
    )


@router.post(
    "/",
    status_code=status.HTTP_201_CREATED,
    response_model=ImageClassification,
    responses={201: {"description": "Successfully classified image."}},
)
async def classify_image(file: UploadFile) -> ImageClassification:
    """
    Upload ảnh và chạy YOLO image classification trực tiếp (không cần bbox).
    """
    contents = await file.read()

    classifier = yolo_classify_loader.YoloPoseClassify(chunked=contents)
    start_time = time.time()
    frame, classifications = await classifier()
    processing_time = round(time.time() - start_time, 3)

    # Xử lý dữ liệu đầu ra
    if isinstance(classifications, list) and all(isinstance(c, dict) for c in classifications):
        pass
    elif isinstance(classifications, str):
        classifications = [{"label": classifications, "confidence": 1.0}]

    # Encode ảnh annotated
    success, encoded_image = cv2.imencode(".png", frame)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode image")

    # Lưu bộ nhớ tạm
    images.append(encoded_image)
    classifications_list.append(classifications)

    return ImageClassification(
        id=len(images),
        classifications=classifications,
        processing_time=processing_time
    )


@router.get(
    "/{image_id}",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"content": {"image/png": {}}},
        404: {"description": "Image ID Not Found."},
    },
    response_class=Response,
)
async def get_classified_image(image_id: int) -> Response:
    """Trả lại ảnh đã upload hoặc annotated."""
    try:
        return Response(content=images[image_id - 1].tobytes(), media_type="image/png")
    except IndexError:
        raise HTTPException(status_code=404, detail="Image not found")


@router.get(
    "/{image_id}/info",
    status_code=status.HTTP_200_OK,
    response_model=ImageClassification,
    responses={404: {"description": "Image ID Not Found."}},
)
async def get_classification_info(image_id: int) -> ImageClassification:
    """Trả thông tin phân loại (label + confidence)."""
    try:
        return ImageClassification(
            id=image_id,
            classifications=classifications_list[image_id - 1],
            processing_time=0.0
        )
    except IndexError:
        raise HTTPException(status_code=404, detail="Image not found")
