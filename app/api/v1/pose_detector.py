from fastapi import APIRouter, UploadFile, Response, status, HTTPException
from app.models import yolo_pose_loader
import cv2
from app.models.schemas import ImageAnalysisResponse, ImageDetectionsResponse, EstimatedPosture

router = APIRouter(tags=["Image Upload and analysis"])

images = []
detections_list = []

@router.post("/",
    status_code=status.HTTP_201_CREATED,
    responses={201: {"description": "Successfully Analyzed Image."}},
    response_model=ImageAnalysisResponse,
)
async def yolo_image_upload(file: UploadFile) -> ImageAnalysisResponse:
    contents = await file.read()
    dt = yolo_pose_loader.YoloPose(chunked=contents)

    # Lấy ảnh gốc trước khi detect
    frame = dt._get_image_from_chunked()
    # Chạy model (chỉ 1 lần)
    results = dt.score_frame(frame)

    detections = dt.extract_detections(results)
    frame, labels = dt.plot_boxes(results, frame)

    # Encode ảnh annotated
    success, encoded_image = cv2.imencode(".png", frame)
    images.append(encoded_image)
    detections_list.append(detections)
    
    return ImageAnalysisResponse(id=len(images), labels=labels)


@router.get( 
    "/{image_id}",
    status_code=status.HTTP_200_OK,
    responses={
        200: {"content": {"image/png": {}}},
        404: {"description": "Image ID Not Found."}
    },
    response_class=Response,
)
async def yolo_image_download(image_id: int) -> Response:
    """Trả ảnh đã được annotated"""
    try:
        return Response(content=images[image_id - 1].tobytes(), media_type="image/png")
    except IndexError:
        raise HTTPException(status_code=404, detail="Image not found")
    
@router.get(
    "/{image_id}/info",
    status_code=status.HTTP_200_OK,
    response_model=ImageDetectionsResponse,
    responses={404: {"description": "Image ID Not Found."}}
)
async def yolo_image_info(image_id: int) -> ImageDetectionsResponse:
    """Trả thông tin bbox + keypoints"""
    try:
        return ImageDetectionsResponse(
            id = image_id, 
            detections = detections_list[image_id - 1])
    except IndexError:
        raise HTTPException(status_code=404, detail="Image not found")
    
@router.get(
    "/{image_id}/estimate_posture",
    status_code=status.HTTP_200_OK,
    response_model=EstimatedPosture,
    responses={404: {"description": "Image ID Not Found."}}
)
async def yolo_image_estimate_posture(image_id: int) -> EstimatedPosture:
    """Ước lượng tư thế từ keypoints"""
    try:
        detections = detections_list[image_id - 1]
        yolo = yolo_pose_loader.YoloPose()
        posture_estimations = yolo.estimate_posture(detections)
        return EstimatedPosture(
            id = image_id,
            postureEstimation = posture_estimations)
    except IndexError:
        raise HTTPException(status_code=404, detail="Image not found")

