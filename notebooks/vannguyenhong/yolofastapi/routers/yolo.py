from fastapi import APIRouter, UploadFile, Response, status, HTTPException
from yolofastapi.detectors import yoloPose
import cv2
from yolofastapi.schemas.yolo import ImageAnalysisResponse, ImageDetectionsResponse

router = APIRouter(tags=["Image Upload and analysis"], prefix="/yolo")

images = []
detections_list = []

@router.post("/",
    status_code=status.HTTP_201_CREATED,
    responses={201: {"description": "Successfully Analyzed Image."}},
    response_model=ImageAnalysisResponse,
)
async def yolo_image_upload(file: UploadFile) -> ImageAnalysisResponse:
    """Upload ảnh và chạy YOLO11m-pose"""
    contents = await file.read()
    dt = yoloPose.YoloPose(chunked=contents)

    frame, labels = await dt()
    results = dt.score_frame(frame)
    detections = dt.extract_detections(results)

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

