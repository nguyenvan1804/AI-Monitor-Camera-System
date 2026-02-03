from pydantic import BaseModel, Field
from typing import List, Set, Tuple, Optional

class Detection(BaseModel):
    label: str
    confidence: float
    bbox: List[float]       
    keypoints: List[Tuple[float, float]] 

class ImageAnalysisResponse(BaseModel):
    id: int
    labels: Set[str]

class ImageDetectionsResponse(BaseModel):
    id: int
    detections: List[Detection]

class Keypoint(BaseModel):
    """Single keypoint with coordinates and confidence"""
    name: str = Field(..., description="Keypoint name")
    x: float = Field(..., description="X coordinate")
    y: float = Field(..., description="Y coordinate")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")

class SinglePosture(BaseModel):
    """Estimated posture from keypoints"""
    posture: str = Field(..., description="Estimated posture label")
    # confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score of the posture estimation")
    

class EstimatedPosture(BaseModel):
    id: int
    postureEstimation: List[SinglePosture] = []

class PoseDetection(BaseModel):
    """Single pose detection result"""
    person_id: int = Field(..., description="Person ID in the image")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Overall detection confidence")
    bbox: List[float] = Field(..., description="Bounding box [x1, y1, x2, y2]")
    keypoints: List[Keypoint] = Field(..., description="List of keypoints")


class PoseDetectionRequest(BaseModel):
    """Request for pose detection"""
    confidence: Optional[float] = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Confidence threshold"
    )
    iou: Optional[float] = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description="IoU threshold for NMS"
    )
    max_det: Optional[int] = Field(
        default=100,
        ge=1,
        description="Maximum detections"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "confidence": 0.5,
                "iou": 0.8,
                "max_det": 100
            }
        }


class PoseDetectionResponse(BaseModel):
    """Response for pose detection"""
    success: bool = Field(..., description="Whether detection was successful")
    message: str = Field(..., description="Status message")
    num_detections: int = Field(..., description="Number of people detected")
    detections: List[PoseDetection] = Field(..., description="List of pose detections")
    processing_time: float = Field(..., description="Processing time in seconds")
    
    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "message": "Detection successful",
                "num_detections": 1,
                "detections": [
                    {
                        "person_id": 0,
                        "confidence": 0.95,
                        "bbox": [100.0, 200.0, 300.0, 500.0],
                        "keypoints": [
                            {
                                "name": "nose",
                                "x": 200.0,
                                "y": 250.0,
                                "confidence": 0.98
                            }
                        ]
                    }
                ],
                "processing_time": 0.15
            }
        }


class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_info: dict = Field(..., description="Model information")

class Classification(BaseModel):
    """Single image classification result"""
    label: str = Field(..., description="Predicted class label")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score of the prediction")


class ImageClassification(BaseModel):
    """Response model for image classification"""
    id: int = Field(..., description="Unique image ID")
    classifications: List[Classification] = Field(..., description="List of classification results")
    processing_time: float = Field(..., description="Processing time in seconds")

    class Config:
        json_schema_extra = {
            "example": {
                "id": 1,
                "classifications": [
                    {"label": "standing", "confidence": 0.95},
                    {"label": "sitting", "confidence": 0.04},
                    {"label": "lying", "confidence": 0.01}
                ],
                "processing_time": 0.12
            }
        }


class GeminiSummary(BaseModel):
    id: Optional[str] = Field(default=None, description="MongoDB ObjectId")
    idVideo: str = Field(..., description="Video session ID")
    timestamp: str = Field(..., description="Timestamp in seconds")
    summary: str = Field(..., description="Summary generated by Gemini")
    image_base64: str = Field(..., description="Base64 encoded cropped image")
 