from pydantic import BaseModel
from typing import List, Set, Tuple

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
