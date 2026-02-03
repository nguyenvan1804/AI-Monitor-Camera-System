"""
Inference service for YOLO-Pose model
"""

import time
import logging
from typing import Dict, Any
import numpy as np

from app.models.yolo_pose_loader import YoloPose
from app.config.config_model import ModelConfig
from app.services.preprocessing import preprocess_image
from app.services.postprocessing import postprocess_results

logger = logging.getLogger(__name__)


class InferenceService:
    """Service for running pose estimation inference"""
    
    def __init__(self, model: YoloPose):
        """
        Initialize inference service
        
        Args:
            model: Loaded YOLO-Pose model
        """
        self.model = model
    
    def predict(
        self,
        image_data: bytes,
        config: ModelConfig = None
    ) -> Dict[str, Any]:
        """
        Run pose estimation on image
        
        Args:
            image_data: Image bytes
            config: Model configuration
            
        Returns:
            Dictionary with detection results
        """
        start_time = time.time()
        
        try:
            # Use default config if not provided
            if config is None:
                config = ModelConfig()
            
            # Preprocess image
            logger.info("Preprocessing image...")
            image = preprocess_image(image_data)
            
            # Run inference
            logger.info("Running inference...")
            results = self.model.predict(
                image,
                conf=config.confidence,
                iou=config.iou,
                max_det=config.max_det,
                imgsz=config.imgsz,
                device=config.device,
                half=config.half,
                augment=config.augment,
                verbose=False
            )
            
            # Postprocess results
            logger.info("Postprocessing results...")
            detections = postprocess_results(results, image.shape[:2])
            
            processing_time = time.time() - start_time
            
            return {
                "success": True,
                "message": "Detection successful",
                "num_detections": len(detections),
                "detections": detections,
                "processing_time": processing_time
            }
            
        except Exception as e:
            logger.error(f"Inference failed: {str(e)}")
            processing_time = time.time() - start_time
            
            return {
                "success": False,
                "message": f"Detection failed: {str(e)}",
                "num_detections": 0,
                "detections": [],
                "processing_time": processing_time
            }
    
    def predict_batch(
        self,
        images: list,
        config: ModelConfig = None
    ) -> list:
        """
        Run pose estimation on batch of images
        
        Args:
            images: List of image data
            config: Model configuration
            
        Returns:
            List of detection results
        """
        results = []
        for image_data in images:
            result = self.predict(image_data, config)
            results.append(result)
        return results

