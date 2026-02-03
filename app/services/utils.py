"""
Utility functions
"""

import cv2
import numpy as np
from typing import List, Tuple
import logging

from app.constants import POSE_SKELETON, POSE_KEYPOINTS

logger = logging.getLogger(__name__)


def draw_pose_on_image(
    image: np.ndarray,
    detections: List[dict],
    show_bbox: bool = True,
    show_keypoints: bool = True,
    show_skeleton: bool = True
) -> np.ndarray:
    """
    Draw pose detections on image
    
    Args:
        image: Input image
        detections: List of pose detections
        show_bbox: Whether to draw bounding boxes
        show_keypoints: Whether to draw keypoints
        show_skeleton: Whether to draw skeleton
        
    Returns:
        Image with drawn poses
    """
    result_image = image.copy()
    
    for detection in detections:
        # Draw bounding box
        if show_bbox:
            bbox = detection["bbox"]
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw confidence
            conf_text = f"Person {detection['person_id']}: {detection['confidence']:.2f}"
            cv2.putText(
                result_image, conf_text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )
        
        # Get keypoints as dict
        keypoints = {kpt["name"]: kpt for kpt in detection["keypoints"]}
        
        # Draw skeleton
        if show_skeleton:
            for start_idx, end_idx in POSE_SKELETON:
                start_name = POSE_KEYPOINTS[start_idx]
                end_name = POSE_KEYPOINTS[end_idx]
                
                if start_name in keypoints and end_name in keypoints:
                    start_kpt = keypoints[start_name]
                    end_kpt = keypoints[end_name]
                    
                    if start_kpt["confidence"] > 0.3 and end_kpt["confidence"] > 0.3:
                        pt1 = (int(start_kpt["x"]), int(start_kpt["y"]))
                        pt2 = (int(end_kpt["x"]), int(end_kpt["y"]))
                        cv2.line(result_image, pt1, pt2, (0, 255, 255), 2)
        
        # Draw keypoints
        if show_keypoints:
            for kpt in detection["keypoints"]:
                if kpt["confidence"] > 0.3:
                    x, y = int(kpt["x"]), int(kpt["y"])
                    cv2.circle(result_image, (x, y), 4, (0, 0, 255), -1)
    
    return result_image


def save_image(image: np.ndarray, output_path: str):
    """
    Save image to file
    
    Args:
        image: Image array
        output_path: Output file path
    """
    try:
        # Convert RGB to BGR for OpenCV
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        cv2.imwrite(output_path, image)
        logger.info(f"Image saved to {output_path}")
    except Exception as e:
        logger.error(f"Failed to save image: {str(e)}")
        raise


def encode_image_to_base64(image: np.ndarray) -> str:
    """
    Encode image to base64 string
    
    Args:
        image: Image array
        
    Returns:
        Base64 encoded string
    """
    import base64
    
    # Convert RGB to BGR
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Encode to JPEG
    _, buffer = cv2.imencode('.jpg', image)
    
    # Convert to base64
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return img_base64

