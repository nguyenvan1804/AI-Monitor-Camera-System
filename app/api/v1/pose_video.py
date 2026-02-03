from venv import logger
from fastapi import APIRouter, UploadFile, WebSocket
import cv2
import asyncio
import json
import os
import base64
import time
from datetime import datetime, timedelta
from app.models.yolo_pose_loader import YoloPose
from app.models.yolo_classify_loader import YoloPoseClassify
from app.chatAI.posture_analyzer import PostureAnalyzer
from app.settings import get_settings
from app.config.database import chatbox_collection
from app.models.schemas import GeminiSummary
from fastapi import APIRouter
from app.settings import get_settings
from app.chatAI.posture_analyzer import PostureAnalyzer
from tests.smart_chatbot import ChatbotAnalyzer
from app.chatAI.rag_analyzer import RAG_chatbox
from app.config.database import chatbox_collection
from pydantic import BaseModel
from typing import List
from app.semantic_router.langchain_semantic import SemanticRouter
import requests
from app.notifications.slack_notification import send_slack_notification

settings = get_settings()

posture_analyzer = PostureAnalyzer(api_key=settings.GEMINI_API_KEY)
semantic_router = SemanticRouter(api_key=settings.GEMINI_API_KEY)
chatbot_analyzer = ChatbotAnalyzer(api_key=settings.GEMINI_API_KEY)

router = APIRouter(tags=["YOLO Video"])

VIDEO_SOURCE = "video"  # "video" | "camera"
VIDEO_PATH = "uploaded_video.mp4"
VIDEO_NAME = None

rag_analyzer = RAG_chatbox(model_name="qwen3-vl:2b")

async def gemini_worker(websocket: WebSocket, queue: asyncio.Queue):
    while True:
        item = await queue.get()
        if item is None:  # Stop signal
            break
        tmp_path, timestamp, frame_id, image_b64 = item
        summary = await asyncio.to_thread(posture_analyzer.summarize_posture, tmp_path, timestamp)

        #  send notification to slack
        send_slack_notification(
            # video_name=VIDEO_NAME,
            timestamp=timestamp,
            summary=summary
        )
        
        existing = chatbox_collection.find_one({
            "idVideo": VIDEO_NAME,
            "timestamp": timestamp
        })
        if existing:
            chatbox_collection.update_one(
                {"_id": existing["_id"]},
                {"$set": {
                    "summary": summary}
                }
            )
            # print(f"Updated summary for {VIDEO_NAME} at {timestamp}")
        else:
            # Lưu vào database
            doc = {
                "idVideo": VIDEO_NAME,
                "timestamp": timestamp,
                "summary": summary,
                "image_base64": image_b64
            }   
            chatbox_collection.insert_one(doc)
            # print(f"Inserted summary for {VIDEO_NAME} at {timestamp}")

        await websocket.send_text(json.dumps({
            "frame_id": frame_id,
            "timestamp": timestamp,
            "gemini_summary": summary
        }))
        queue.task_done()

@router.post("/use_camera")
async def use_camera():
    global VIDEO_SOURCE, VIDEO_NAME
    VIDEO_SOURCE = "camera"
    VIDEO_NAME = "live_camera"
    return {"message": "Switched to live camera"}

@router.post("/upload")
async def upload_video(file: UploadFile):
    global VIDEO_NAME, VIDEO_PATH, VIDEO_SOURCE

    VIDEO_SOURCE = "video" 
    VIDEO_NAME = file.filename
    VIDEO_PATH = f"uploaded_{VIDEO_NAME}"

    with open(VIDEO_PATH, "wb") as f:
        f.write(await file.read())
    return {"message": "Video uploaded successfully"}

@router.websocket("/ws")
async def video_inference_ws(websocket: WebSocket):
    await websocket.accept()

    if VIDEO_SOURCE == "video":
        if not os.path.exists(VIDEO_PATH):
            await websocket.send_text(json.dumps({"error": "Video not found"}))
            await websocket.close()
            return
        cap = cv2.VideoCapture(VIDEO_PATH)
    else:
        cap = cv2.VideoCapture(0)  # webcam

    fps = 30
    frame_interval = 1 / fps / 2
    frame_id = 0

    yolo = YoloPose()
    classify = YoloPoseClassify()

    # --- Tạo queue và worker ---
    gemini_queue = asyncio.Queue()
    worker_task = asyncio.create_task(gemini_worker(websocket, gemini_queue))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % 3 != 0:
            frame_id += 1
            continue

        second = round(frame_id / fps, 2)
        now = datetime.now()
        timestamp_str = f"{now.strftime('%Y-%m-%d %H:%M')}:{second:05.2f}"


        # --- YOLO Pose ---
        results = yolo.score_frame(frame)
        detections = yolo.extract_detections(results)

        frame_resized = cv2.resize(frame, (640, 480))
        _, det_buf = cv2.imencode(".jpg", frame_resized)
        yolo_frame_b64 = base64.b64encode(det_buf).decode("utf-8")

        # --- Không có người ---
        if not detections:
            data = {
                "frame_id": frame_id,
                "second": second,
                "yolo_frame": yolo_frame_b64,
                "result_summary": None,
                "action": None,
                "gemini_summary": None
            }
            await websocket.send_text(json.dumps(data))
            frame_id += 1
            await asyncio.sleep(frame_interval)
            continue

        # --- Crop và Classification ---
        bbox = detections[0]["bbox"]
        cropped = YoloPoseClassify.crop_person_by_bbox(frame_resized, bbox)

        yolo_posture = yolo.estimate_posture(detections)[0]["posture"]
        classify_label = None
        combined = None

        if cropped is not None:
            success, buf = cv2.imencode(".jpg", cropped)
            classify._bytes = buf.tobytes()
            _, classify_result = await classify()

            classify_label = classify_result[0]["label"]
            combined = yolo_posture if yolo_posture.lower() == classify_label.lower() else "Uncertain"

        # --- Encode frame gốc ---
        _, raw_buf = cv2.imencode(".jpg", frame)
        frame_b64 = base64.b64encode(raw_buf).decode("utf-8")

        # --- Chuẩn bị gửi data cơ bản ---
        result_summary = None
        action = None

        if yolo_posture.lower() == "lying" or classify_label.lower() == "lying":
            result_summary = f"Algorithm: {yolo_posture} | Classify: {classify_label} | Kết luận: {combined or 'N/A'}"
            action = combined or "lying"

            save_dir = "cropped_frames"
            os.makedirs(save_dir, exist_ok=True)

            # format lưu ảnh thuộc về lying
            yolo_conf = detections[0].get("confidence", 0.0)
            cls_conf = classify_result[0].get("confidence", 0.0)
            classes_cls = classify_label 
            video_name = VIDEO_NAME or "unknown_video"
            filename = (
                f"{timestamp_str}"
                f"_modelDet_{yolo_conf:.2f}"
                f"_and_modelCls_{cls_conf:.2f}"
                f"_{classes_cls}_image"
                f"_{video_name}.jpg"
            )
            tmp_path = os.path.join(save_dir, filename)
            cv2.imwrite(tmp_path, cropped)

            # Push vào queue để xử lý theo thứ tự
            image_64 = base64.b64encode(buf).decode('utf-8')
            await gemini_queue.put((tmp_path, timestamp_str, frame_id, image_64))

        data = {
            "frame_image": frame_b64,
            "yolo_frame": yolo_frame_b64,
            "second": second,
            "timestamp": timestamp_str, 
            "detections": [
                {
                    "bbox": det["bbox"],
                    "keypoints": det.get("keypoints", []) if (yolo.estimate_posture([det])[0]["posture"].lower() == "lying" or classify_label.lower() == "lying") else [],
                    "label": det.get("label", "person"),
                    "confidence": det.get("confidence", 1.0),
                    "posture": yolo.estimate_posture([det])[0]["posture"]
                }
                for det in detections
            ],
            "result_summary": result_summary,
            "action": action,
            "gemini_summary": None,
        }

        # --- Lưu vào MongoDB cho mọi frame ---
        doc = {
            "idVideo": VIDEO_NAME,
            "timestamp": timestamp_str,
            "summary": None,                
            "image_base64": frame_b64,         
        }

        # Không insert trùng frame (duplicate timestamp)
        existing = chatbox_collection.find_one({
            "idVideo": VIDEO_NAME,
            "timestamp": timestamp_str
        })

        if not existing:
            chatbox_collection.insert_one(doc)
        else:
            chatbox_collection.update_one(
                {"_id": existing["_id"]},
                {"$set": {
                    "image_base64": frame_b64,
                }}
            )

        await websocket.send_text(json.dumps(data))
        frame_id += 1
        await asyncio.sleep(0.05)

    cap.release()

    await gemini_queue.put(None)
    await worker_task

    await websocket.send_text(json.dumps({"event": "gemini_done"}))
    await websocket.close()

class ChatRequest(BaseModel):
    question: str

def find_related_summaries(idVideo: str) -> List[dict]:
    """
    Chỉ lấy summary có semantic route = lying
    """
    records = chatbox_collection.find({
        "idVideo": idVideo,
        "summary": {"$ne": None}
    })

    filtered_records = []

    for r in records:
        summary = r.get("summary")
        if not summary:
            continue

        route = semantic_router.route_summary(summary)
        if route == "falling":
            filtered_records.append(r)

    return filtered_records

@router.post("/RAG_chat")
async def chat_with_llm(body: ChatRequest):
    global VIDEO_NAME

    if VIDEO_NAME is None:
        return {"error": "No video has been uploaded yet."}

    question = body.question.strip()
    if not question:
        return {"error": "Question cannot be empty."}

    idVideo = VIDEO_NAME

    route_name = semantic_router.route_question(question)
    print(f"[DEBUG] Routed question to: {route_name}")

    records = find_related_summaries(idVideo)
    # print(f"[DEBUG] Records for idVideo={idVideo}: {records}")

    if route_name == "inside_data":
        prompt = chatbot_analyzer.build_rag_prompt(
            question=question,
            idVideo=idVideo,
            summary_records=records
        )
    else:
        prompt = chatbot_analyzer.build_outside_prompt(
            question=question
        )

    # answer = rag_analyzer.ask_text_only(prompt)
    logger.error(
        f"[RAG_PROMPT] route={route_name} | idVideo={idVideo}\n{prompt}"
    )

    response = posture_analyzer.client.models.generate_content(
        model=posture_analyzer.model_name,
        contents=prompt
    )
    print("[DEBUG] Gemini response:", response)

    answer = response.text if hasattr(response, "text") else "Không có phản hồi từ Gemini."

    return {
        "idVideo": idVideo,
        "question": question,
        "records_used": len(records),
        "answer": answer
    }
