import * as React from "react";
import { useState, useRef, useEffect } from "react";
import {
  Stage,
  Layer,
  Rect,
  Circle,
  Line,
  Text,
  Group,
  Image as KonvaImage,
} from "react-konva";
import {
  Upload,
  Play,
  Square,
  Activity,
  Bot,
  Clock,
  ScanEye,
} from "lucide-react";
import { motion } from "framer-motion";
import { start } from "repl";
import ChatbotRAG from "./RAG_chat";

const SKELETON_CONNECTIONS = [
  [0, 1],
  [0, 2],
  [1, 3],
  [2, 4],
  [5, 6],
  [5, 7],
  [7, 9],
  [6, 8],
  [8, 10],
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [5, 11],
  [6, 12],
  [3, 5],
  [4, 6],
];

const API_HOST = "http://localhost";
const API_PORT = 8000;

interface InferencePageProps {
  onLogout: () => void;
}

export const InferencePage: React.FC<InferencePageProps> = ({ onLogout }) => {
  const [mode, setMode] = useState<"video" | "camera">("video");
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [frameData, setFrameData] = useState<{
    frame: string;
    detections: any[];
  } | null>(null);
  const [actionLogs, setActionLogs] = useState<
    { second: number; action: string }[]
  >([]);
  const [geminiMessages, setGeminiMessages] = useState<
    { id: number; time: number; text: string }[]
  >([]);
  const [elapsedTime, setElapsedTime] = useState(0);
  const [konvaImage, setKonvaImage] = useState<HTMLImageElement | null>(null);

  const timerRef = useRef<number | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const stageRef = useRef<any>(null);
  const startTimeRef = useRef<number | null>(null);
  const logContainerRef = useRef<HTMLDivElement>(null);
  const chatContainerRef = useRef<HTMLDivElement>(null);

  // Auto-scroll logs and chat
  useEffect(() => {
    if (logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [actionLogs]);

  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop =
        chatContainerRef.current.scrollHeight;
    }
  }, [geminiMessages]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setVideoFile(file);
    setActionLogs([]);
    setGeminiMessages([]);
    setElapsedTime(0);
    setFrameData(null);
    setKonvaImage(null);
    const url = URL.createObjectURL(file);
    setVideoUrl(url);
  };

  const mapX = (x: number) => x;
  const mapY = (y: number) => y;

  const getBboxColor = (pose: string) => {
    if (!pose) return "#00aaff";
    const p = pose.toLowerCase();
    if (p.includes("standing")) return "#3b82f6"; // Blue
    if (p.includes("sitting")) return "#facc15"; // Yellow
    if (p.includes("lying")) return "#ef4444"; // Red
    return "#2dd4bf"; // Teal default
  };

  const [started, setStarted] = useState(false);
  const [showVideoDone, setShowVideoDone] = useState(false);

  const handleInference = async () => {
    if (mode !== "video") {
      alert("Đang ở chế độ camera, không thể chạy video.");
      return;
    }
    if (!videoFile) return alert("Please select a video first!");
    setStarted(true);

    // Upload video
    const formData = new FormData();
    formData.append("file", videoFile);

    try {
      const uploadRes = await fetch(
        `${API_HOST}:${API_PORT}/api/v1/video/upload`,
        {
          method: "POST",
          body: formData,
        }
      );
      if (!uploadRes.ok) return alert("Upload failed");

      // Open WebSocket
      const socket = new WebSocket(
        `ws://${window.location.hostname}:${API_PORT}/api/v1/video/ws`
      );
      wsRef.current = socket;

      startTimeRef.current = Date.now();
      if (timerRef.current) clearInterval(timerRef.current);

      timerRef.current = window.setInterval(() => {
        if (startTimeRef.current) {
          const elapsed = Math.floor(
            (Date.now() - startTimeRef.current) / 1000
          );
          setElapsedTime(elapsed);
        }
      }, 1000);

      socket.onopen = () => console.log("✅ WebSocket connected");

      socket.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.frame_image) {
          const img = new window.Image();
          img.src = `data:image/jpeg;base64,${data.frame_image}`;
          img.onload = () => setKonvaImage(img);
          setFrameData({
            frame: `data:image/jpeg;base64,${data.frame_image}`,
            detections: data.detections,
          });
        }

        if (data.result_summary) {
          setActionLogs((prev) => {
            const currentSecond = data.second;
            const last = prev[prev.length - 1];
            if (!last || last.second < currentSecond) {
              return [
                ...prev,
                { second: currentSecond, action: data.result_summary },
              ];
            }
            return prev;
          });
        }

        if (data.gemini_summary) {
          setGeminiMessages((prev) => [
            ...prev,
            {
              id: Date.now(),
              time: data.timestamp || data.second || 0,
              text: data.gemini_summary,
            },
          ]);
        }

        if (data.event === "gemini_done") {
          setShowVideoDone(true);
          setTimeout(() => {
            setShowVideoDone(false);
          }, 5000);
        }
      };

      socket.onerror = (err) => console.error("WebSocket error:", err);
      socket.onclose = () => {
        console.log("❌ WebSocket closed");
        if (timerRef.current) clearInterval(timerRef.current);
      };
    } catch (error) {
      console.error("Connection failed", error);
      alert("Connection failed. Check console.");
    }
  };

  const handleStartCamera = async () => {
    setMode("camera");

    // reset toàn bộ video state
    setVideoFile(null);
    setVideoUrl(null);
    setFrameData(null);
    setActionLogs([]);
    setGeminiMessages([]);
    setElapsedTime(0);
    setStarted(true);

    try {
      // 1. Báo backend dùng camera
      const res = await fetch(
        `${API_HOST}:${API_PORT}/api/v1/video/use_camera`,
        { method: "POST" }
      );
      if (!res.ok) return alert("Cannot start camera");

      // 2. Mở WebSocket
      const socket = new WebSocket(
        `ws://${window.location.hostname}:${API_PORT}/api/v1/video/ws`
      );
      wsRef.current = socket;

      startTimeRef.current = Date.now();
      if (timerRef.current) clearInterval(timerRef.current);

      timerRef.current = window.setInterval(() => {
        if (startTimeRef.current) {
          const elapsed = Math.floor(
            (Date.now() - startTimeRef.current) / 1000
          );
          setElapsedTime(elapsed);
        }
      }, 1000);

      socket.onopen = () => console.log("📷 Camera WebSocket connected");

      socket.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.frame_image) {
          const img = new window.Image();
          img.src = `data:image/jpeg;base64,${data.frame_image}`;
          img.onload = () => setKonvaImage(img);
          setFrameData({
            frame: `data:image/jpeg;base64,${data.frame_image}`,
            detections: data.detections,
          });
        }

        if (data.result_summary) {
          setActionLogs((prev) => [
            ...prev,
            { second: data.second || 0, action: data.result_summary },
          ]);
        }

        if (data.gemini_summary) {
          setGeminiMessages((prev) => [
            ...prev,
            {
              id: Date.now(),
              time: data.timestamp || 0,
              text: data.gemini_summary,
            },
          ]);
        }
      };

      socket.onclose = () => {
        console.log("📷 Camera stopped");
        if (timerRef.current) clearInterval(timerRef.current);
      };
    } catch (err) {
      console.error(err);
      alert("Failed to start camera");
    }
  };

  const handleStop = () => {
    if (wsRef.current) wsRef.current.close();
    if (timerRef.current) clearInterval(timerRef.current);
    wsRef.current = null;
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-white via-blue-50 to-blue-100 text-slate-900 font-sans p-6 flex flex-col items-center relative overflow-x-hidden">
      {/* Ambient background */}
      <div className="absolute inset-0 bg-[radial-gradient(ellipse_at_center,_var(--tw-gradient-stops))] from-slate-900 via-slate-950 to-black pointer-events-none -z-10" />

      {/* === TOP NAVBAR === */}
      <nav className="w-full fixed top-0 left-0 z-50 bg-white/80 backdrop-blur-md shadow-sm px-6 py-3 flex items-center justify-between border-b border-gray-200">
        <div className="flex items-center gap-3">
          <ScanEye size={40} className="text-teal-500" />
        </div>

        <div className="flex items-center gap-4">
          <button
            onClick={() => {
              onLogout();
            }}
            className="px-6 py-2 rounded-full font-medium
                     w-28 text-center
                     border border-teal-600 text-teal-700 
                     hover:bg-teal-50 transition"
          >
            Logout
          </button>
        </div>
      </nav>

      {/* Header */}
      <main className="pt-10">
        <div className="relative flex items-center justify-center my-10">
          {/* 4 góc focus */}
          <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
            <div className="absolute -top-1 -left-1 w-5 h-5 border-t-4 border-l-4 border-teal-600 rounded-md"></div>
            <div className="absolute -top-1 -right-1 w-5 h-5 border-t-4 border-r-4 border-teal-600 rounded-md"></div>
            <div className="absolute -bottom-1 -left-1 w-5 h-5 border-b-4 border-l-4 border-teal-600 rounded-md"></div>
            <div className="absolute -bottom-1 -right-1 w-5 h-5 border-b-4 border-r-4 border-teal-600 rounded-md"></div>
          </div>

          {/* Content */}
          <div className="flex items-center gap-3 px-4 py-1">
            <h1 className="text-6xl font-bold text-teal-500">Guardian Eye</h1>
          </div>
        </div>
      </main>

      {/* Upload Controls */}
      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.2 }}
        className="w-full max-w-md mb-8 text-center flex flex-col gap-3"
      >
        {/* === VIDEO MODE === */}
        {mode === "video" && (
          <label className="relative cursor-pointer">
            <input
              type="file"
              accept="video/*"
              onChange={handleFileChange}
              className="hidden"
            />

            <div className="bg-white/60 border border-teal-500/30 text-teal-600 px-8 py-4 rounded-full flex items-center justify-center gap-2 hover:bg-white transition">
              <Upload size={22} />
              <span>
                {videoFile ? videoFile.name : "Choose a video file to upload"}
              </span>
            </div>
          </label>
        )}

        {/* === CAMERA MODE BUTTON === */}
        <button
          onClick={handleStartCamera}
          className="bg-blue-500 hover:bg-blue-400 text-white px-6 py-3 rounded-full transition"
        >
          Start Camera Directly
        </button>
      </motion.div>

      {/* Main Content Area */}
      <div className="flex flex-col xl:flex-row gap-8 w-full max-w-7xl justify-center items-start">
        {/* Left Column: Video & Canvas */}
        <div className="flex flex-col gap-6 items-center w-full xl:w-auto">
          {/* Inference Stage - Luôn hiển thị */}
          <motion.div
            initial={{ scale: 0.9, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            className="relative rounded-xl overflow-hidden border-2 border-teal-500 shadow-[0_0_30px_rgba(20,184,166,0.2)] bg-black w-[640px] h-[480px] flex items-center justify-center"
          >
            {konvaImage ? (
              <>
                <div className="absolute top-2 left-3 z-10 bg-black/60 text-teal-400 text-[10px] px-2 py-1 rounded backdrop-blur-sm font-mono flex items-center gap-2">
                  <Activity size={10} className="animate-pulse" />
                  INFERENCE OUTPUT
                </div>
                <Stage width={640} height={480} ref={stageRef}>
                  <Layer>
                    <KonvaImage image={konvaImage} width={640} height={480} />
                    {frameData?.detections?.map((det: any, idx: number) => {
                      const [x1, y1, x2, y2] = det.bbox;
                      const color = getBboxColor(det.posture);
                      return (
                        <Group key={idx}>
                          <Rect
                            x={mapX(x1)}
                            y={mapY(y1)}
                            width={mapX(x2 - x1)}
                            height={mapY(y2 - y1)}
                            stroke={color}
                            strokeWidth={2}
                            cornerRadius={4}
                            shadowColor={color}
                            shadowBlur={5}
                          />
                          <Text
                            x={mapX(x1) + 4}
                            y={mapY(y1) - 18}
                            text={`${det.label} ${(
                              det.confidence * 100
                            ).toFixed(1)}%`}
                            fontSize={12}
                            fill="white"
                            fontStyle="bold"
                            shadowColor="black"
                            shadowBlur={4}
                          />
                          {det.keypoints &&
                            SKELETON_CONNECTIONS.map((conn, i) => {
                              const [s, e] = conn;
                              if (det.keypoints[s] && det.keypoints[e]) {
                                return (
                                  <Line
                                    key={i}
                                    points={[
                                      mapX(det.keypoints[s][0]),
                                      mapY(det.keypoints[s][1]),
                                      mapX(det.keypoints[e][0]),
                                      mapY(det.keypoints[e][1]),
                                    ]}
                                    stroke="#00ff00"
                                    strokeWidth={2}
                                    lineCap="round"
                                    lineJoin="round"
                                    shadowColor="#00ff00"
                                    shadowBlur={2}
                                  />
                                );
                              }
                              return null;
                            })}
                          {det.keypoints?.map((kp: any, i: number) => (
                            <Circle
                              key={i}
                              x={mapX(kp[0])}
                              y={mapY(kp[1])}
                              radius={3}
                              fill="#ff00ff"
                              stroke="white"
                              strokeWidth={1}
                            />
                          ))}
                        </Group>
                      );
                    })}
                  </Layer>
                </Stage>
              </>
            ) : (
              <div className="text-center text-teal-300">
                <ScanEye size={64} className="mx-auto mb-4 opacity-50" />
                <p className="text-sm">No video to display</p>
                <p className="text-xs mt-2 text-teal-400">
                  Upload video and click "Start"
                </p>
              </div>
            )}
          </motion.div>

          {/* Bottom Controls */}
          <motion.div
            initial={{ y: 20, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            transition={{ delay: 0.5 }}
            className="mt-10 flex gap-3"
          >
            <button
              onClick={handleInference}
              className="flex items-center gap-2 px-8 py-3 bg-teal-500 hover:bg-teal-400 text-slate-900 font-bold rounded-lg shadow-[0_0_20px_rgba(20,184,166,0.4)] hover:shadow-[0_0_30px_rgba(20,184,166,0.6)] transition-all active:scale-95"
            >
              <Play size={18} fill="currentColor" /> Start
            </button>
            <button
              onClick={handleStop}
              className="flex items-center gap-2 px-8 py-3 bg-red-500 hover:bg-red-400 text-white font-bold rounded-lg shadow-[0_0_20px_rgba(239,68,68,0.4)] hover:shadow-[0_0_30px_rgba(239,68,68,0.6)] transition-all active:scale-95"
            >
              <Square size={18} fill="currentColor" /> Pause
            </button>
          </motion.div>
        </div>

        {/* Right Column: Logs & Chat - Luôn hiển thị */}
        <div className="flex flex-col gap-6 w-full xl:w-[550px] h-full">
          {/* Logs Panel */}
          <motion.div
            initial={{ x: 20, opacity: 0 }}
            animate={{ x: 0, opacity: 1 }}
            transition={{ delay: 0.3 }}
            className="h-[225px] bg-white/80 border border-teal-200 rounded-xl p-4 shadow-[0_0_20px_rgba(45,212,191,0.15)] backdrop-blur-sm flex flex-col"
          >
            <div
              className="flex items-center gap-2 mx-auto px-4 py-1 rounded-full 
              bg-teal-100/40 backdrop-blur-sm text-teal-700 
              border border-teal-300/50 shadow-[0_0_6px_rgba(20,184,166,0.25)] 
              text-xs tracking-wider uppercase"
            >
              <Clock className="w-3 h-3" /> Information Logs
            </div>

            <div
              ref={logContainerRef}
              className="flex-1 overflow-y-auto pr-2 scrollbar-thin scrollbar-thumb-teal-600 scrollbar-track-slate-800"
            >
              {actionLogs.length === 0 ? (
                <p className="text-center text-slate-500 italic mt-10 text-sm">
                  No events yet...
                </p>
              ) : (
                <table className="w-full text-sm font-inter">
                  <thead className="text-slate-500 sticky top-0 bg-white/80 backdrop-blur-sm">
                    <tr>
                      <th className="py-1 text-center">Time</th>
                      <th className="py-1 text-center">Action</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-teal-500/10">
                    {actionLogs.map((log, idx) => {
                      const parts = log.action.split("|").map((p) => p.trim());

                      // Lấy từng phần
                      const yolo = parts[0]?.replace("Algorithm:", "").trim();
                      const classify = parts[1]
                        ?.replace("Classify:", "")
                        .trim();
                      const ketluan = parts[2]?.replace("Kết luận:", "").trim();

                      // Hàm chọn màu
                      const getColorClass = (state) => {
                        if (!state)
                          return "bg-slate-100 text-slate-700 border-slate-300";
                        switch (state.toLowerCase()) {
                          case "standing":
                            return "bg-blue-100 text-blue-700 border-blue-300";
                          case "sitting":
                            return "bg-yellow-100 text-yellow-700 border-yellow-300";
                          case "lying":
                            return "bg-red-100 text-red-700 border-red-300";
                          case "uncertain":
                            return "bg-gray-100 text-gray-700 border-gray-300";
                          default:
                            return "bg-slate-100 text-slate-700 border-slate-300";
                        }
                      };

                      return (
                        <tr
                          key={idx}
                          className="hover:bg-slate-50/50 transition-colors"
                        >
                          {/* Seconds */}
                          <td className="py-1.5 text-center text-black">
                            {log.second}s
                          </td>

                          {/* Action (hiển thị dạng nút) */}
                          <td className="py-1.5 pl-4 font-medium text-black">
                            <div className="flex items-center gap-3 flex-wrap">
                              {/* YOLO */}
                              <div className="flex items-center gap-1">
                                <span className="text-sm font-semibold">
                                  Algorithm:
                                </span>
                                <span
                                  className={`px-2 py-0.5 text-xs font-semibold border rounded-full ${getColorClass(
                                    yolo
                                  )}`}
                                >
                                  {yolo}
                                </span>
                              </div>

                              {/* Classify */}
                              <div className="flex items-center gap-1">
                                <span className="text-sm font-semibold">
                                  Classify:
                                </span>
                                <span
                                  className={`px-2 py-0.5 text-xs font-semibold border rounded-full ${getColorClass(
                                    classify
                                  )}`}
                                >
                                  {classify}
                                </span>
                              </div>

                              {/* Kết luận */}
                              <div className="flex items-center gap-1">
                                <span className="text-sm font-semibold">
                                  Conclusion:
                                </span>
                                <span
                                  className={`px-2 py-0.5 text-xs font-semibold border rounded-full ${getColorClass(
                                    ketluan
                                  )}`}
                                >
                                  {ketluan}
                                </span>
                              </div>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </motion.div>

          {/* Gemini Chat Panel */}
          <motion.div
            initial={{ x: 20, opacity: 0 }}
            animate={{ x: 0, opacity: 1 }}
            transition={{ delay: 0.4 }}
            className="h-[225px] bg-white/80 border border-blue-500/40 rounded-xl p-4 shadow-[0_0_20px_rgba(59,130,246,0.15)] backdrop-blur-sm flex flex-col"
          >
            <h3
              className="text-blue-400 flex items-center gap-2 mx-auto px-4 py-1 rounded-full 
              bg-blue-100/40 backdrop-blur-sm
              border border-blue-300/50 shadow-[0_0_6px_rgba(20,184,166,0.25)] 
              text-xs tracking-wider uppercase border-blue-500/20 pb-2"
            >
              <Bot size={16} /> Information Panel
            </h3>
            <div
              ref={chatContainerRef}
              className="flex-1 overflow-y-auto pr-2 scrollbar-thin scrollbar-thumb-blue-600 scrollbar-track-white/50 space-y-3"
            >
              {geminiMessages.length === 0 ? (
                <p className="text-center text-slate-600 italic mt-10 text-sm">
                  Waiting for AI analysis...
                </p>
              ) : (
                geminiMessages.map((msg, idx) => (
                  <div key={idx} className="flex flex-col items-start gap-1">
                    <div className="bg-blue-600 text-white text-sm px-3 py-2 rounded-2xl rounded-tl-none shadow-md max-w-[95%] leading-snug">
                      {msg.text}
                    </div>
                    <span className="text-[10px] text-slate-500 ml-1">
                      ⏱ {msg.time}s
                    </span>
                  </div>
                ))
              )}
            </div>
          </motion.div>

          <div className="h-[200px]">
            <ChatbotRAG />
          </div>
        </div>
      </div>

      {showVideoDone && (
        <div
          className="fixed bottom-6 left-1/2 px-4 py-3 bg-teal-600 text-white
               rounded-lg shadow-lg animate-bounce z-[9999]"
        >
          🎉 Process completed!
        </div>
      )}
    </div>
  );
};
