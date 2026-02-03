// import React, { useState, useRef, useEffect } from "react";
// import { Stage, Layer, Rect, Circle, Line, Text, Group, Image as KonvaImage } from "react-konva";

// const skeletonConnections = [
//   [0, 1], [0, 2], [1, 3], [2, 4],
//   [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
//   [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
//   [5, 11], [6, 12], [3, 5], [4, 6]
// ];

// const api_host = "http://localhost";
// const api_port = 8000;

// const VideoInference = () => {
//   const [videoFile, setVideoFile] = useState(null);
//   const [videoUrl, setVideoUrl] = useState(null);
//   const [frameData, setFrameData] = useState(null); // frame + detections
//   const [actionLogs, setActionLogs] = useState([]);
//   const [geminiMessages, setGeminiMessages] = useState([]);
//   const [elapsedTime, setElapsedTime] = useState(0);
//   const timerRef = useRef(null);
//   const [ws, setWs] = useState(null);
//   const stageRef = useRef();
//   const [scale, setScale] = useState(1);
//   const startTime = useRef(null);
//   const [konvaImage, setKonvaImage] = useState(null);

//   useEffect(() => {
//     const logContainer = document.getElementById("log-container");
//     if (logContainer) {
//       logContainer.scrollTop = logContainer.scrollHeight;
//     }
//   }, [actionLogs]);

//   const handleFileChange = (e) => {
//     const file = e.target.files[0];
//     if (!file) return;
//     setVideoFile(file);
//     setActionLogs([]);
//     setGeminiMessages([]);
//     setElapsedTime(0);
//     const url = URL.createObjectURL(file);
//     setVideoUrl(url);
//   };

//   const mapX = (x) => x * scale;
//   const mapY = (y) => y * scale;

//   const getBboxColor = (pose) => {
//     if (!pose) return "#00aaff";
//     const p = pose.toLowerCase();
//     if (p.includes("standing")) return "#0000ff";
//     if (p.includes("sitting")) return "#ffff00";
//     if (p.includes("lying")) return "#ff0000";
//     return "#00aaff";
//   };

//   const handleInference = async () => {
//     if (!videoFile) return alert("Chọn video trước!");

//     // Upload video
//     const formData = new FormData();
//     formData.append("file", videoFile);
//     const uploadRes = await fetch(`${api_host}:${api_port}/api/v1/video/upload`, {
//       method: "POST",
//       body: formData,
//     });
//     if (!uploadRes.ok) return alert("Upload thất bại");

//     // Mở WebSocket
//     const socket = new WebSocket(`ws://${window.location.hostname}:${api_port}/api/v1/video/ws`);
//     setWs(socket);

//     startTime.current = Date.now(); // lưu thời điểm bắt đầu
//     if (timerRef.current) clearInterval(timerRef.current);

//     timerRef.current = setInterval(() => {
//       const elapsed = Math.floor((Date.now() - startTime.current) / 1000); // tính giây thực
//       setElapsedTime(elapsed);
//     }, 1000);

//     socket.onopen = () => console.log("✅ WebSocket connected");

//     socket.onmessage = (event) => {
//       const data = JSON.parse(event.data);

//       if (data.frame_image) {
//         const img = new window.Image();
//         img.src = `data:image/jpeg;base64,${data.frame_image}`;
//         img.onload = () => setKonvaImage(img);
//         setFrameData({
//           frame: `data:image/jpeg;base64,${data.frame_image}`,
//           detections: data.detections,
//         });
//       }

//       if (data.result_summary) {
//         setActionLogs((prev) => {
//           const currentSecond = data.second;
//           const last = prev[prev.length - 1];
//           if (!last || last.second < currentSecond) {
//             return [...prev, { second: currentSecond, action: data.result_summary }];
//           }
//           return prev;
//         });
//       }

//       if (data.gemini_summary) {
//         setGeminiMessages((prev) => [
//           ...prev, 
//           {
//             id: Date.now(),
//             // time: data.second,
//             time: data.timestamp,
//             text: data.gemini_summary,
//           },
//         ]);
//       }
//     };

//     socket.onerror = (err) => console.error("WebSocket error:", err);
//     socket.onclose = () => {
//       console.log("❌ WebSocket closed");
//       if (timerRef.current) clearInterval(timerRef.current);
//     };
//   };

//   const handleStop = () => {
//     if (ws) ws.close();
//     if (timerRef.current) clearInterval(timerRef.current);
//     setWs(null);
//   };

//   return (
//     <div
//       style={{
//         display: "flex",
//         flexDirection: "column",
//         alignItems: "center",
//         justifyContent: "center",
//         minHeight: "100vh",
//         background: "#ffffffff",
//         color: "#000000ff",
//         fontFamily: "Arial, sans-serif",
//         padding: "30px",
//         position: "relative",
//       }}
//     >
//       <h2 style={{ color: "#00ffff", marginBottom: 20, fontSize: "26px" }}>
//         🎥 Video Inference (YOLO + Skeleton)
//       </h2>

//       {/* Upload video */}
//       <div style={{ textAlign: "center", marginBottom: 20 }}>
//         <input
//           type="file"
//           accept="video/*"
//           onChange={handleFileChange}
//           style={{
//             background: "#ffffffff",
//             color: "#000000ff",
//             padding: "8px",
//             borderRadius: "6px",
//             border: "1px solid #00ffff",
//           }}
//         />
//       </div>

//       {/* Video + Log song song */}
//       <div
//         style={{
//           display: "flex",
//           justifyContent: "center",
//           alignItems: "flex-start",
//           gap: 30,
//         }}
//       >
//         {/* Video và canvas */}
//         <div style={{ textAlign: "center" }}>
//           {videoUrl && (
//             <video
//               src={videoUrl}
//               width={480}
//               height={360}
//               controls
//               style={{
//                 borderRadius: 10,
//                 border: "2px solid #00ffff",
//                 boxShadow: "0 0 15px #00ffff55",
//                 marginBottom: 20,
//               }}
//             />
//           )}

//           {frameData && (
//             <Stage
//               width={640}
//               height={480}
//               ref={stageRef}
//               style={{
//                 border: "2px solid #00ffff",
//                 borderRadius: 10,
//                 boxShadow: "0 0 15px #00ffff55",
//               }}
//             >
//               <Layer>
//                 {konvaImage && (
//                   <KonvaImage image={konvaImage} width={640} height={480} />
//                 )}
//                 {frameData.detections?.map((det, idx) => {
//                   const [x1, y1, x2, y2] = det.bbox;
//                   return (
//                     <Group key={idx}>
//                       <Rect
//                         x={mapX(x1)}
//                         y={mapY(y1)}
//                         width={mapX(x2 - x1)}
//                         height={mapY(y2 - y1)}
//                         stroke={getBboxColor(det.posture)}
//                         strokeWidth={2}
//                         cornerRadius={4}
//                       />
//                       <Text
//                         x={mapX(x1) + 4}
//                         y={mapY(y1) - 18}
//                         text={`${det.label} ${(det.confidence * 100).toFixed(1)}%`}
//                         fontSize={12}
//                         fill="#fff"
//                         shadowColor="#000"
//                         shadowBlur={2}
//                       />
//                       {det.keypoints &&
//                         skeletonConnections.map((conn, i) => {
//                           const [s, e] = conn;
//                           if (det.keypoints[s] && det.keypoints[e]) {
//                             return (
//                               <Line
//                                 key={i}
//                                 points={[
//                                   mapX(det.keypoints[s][0]),
//                                   mapY(det.keypoints[s][1]),
//                                   mapX(det.keypoints[e][0]),
//                                   mapY(det.keypoints[e][1]),
//                                 ]}
//                                 stroke="#00ff00"
//                                 strokeWidth={2}
//                                 lineCap="round"
//                                 lineJoin="round"
//                               />
//                             );
//                           }
//                           return null;
//                         })}
//                       {det.keypoints?.map((kp, i) => (
//                         <Circle
//                           key={i}
//                           x={mapX(kp[0])}
//                           y={mapY(kp[1])}
//                           radius={3}
//                           fill="#ff00ff"
//                           stroke="#fff"
//                           strokeWidth={1}
//                         />
//                       ))}
//                     </Group>
//                   );
//                 })}
//               </Layer>
//             </Stage>
//           )}
//         </div>

//         {/* Log + Gemini Chat */}
//         <div style={{display: "flex", flexDirection: "column", alignItems: "center"}}>
//           {/* Log */}
//           <div
//             style={{
//               width: 320,
//               height: 480,
//               background: "#ffffffff",
//               border: "2px solid #00ffff",
//               borderRadius: 10,
//               padding: 20,
//               color: "#000000ff",
//               overflowY: "auto",
//               boxShadow: "0 0 10px #00ffff55",
//             }}
//             id="log-container"
//           >
//             <h3
//               style={{
//                 textAlign: "center",
//                 color: "#00ffff",
//                 marginBottom: 10,
//               }}
//             >
//               🕒 Action Logs
//             </h3>
//             {actionLogs.length === 0 ? (
//               <p style={{ textAlign: "center", color: "#aaa" }}>No data yet...</p>
//             ) : (
//               <table style={{ width: "100%", fontSize: 14 }}>
//                 <thead>
//                   <tr style={{ background: "#00ffff22" }}>
//                     <th>Second</th>
//                     <th>Action</th>
//                   </tr>
//                 </thead>
//                 <tbody>
//                   {actionLogs.map((log, idx) => (
//                     <tr key={idx}>
//                       <td style={{ textAlign: "center" }}>{log.second}s</td>
//                       {/*<td>{log.action}</td>*/}
//                       <td style={{ color: log.action.includes("lying") ? "#ff0000" : "#000" }}>
//                         {log.action}
//                       </td>
//                     </tr>
//                   ))}
//                 </tbody>
//               </table>
//             )}
//           </div>

//           {/* Gemini Chat */}
//           <div
//             style={{
//               width: 320,
//               height: 220,
//               background: "liner-gradient(135deg, #e3f2fd, #bbdefb)",
//               border: "2px solid #00ffff",
//               borderRadius: 12,
//               marginTop: 15,
//               padding: "12px 14px",
//               overflowY: "auto",
//               boxShadow: "0 0 12px #00ffff55",
//               color: "#000",
//             }}
//           >
//             <h3
//               style={{
//                 textAlign: "center",
//                 color: "#007fff",
//                 marginBottom: 8,
//                 fontSize: "15px",
//                 fontWeight: "bold",
//               }}
//             >
//               🤖 Gemini Chat Panel
//             </h3>
//             {geminiMessages.length === 0 ? (
//               <p style={{ textAlign: "center", color: "#555" }}>No summaries yet...</p>
//             ) : (
//               geminiMessages.map((msg, idx) => (
//                 <div
//                   key={idx}
//                   style={{
//                     display: "flex",
//                     flexDirection: "column",
//                     alignItems: "flex-start",
//                     marginBottom: 10,
//                   }}
//                 >
//                   <div
//                     style={{
//                       background: "#0078ff",
//                       color: "white",
//                       padding: "8px 12px",
//                       borderRadius: "16px 16px 16px 4px",
//                       boxShadow: "0 2px 6px rgba(0,0,0,0.2)",
//                       maxWidth: "90%",
//                       fontSize: "14px",
//                     }}
//                   >
//                     {msg.text}
//                   </div>
//                   <span
//                     style={{
//                       fontSize: "12px",
//                       color: "#444",
//                       marginTop: 2,
//                     }}
//                   >
//                     ⏱ {msg.time}s
//                   </span>
//                 </div>
//               ))
//             )}
//           </div>
//         </div>
//       </div>

//       {/* Nút Start/Stop ở dưới cùng */}
//       <div
//         style={{
//           marginTop: 30,
//           display: "flex",
//           justifyContent: "center",
//           gap: 20,
//         }}
//       >
//         <button
//           onClick={handleInference}
//           style={{
//             padding: "12px 30px",
//             background: "#00ffff",
//             color: "#000",
//             fontWeight: "bold",
//             border: "none",
//             borderRadius: 8,
//             cursor: "pointer",
//             fontSize: "16px",
//             boxShadow: "0 0 10px #00ffff55",
//           }}
//         >
//           ▶ Start
//         </button>
//         <button
//           onClick={handleStop}
//           style={{
//             padding: "12px 30px",
//             background: "#ff4444",
//             color: "#fff",
//             fontWeight: "bold",
//             border: "none",
//             borderRadius: 8,
//             cursor: "pointer",
//             fontSize: "16px",
//             boxShadow: "0 0 10px #ff444455",
//           }}
//         >
//           ⏹ Stop
//         </button>
//       </div>
//     </div>
//   );
// };

// export default VideoInference;
import React, { useState, useRef } from "react";
import { Stage, Layer, Image as KonvaImage, Rect, Line, Circle, Text, Group } from "react-konva";

const skeletonConnections = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  [5, 11], [6, 12], [3, 5], [4, 6]
];

const api_host = "http://localhost";
const api_port = 8000;

const ImageInference = () => {
  const [imageFile, setImageFile] = useState(null);
  const [imageObj, setImageObj] = useState(null);
  const [detectionsResult, setDetectionsResult] = useState(null);
  const [classifyResult, setClassifyResult] = useState(null);
  const [posture, setPosture] = useState(null);
  const [finalResult, setFinalResult] = useState(null);
  const [cropUrl, setCropUrl] = useState(null);
  const stageRefPose = useRef();
  const [scale, setScale] = useState(1);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setImageFile(file);
    setDetectionsResult(null);
    setClassifyResult(null);
    setPosture(null);
    setFinalResult(null);
    setCropUrl(null);

    const img = new window.Image();
    img.src = URL.createObjectURL(file);
    img.onload = () => {
      const targetW = 640;
      const targetH = 480;
      const canvas = document.createElement("canvas");
      canvas.width = targetW;
      canvas.height = targetH;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, targetW, targetH);
      canvas.toBlob(
        (blob) => {
          const resizedFile = new File([blob], file.name, { type: file.type });
          setImageFile(resizedFile);
          const resizedImg = new window.Image();
          resizedImg.src = URL.createObjectURL(resizedFile);
          resizedImg.onload = () => setImageObj(resizedImg);
        },
        file.type || "image/png",
        0.9
      );
    };
  };

  const handleInference = async () => {
    if (!imageFile) return;
    const formData = new FormData();
    formData.append("file", imageFile);

    try {
      // --- 1) YOLO Pose ---
      const resY = await fetch(`${api_host}:${api_port}/api/v1/yolo/`, { method: "POST", body: formData });
      if (!resY.ok) throw new Error("YOLO upload failed");
      const dataY = await resY.json();
      const yoloId = dataY.id;

      // --- 2) Info ---
      const infoRes = await fetch(`${api_host}:${api_port}/api/v1/yolo/${yoloId}/info`);
      if (!infoRes.ok) throw new Error("YOLO info failed");
      const detections = await infoRes.json();
      setDetectionsResult(detections);

      // --- 3) Posture ---
      const postureRes = await fetch(`${api_host}:${api_port}/api/v1/yolo/${yoloId}/estimate_posture`);
      let pLabel = "Không phát hiện";
      if (postureRes.ok) {
        const postureJson = await postureRes.json();
        const first = postureJson?.postureEstimation?.[0];
        pLabel = first?.posture ?? "Không phát hiện";
      }
      setPosture(pLabel);

      // --- 4) Classification (crop from bbox) ---
      const classifyForm = new FormData();
      classifyForm.append("file", imageFile);
      classifyForm.append("detection_data", JSON.stringify(detections));
      const classifyRes = await fetch(`${api_host}:${api_port}/api/v1/classify/from_detection`, {
        method: "POST",
        body: classifyForm,
      });
      if (!classifyRes.ok) throw new Error("Classification failed");
      const classifyData = await classifyRes.json();
      const classifyId = classifyData.id;
      const classifications = classifyData.classifications;
      setClassifyResult({ classifications });

      // --- 5) Get cropped image ---
      const cropRes = await fetch(`${api_host}:${api_port}/api/v1/classify/${classifyId}`);
      const cropBlob = await cropRes.blob();
      const cropImageUrl = URL.createObjectURL(cropBlob);
      setCropUrl(cropImageUrl);

      // --- 6) Compare results ---
      const postureLabel = pLabel?.toLowerCase().trim();
      const classifyLabel = classifications?.[0]?.label?.toLowerCase().trim();
      let combined = "";
      if (postureLabel && classifyLabel) {
        combined =
          postureLabel === classifyLabel
            ? `✅ Giống nhau — ${postureLabel}`
            : `⚠️ Khác biệt — YOLO: ${pLabel}, Classify: ${classifications[0].label}`;
      } else combined = "Không đủ dữ liệu";
      setFinalResult(combined);
    } catch (err) {
      console.error("Inference error:", err);
      alert("Inference failed: " + err.message);
    }
  };

  const mapX = (x) => x * scale;
  const mapY = (y) => y * scale;
  const boneColors = ["#00FF00", "#FF00FF", "#FFD700", "#00FFFF"];

  const getBboxColor = (pose) => {
    if (!pose) return "#00aaff";
    const p = pose.toLowerCase();
    if (p.includes("standing")) return "#0000ff";
    if (p.includes("sitting")) return "#ffff00";
    if (p.includes("lying")) return "#ff0000";
    return "#00aaff";
  };

  return (
    <div style={{ textAlign: "center", background: "#fff", color: "#000", minHeight: "100vh", paddingTop: 20 }}>
      <h2 style={{ color: "#00ffff" }}>YOLO Pose + Classification</h2>
      <input type="file" accept="image/*" onChange={handleFileChange} style={{ marginBottom: 12 }} />
      <br />

      {imageObj && (
        <>
          <div style={{ display: "flex", justifyContent: "center", gap: 40 }}>
            {/* YOLO Pose Result */}
            <div>
              <h3>YOLO Pose Result</h3>
              <Stage width={640} height={480} ref={stageRefPose}>
                <Layer>
                  <KonvaImage image={imageObj} />
                  {detectionsResult?.detections?.map((det, idx) => {
                    const [x1, y1, x2, y2] = det.bbox;
                    return (
                      <Group key={idx}>
                        <Rect
                          x={mapX(x1)} y={mapY(y1)}
                          width={mapX(x2 - x1)} height={mapY(y2 - y1)}
                          stroke={getBboxColor(det.posture || posture)} strokeWidth={3} cornerRadius={6}
                        />
                        <Text
                          x={mapX(x1) + 6} y={mapY(y1) - 22}
                          text={`${det.label} ${(det.confidence * 100).toFixed(1)}%`}
                          fontSize={14} fill="#fff" shadowColor="#000" shadowBlur={4}
                        />
                        {det.keypoints && skeletonConnections.map((conn, i) => {
                          const [s, e] = conn;
                          if (det.keypoints[s] && det.keypoints[e]) {
                            const color =
                              i < 4 ? boneColors[0] :
                              i < 9 ? boneColors[1] :
                              i < 14 ? boneColors[2] : boneColors[3];
                            return (
                              <Line
                                key={i}
                                points={[
                                  mapX(det.keypoints[s][0]), mapY(det.keypoints[s][1]),
                                  mapX(det.keypoints[e][0]), mapY(det.keypoints[e][1])
                                ]}
                                stroke={color} strokeWidth={3} lineCap="round" lineJoin="round"
                              />
                            );
                          }
                          return null;
                        })}
                        {det.keypoints?.map((kp, i) => (
                          <Circle key={i} x={mapX(kp[0])} y={mapY(kp[1])} radius={3} fill="#ff00ff" stroke="#fff" strokeWidth={1} />
                        ))}
                      </Group>
                    );
                  })}
                </Layer>
              </Stage>
              <div style={{ marginTop: 8, fontWeight: "bold" }}>Tư thế: {posture ?? "Chưa có"}</div>
            </div>

            {/* Classification Result */}
            <div>
              <h3>Classification Result</h3>
              {cropUrl && (
                <img
                  src={cropUrl}
                  alt="Classification Crop"
                  style={{
                    width: 300, borderRadius: 10,
                    border: "3px solid #ff00ff"
                  }}
                />
              )}
              <div style={{ marginTop: 8, fontWeight: "bold" }}>
                Tư thế: {classifyResult?.classifications?.[0]?.label ?? "Chưa có"}
              </div>
            </div>
          </div>

          {/* Final Comparison */}
          {finalResult && (
            <div style={{
              marginTop: 24,
              background: finalResult.startsWith("⚠️") ? "#b2f5ea" : "#aaffaa",
              borderRadius: 12,
              padding: "12px 24px",
              display: "inline-block",
              fontWeight: 700
            }}>
              {finalResult}
            </div>
          )}

          <div style={{ marginTop: 18 }}>
            <button
              onClick={handleInference}
              style={{
                padding: "10px 24px",
                background: "#00ffff",
                border: "none",
                color: "#111",
                borderRadius: 8,
                fontWeight: 700,
                cursor: "pointer",
              }}
            >
              Inference
            </button>
          </div>
        </>
      )}
    </div>
  );
};

export default ImageInference;