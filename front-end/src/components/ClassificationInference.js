import React, { useState, useRef } from "react";
import { Stage, Layer, Image as KonvaImage, Text, Group, Rect } from "react-konva";

const api_host = "http://localhost";
const api_port = 8000;

const MAX_WIDTH = 1400;
const MAX_HEIGHT = 1200;

const ImageInference = () => {
  const [imageFile, setImageFile] = useState(null);
  const [imageObj, setImageObj] = useState(null);
  const [results, setResults] = useState(null);
  const [imageId, setImageId] = useState(null);
  const [scale, setScale] = useState(1);
  const stageRef = useRef();

  // 🖼️ Khi người dùng chọn ảnh
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setImageFile(file);
    setResults(null);

    const img = new window.Image();
    img.src = URL.createObjectURL(file);
    img.onload = () => {
      setImageObj(img);

      let s = 1;
      if (img.width > MAX_WIDTH || img.height > MAX_HEIGHT) {
        const scaleX = MAX_WIDTH / img.width;
        const scaleY = MAX_HEIGHT / img.height;
        s = Math.min(scaleX, scaleY);
      }
      setScale(s);
    };
  };

  const handleInference = async () => {
    if (!imageFile) return;
    const formData = new FormData();
    formData.append("file", imageFile);

    const res = await fetch(`${api_host}:${api_port}/api/v1/classify/`, { method: "POST", body: formData });
    const data = await res.json();
    setImageId(data.id);

    // Gọi API lấy chi tiết nhãn + confidence
    const infoRes = await fetch(`${api_host}:${api_port}/api/v1/classify/${data.id}/info`);
    const infoJson = await infoRes.json();
    setResults(infoJson);
  };

  return (
    <div style={{ textAlign: "center", background: "#fff", color: "#000", minHeight: "100vh", paddingTop: "20px" }}>
      <h2 style={{ color: "#00ffff" }}>YOLO Image Classification</h2>
      <input type="file" accept="image/*" onChange={handleFileChange} style={{ marginBottom: "15px" }} />
      <br />

      {imageObj && (
        <>
          <Stage width={imageObj.width * scale} height={imageObj.height * scale} ref={stageRef}>
            <Layer>
              <KonvaImage image={imageObj} scale={{ x: scale, y: scale }} />

              {/* 🔤 Hiển thị nhãn và độ tin cậy */}
              {results?.classifications?.length > 0 && (
                <Group>
                  {results.classifications.map((det, idx) => (
                    <React.Fragment key={idx}>
                      {/* Khung bao quanh text */}
                      <Rect
                        x={20}
                        y={20 + idx * 40}
                        width={300}
                        height={30}
                        fill="#00ffff"
                        cornerRadius={6}
                        shadowBlur={4}
                        opacity={0.8}
                      />
                      <Text
                        x={30}
                        y={25 + idx * 40}
                        text={`${det.label} (${(det.confidence * 100).toFixed(1)}%)`}
                        fontSize={18}
                        fontStyle="bold"
                        fill="#111"
                      />
                    </React.Fragment>
                  ))}
                </Group>
              )}
            </Layer>
          </Stage>

          <br />
          <button
            onClick={handleInference}
            style={{
              padding: "10px 25px",
              background: "#00ffff",
              border: "none",
              color: "#111",
              borderRadius: "8px",
              fontSize: "16px",
              cursor: "pointer",
              marginTop: "20px",
            }}
          >
            Inference
          </button>
        </>
      )}
    </div>
  );
};

export default ImageInference;