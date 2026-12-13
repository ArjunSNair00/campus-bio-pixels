import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import base64
import cv2
import numpy as np
import torch
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from transformers import AutoImageProcessor, AutoModelForDepthEstimation
from ultralytics import YOLO
from PIL import Image

app = FastAPI()
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[ODRADEK SERVER] Running AI compute on: {device.upper()}")

depth_id = "depth-anything/Depth-Anything-V2-Small-hf"
processor = AutoImageProcessor.from_pretrained(depth_id)
depth_model = AutoModelForDepthEstimation.from_pretrained(depth_id).to(device).eval()
yolo = YOLO("yolov8n.pt")

@app.get("/")
async def get_index():
    return FileResponse("index.html")

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    print("[ODRADEK SERVER] Phone client connected!")
    try:
        while True:
            jpg_bytes = await ws.receive_bytes()
            np_arr = np.frombuffer(jpg_bytes, np.uint8)
            frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame_bgr is None:
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb)
            inputs = processor(images=pil_img, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = depth_model(**inputs)
                depth = outputs.predicted_depth

            depth_resized = torch.nn.functional.interpolate(
                depth.unsqueeze(1), size=(120, 160), mode="bicubic", align_corners=False
            ).squeeze().cpu().numpy()

            d_min, d_max = depth_resized.min(), depth_resized.max()
            depth_norm_f = (depth_resized - d_min) / (d_max - d_min + 1e-6)
            depth_norm = (depth_norm_f * 255.0).astype(np.uint8)

            # Spatial telemetry metrics for procedural audio synthesis
            mean_closeness = float(np.mean(depth_norm_f))
            terrain_roughness = float(np.std(depth_norm_f))

            _, depth_jpg = cv2.imencode(".jpg", depth_norm, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            depth_b64 = base64.b64encode(depth_jpg.tobytes()).decode("ascii")

            results = yolo.predict(frame_bgr, imgsz=320, conf=0.45, verbose=False)
            boxes = []
            for r in results:
                for b in r.boxes:
                    x1, y1, x2, y2 = b.xyxyn[0].tolist()
                    cx = int(np.clip(((x1 + x2) * 0.5) * 160, 0, 159))
                    cy = int(np.clip(((y1 + y2) * 0.5) * 120, 0, 119))
                    obj_closeness = float(depth_norm_f[cy, cx])
                    cls_name = yolo.names[int(b.cls[0])]
                    conf = float(b.conf[0])
                    boxes.append({
                        "label": cls_name,
                        "score": round(conf, 2),
                        "box": [x1, y1, x2 - x1, y2 - y1],
                        "closeness": round(obj_closeness, 3),
                        "pan": round((x1 + x2) - 1.0, 2)
                    })

            await ws.send_json({
                "depth": depth_b64,
                "objects": boxes,
                "stats": {
                    "closeness": round(mean_closeness, 3),
                    "roughness": round(terrain_roughness, 3)
                }
            })
    except WebSocketDisconnect:
        print("[ODRADEK SERVER] Phone client disconnected.")
