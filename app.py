import os
import glob
import base64
import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
from ultralytics import YOLO

app = FastAPI(title="AI Fruit Object Detection")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
weight_candidates = sorted(
    glob.glob(os.path.join(BASE_DIR, "best*.pt")),
    key=os.path.getmtime,
    reverse=True
)

if not weight_candidates:
    raise FileNotFoundError(f"No best*.pt found in {BASE_DIR}. Place best.pt in this folder.")

MODEL_PATH = weight_candidates[0]
print(f"Loading fruit detection model from: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

def parse_fruit_details(label: str):
    parts = label.split(" ", 1)
    if len(parts) == 2:
        return parts[0], parts[1]
    return "Fresh", label

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open(os.path.join(BASE_DIR, "index.html"), "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict_fruit(file: UploadFile = File(...)):
    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    results = model.predict(img, conf=0.45)
    result = results[0]

    annotated_frame = result.plot(line_width=3, font_size=1.0)
    _, buffer = cv2.imencode(".jpg", annotated_frame)
    encoded_image = base64.b64encode(buffer).decode("utf-8")

    detections = []
    for box in result.boxes:
        cls_id = int(box.cls[0])
        confidence = round(float(box.conf[0]) * 100, 2)
        full_label = model.names[cls_id]
        variety, fruit_name = parse_fruit_details(full_label)

        detections.append({
            "full_label": full_label,
            "variety": variety,
            "fruit_name": fruit_name,
            "confidence": confidence
        })

    return {
        "image": f"data:image/jpeg;base64,{encoded_image}",
        "detections": detections
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)