import os
import shutil
import random
import zipfile
import cv2
import numpy as np
from ultralytics import YOLO

RAW_DIR = "raw_dataset"
YOLO_DIR = "yolo_dataset"

if os.path.exists(YOLO_DIR):
    shutil.rmtree(YOLO_DIR)

CLASSES = [
    "Red Apple",
    "Yellow Banana",
    "Ripe Mango",
    "Fresh Orange",
    "Whole Watermelon"
]

FOLDER_TO_CLASS_ID = {
    "Red_Apple": 0,
    "Yellow_Banana": 1,
    "Ripe_Mango": 2,
    "Fresh_Orange": 3,
    "Whole_Watermelon": 4
}

# Exact COCO mapping: 46=banana, 47=apple, 49=orange
CLASS_TO_COCO = {0: [47], 1: [46], 3: [49]}

for split in ["train", "val"]:
    os.makedirs(os.path.join(YOLO_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(YOLO_DIR, "labels", split), exist_ok=True)

model = YOLO("yolov8n.pt")

def get_instant_fruit_box(img):
    """Instant foreground segmentation using HSV saturation + Otsu threshold (<1ms per image)."""
    small = cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # Fruits have rich color saturation compared to white/neutral backgrounds
    sat = hsv[:, :, 1]
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        area_ratio = (bw * bh) / (160 * 160)
        if 0.14 <= area_ratio <= 0.90:
            return ((x + bw / 2) / 160, (y + bh / 2) / 160, bw / 160, bh / 160)
    return None

valid_samples = []

for folder_name, class_id in FOLDER_TO_CLASS_ID.items():
    folder_path = os.path.join(RAW_DIR, folder_name)
    if not os.path.exists(folder_path):
        continue

    count = 0
    for fname in os.listdir(folder_path):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            continue
        img_path = os.path.join(folder_path, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]
        if h < 180 or w < 180:
            continue

        box_norm = None

        if class_id in CLASS_TO_COCO:
            results = model.predict(img, conf=0.45, imgsz=320, classes=CLASS_TO_COCO[class_id], verbose=False)
            boxes = results[0].boxes
            if len(boxes) == 1:
                x1, y1, x2, y2 = boxes[0].xyxy[0].tolist()
                area_ratio = ((x2 - x1) * (y2 - y1)) / (w * h)
                if 0.15 <= area_ratio <= 0.88:
                    box_norm = (
                        ((x1 + x2) / 2) / w,
                        ((y1 + y2) / 2) / h,
                        (x2 - x1) / w,
                        (y2 - y1) / h
                    )
        else:
            box_norm = get_instant_fruit_box(img)

        if box_norm is not None:
            valid_samples.append((img_path, class_id, box_norm))
            count += 1

    print(f"Clean labeled images for {folder_name}: {count}")

random.shuffle(valid_samples)
split_idx = int(len(valid_samples) * 0.8)
splits = {"train": valid_samples[:split_idx], "val": valid_samples[split_idx:]}

for split_name, items in splits.items():
    for idx, (src_img, cls_id, (xc, yc, wn, hn)) in enumerate(items):
        new_name = f"fruit_{split_name}_{idx:04d}.jpg"
        dst_img = os.path.join(YOLO_DIR, "images", split_name, new_name)
        dst_lbl = os.path.join(YOLO_DIR, "labels", split_name, new_name.replace(".jpg", ".txt"))

        img = cv2.imread(src_img)
        cv2.imwrite(dst_img, img)
        with open(dst_lbl, "w") as f:
            f.write(f"{cls_id} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")

yaml_content = f"""path: /content/yolo_dataset
train: images/train
val: images/val

nc: {len(CLASSES)}
names: {CLASSES}
"""
with open(os.path.join(YOLO_DIR, "data.yaml"), "w") as f:
    f.write(yaml_content)

with zipfile.ZipFile("yolo_dataset.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for root, _, files in os.walk(YOLO_DIR):
        for file in files:
            full_path = os.path.join(root, file)
            rel_path = os.path.relpath(full_path, ".")
            zf.write(full_path, rel_path)

print(f"\nDone! Total clean samples: {len(valid_samples)}")