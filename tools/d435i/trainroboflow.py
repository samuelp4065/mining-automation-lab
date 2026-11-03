from pathlib import Path

from roboflow import Roboflow
from ultralytics import YOLO

import os


# Download the dataset (Roboflow skips the download if the folder already exists)
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
project = rf.workspace("sdf-1byo9").project("limestone-1ky9i")
version = project.version(6)
dataset = version.download("yolo26")
data_yaml = Path(dataset.location) / "data.yaml"  
                

# Start from COCO-pretrained weights: n (fastest) / s / m (more accurate, slower)
model = YOLO("yolo26s-seg.pt")

# model = YOLO("runs/segment/runs/limestone-seg/weights/best.pt")   # continue from the previous limestone model

# model.train(resume=True)


model.train(
    data=str(data_yaml),
    epochs=300,
    imgsz=640,
    batch=8,        
    device=0,        
    patience=50,     
    lr0=0.002,
    warmup_epochs=1,
    workers=4,
    project="runs",
    name="limestone-seg-v6-ft",
)

# Evaluate the best checkpoint on the validation set
best = YOLO(model.trainer.best)
metrics = best.val(data=str(data_yaml))
print(f"Box  mAP50: {metrics.box.map50:.3f}  mAP50-95: {metrics.box.map:.3f}")
print(f"Mask mAP50: {metrics.seg.map50:.3f}  mAP50-95: {metrics.seg.map:.3f}")




                