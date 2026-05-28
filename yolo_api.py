from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import shutil
import os

app = FastAPI()

# Load trained YOLO model
model = YOLO(r"D:/pictures_ai_sample2 - Copy/runs/classify/Floor (Cleaning)_model/weights/best.pt")  # change path if needed

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    
    temp_file = f"temp_{file.filename}"
    
    # Save uploaded file temporarily
    with open(temp_file, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Run YOLO prediction
    results = model(temp_file)

    # Extract output (Classification example)
    probs = results[0].probs
    top_class = results[0].names[probs.top1]
    confidence = float(probs.top1conf)

    os.remove(temp_file)

    return {
        "prediction": top_class,
        "confidence": confidence
    }