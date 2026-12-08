from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from ultralytics import YOLO
from PIL import Image
from io import BytesIO
import base64
import os
import shutil
import tempfile

app = FastAPI()

# Load trained YOLO model
model = YOLO(r"D:/pictures_ai_sample2 - Copy/runs/classify/Floor (Cleaning)_model/weights/best.pt")  # change path if needed

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    x1: int = Form(...),
    y1: int = Form(...),
    x2: int = Form(...),
    y2: int = Form(...),
):
    """Classify an uploaded image and return the selected rectangular crop."""
    temp_file = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            temp_file = tmp.name
            shutil.copyfileobj(file.file, tmp)

        # Run YOLO prediction on the uploaded image.
        results = model(temp_file)
        probs = results[0].probs
        top_class = results[0].names[probs.top1]
        confidence = float(probs.top1conf)

        # Crop coordinates use pixels, with (0, 0) at the image's top-left.
        with Image.open(temp_file) as source:
            image = source.convert("RGB")
            width, height = image.size
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise HTTPException(
                    status_code=422,
                    detail=f"Crop must be inside image bounds ({width}x{height}) and have positive size.",
                )
            cropped = image.crop((x1, y1, x2, y2))
            output = BytesIO()
            cropped.save(output, format="JPEG", quality=90)

        return {
            "prediction": top_class,
            "confidence": confidence,
            "crop_image": base64.b64encode(output.getvalue()).decode("ascii"),
            "crop_format": "image/jpeg",
            "crop_bounds": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        }
    finally:
        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)
