from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import shutil
import os

app = FastAPI()

# -------- Create uploads folder --------
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------- Load Parameter Model --------
parameter_model = YOLO("D:/top_accuracy_training/runs/classify/all_parameter_new/weights/best.pt")

# -------- Store Rating Models --------
rating_models = {}

def get_rating_model(parameter):

    if parameter not in rating_models:

        model_path = f"D:/top_accuracy_training/runs/classify/all_parameter_new/{parameter}_model/weights/best.pt"

        if not os.path.exists(model_path):
            raise Exception(f"Rating model not found for parameter: {parameter}")

        rating_models[parameter] = YOLO(model_path)

    return rating_models[parameter]


# -------- Prediction Function --------
def predict_image(image_path):

    # STEP 1 — Predict Parameter
    param_result = parameter_model(image_path)
    param_probs = param_result[0].probs

    parameter = param_result[0].names[param_probs.top1]
    param_conf = float(param_probs.top1conf)

    # STEP 2 — Predict Rating
    rating_model = get_rating_model(parameter)

    rating_result = rating_model(image_path)
    rating_probs = rating_result[0].probs

    rating = rating_result[0].names[rating_probs.top1]
    rating_conf = float(rating_probs.top1conf)

    print(f"Parameter: {parameter} ({param_conf})")
    print(f"Rating: {rating} ({rating_conf})")

    # STEP 3 — Ranking Score
    ranking_score = rating_conf

    return parameter, param_conf, rating, rating_conf, ranking_score


# -------- API Endpoint --------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    # Save uploaded file
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    parameter, p_conf, rating, r_conf, rank = predict_image(file_path)

    return {
        "predicted_parameter": parameter,
        "parameter_confidence": p_conf,
        "predicted_rating": rating,
        "rating_confidence": r_conf,
        "ranking_score": rank
    }


# -------- Health Check --------
@app.get("/")
def home():
    return {"message": "YOLO Prediction API is running"}
