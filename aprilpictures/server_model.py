from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import shutil
import os

app = FastAPI()

# -------- Create uploads folder --------
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------- BASE PATH --------
BASE_PATH = "E:/AI/runs/classify"

# -------- CATEGORY LIST --------
CATEGORIES = [
    "Cleaning Materials",
    "Drainage",
    "Electrical",
    "Equipment",
    "Infrastructure",
    "plumbing",
    "structural"
]



# -------- LOAD MAIN MODELS --------
category_model = YOLO(f"{BASE_PATH}/all_categories_new/weights/best.pt")
parameter_model = YOLO(f"{BASE_PATH}/all_parameter_new/weights/best.pt")

# -------- CACHE --------
rating_models = {}
category_models = {}

# -------- GET CATEGORY-SPECIFIC PARAMETER MODEL --------
def get_category_model(category):

    model_path = f"{BASE_PATH}/{category}_model/weights/best.pt"

    if not os.path.exists(model_path):
        print(f"⚠️ Model not found for category: {category}")
        return None

    if category not in category_models:
        category_models[category] = YOLO(model_path)

    return category_models[category]
# -------- GET RATING MODEL --------

def get_rating_model(parameter):

    model_path = f"{BASE_PATH}/{parameter}_model/weights/best.pt"

    if not os.path.exists(model_path):
        print(f"⚠️ Model not found for parameter: {parameter}")
        return None

    if parameter not in rating_models:
        rating_models[parameter] = YOLO(model_path)

    return rating_models[parameter]    

    
# -------- MAIN PREDICTION FUNCTION --------
def predict_image(image_path):

    # -------- STEP 1: CATEGORY --------
    cat_result = category_model(image_path)
    cat_probs = cat_result[0].probs

    category = cat_result[0].names[cat_probs.top1]
    cat_conf = float(cat_probs.top1conf)

    # -------- STEP 2: PARAMETER (CATEGORY-WISE MODEL) --------
    category_param_model = get_category_model(category)

    if category_param_model is None:
        parameter = "N/A"
        param_conf = 0.0
    else:
        param_result = category_param_model(image_path)
        param_probs = param_result[0].probs

        parameter = param_result[0].names[param_probs.top1]
        param_conf = float(param_probs.top1conf)
    # -------- STEP 3: RATING --------
    rating_model = get_rating_model(parameter)
    if rating_model is None:
        rating = "N/A"
        rating_conf = 0.0
    else:
        rating_result = rating_model(image_path)
        rating_probs = rating_result[0].probs

        rating = rating_result[0].names[rating_probs.top1]
        rating_conf = float(rating_probs.top1conf)
    
    # -------- STEP 4: RANKING SCORE --------
    ranking_score = rating_conf  # you can improve logic here

    return category, cat_conf, parameter, param_conf, rating, rating_conf, ranking_score



# -------- API Endpoint --------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)

    # Save uploaded file
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    category, cat_conf, parameter, p_conf, rating, r_conf, rank = predict_image(file_path)

    return {
        "predicted_category": category,
        "category_confidence": cat_conf,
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
