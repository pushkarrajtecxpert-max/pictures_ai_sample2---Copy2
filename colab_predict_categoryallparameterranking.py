from ultralytics import YOLO
import os
import pandas as pd

# -------- BASE PATH --------
BASE_PATH = "/content/drive/MyDrive/Colab Notebooks/runs_24_3/classify"

# -------- LOAD MAIN MODELS --------
category_model = YOLO(f"{BASE_PATH}/all_categories_new/weights/best.pt")
parameter_model = YOLO(f"{BASE_PATH}/all_parameter_new/weights/best.pt")

# -------- CACHE --------
rating_models = {}
category_models = {}

# -------- NORMALIZE --------
def normalize(text):
    return text.strip().lower()

# -------- BUILD MODEL MAP --------
def build_model_map():
    model_map = {}

    for folder in os.listdir(BASE_PATH):
        full_path = os.path.join(BASE_PATH, folder)

        if os.path.isdir(full_path) and folder.endswith("_model"):
            label = folder.replace("_model", "").strip().lower()
            weight_path = os.path.join(full_path, "weights", "best.pt")

            if os.path.exists(weight_path):
                model_map[label] = weight_path

    return model_map

MODEL_MAP = build_model_map()

print("✅ Available models:")
for k in MODEL_MAP.keys():
    print(" -", k)

# -------- GET CATEGORY MODEL --------
def get_category_model(category):
    key = normalize(category)

    if key not in MODEL_MAP:
        print(f"⚠️ No category model for: {category}")
        return None

    if key not in category_models:
        print(f"✅ Loading category model: {category}")
        category_models[key] = YOLO(MODEL_MAP[key])

    return category_models[key]

# -------- GET RATING MODEL --------
def get_rating_model(parameter):
    key = normalize(parameter)

    if key not in MODEL_MAP:
        print(f"⚠️ No rating model for: {parameter}")
        return None

    if key not in rating_models:
        print(f"✅ Loading rating model: {parameter}")
        rating_models[key] = YOLO(MODEL_MAP[key])

    return rating_models[key]

# -------- MAIN PIPELINE --------
def predict_image(image_path):

    # -------- STEP 1: CATEGORY --------
    cat_result = category_model(image_path)
    cat_probs = cat_result[0].probs

    category = cat_result[0].names[cat_probs.top1]
    cat_conf = float(cat_probs.top1conf)

    # -------- STEP 2: PARAMETER --------
    parameter = "N/A"
    param_conf = 0.0

    category_param_model = get_category_model(category)

    if category_param_model:
        param_result = category_param_model(image_path)
        param_probs = param_result[0].probs

        parameter = param_result[0].names[param_probs.top1]
        param_conf = float(param_probs.top1conf)
    else:
        print(f"🔁 Using fallback parameter model for: {category}")
        param_result = parameter_model(image_path)
        param_probs = param_result[0].probs

        parameter = param_result[0].names[param_probs.top1]
        param_conf = float(param_probs.top1conf)

    # -------- STEP 3: RATING --------
    rating = "N/A"
    rating_conf = 0.0

    rating_model = get_rating_model(parameter)

    if rating_model:
        rating_result = rating_model(image_path)
        rating_probs = rating_result[0].probs

        rating = rating_result[0].names[rating_probs.top1]
        rating_conf = float(rating_probs.top1conf)
    else:
        print(f"❌ No rating model for: {parameter}")

    # -------- STEP 4: SCORE --------
    ranking_score = rating_conf

    return category, cat_conf, parameter, param_conf, rating, rating_conf, ranking_score

# -------- IMAGE LOOP --------
IMAGE_FOLDER = "/content/drive/MyDrive/Colab Notebooks/yolodataset/tests_pictures_sample"

results_list = []

for img in os.listdir(IMAGE_FOLDER):
    if img.lower().endswith((".jpg", ".png", ".jpeg")):

        path = os.path.join(IMAGE_FOLDER, img)

        result = predict_image(path)

        results_list.append([
            img,
            result[0],
            round(result[1], 3),
            result[2],
            round(result[3], 3),
            result[4],
            round(result[5], 3),
            round(result[6], 3)
        ])

# -------- DATAFRAME --------
df = pd.DataFrame(results_list, columns=[
    "Image",
    "Predicted_Category",
    "Category_Confidence",
    "Predicted_Parameter",
    "Parameter_Confidence",
    "Predicted_Rating",
    "Rating_Confidence",
    "Ranking_Score"
])

df = df.sort_values(by="Ranking_Score", ascending=False)

df.to_csv("/content/drive/MyDrive/Colab Notebooks/yolodataset/final_ranking_fixed.csv", index=False)

print("✅ DONE — Results saved.")