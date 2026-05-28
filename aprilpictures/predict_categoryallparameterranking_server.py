from ultralytics import YOLO
import os
import pandas as pd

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


# -------- BASE PATH --------
BASE_PATH = "D:/pictures_ai_sample2 - Copy/runs/classify"

# -------- LOAD CATEGORY MODEL --------
# (You should have a trained category classifier)
category_model = YOLO(f"{BASE_PATH}/all_categories_new/weights/best.pt")

# -------- LOAD PARAMETER MODEL --------
parameter_model = YOLO(f"{BASE_PATH}/all_parameter_new/weights/best.pt")

# -------- DICTIONARIES --------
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


# -------- IMAGE LOOP --------
IMAGE_FOLDER = "D:/pictures_ai_sample2 - Copy/tests_pictures_sample"
results_list = []

for img in os.listdir(IMAGE_FOLDER):
    if img.lower().endswith((".jpg", ".png", ".jpeg")):

        path = os.path.join(IMAGE_FOLDER, img)

        category, c_conf, parameter, p_conf, rating, r_conf, rank = predict_image(path)
        print("CATEGORY:", category)
        print("PARAMETER:", parameter)
#        print("MODEL PATH:", model_path)
        results_list.append([
            img,
            category,
            round(c_conf, 3),
            parameter,
            round(p_conf, 3),
            rating,
            round(r_conf, 3),
            round(rank, 3)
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

# -------- SORT --------
df = df.sort_values(by="Ranking_Score", ascending=False)

# -------- SAVE --------
df.to_csv("D:/pictures_ai_sample2 - Copy/aprilpictures/output/final_ranking_with_category_12_5_v2.csv", index=False)

print("✅ Ranking file saved with categories.")