from ultralytics import YOLO
import os
import pandas as pd

# Load parameter model
parameter_model = YOLO("D:/pictures_ai_sample2/runs/classify/all_parameter_new/weights/best.pt")

# Dictionary to store rating models
rating_models = {}

def get_rating_model(parameter):
    if parameter not in rating_models:
        model_path = f"runs/classify/{parameter}_model/weights/best.pt"
        rating_models[parameter] = YOLO(model_path)
    return rating_models[parameter]

def predict_image(image_path):
    
    # -------- STEP 1: Predict Parameter --------
    param_result = parameter_model(image_path)
    param_probs = param_result[0].probs
    
    parameter = param_result[0].names[param_probs.top1]
    param_conf = float(param_probs.top1conf)
    
    
    # -------- STEP 2: Predict Rating --------
    rating_model = get_rating_model(parameter)
    
    rating_result = rating_model(image_path)
    rating_probs = rating_result[0].probs
    
    rating = rating_result[0].names[rating_probs.top1]
    rating_conf = float(rating_probs.top1conf)
    print(f"Rating: {rating}, Confidence: {rating_conf}")
    
    # -------- STEP 3: Ranking Score --------
    ranking_score = rating_conf   # you can customize this
    
    return parameter, param_conf, rating, rating_conf, ranking_score



IMAGE_FOLDER = "tests_pictures_sample"
results_list = []

for img in os.listdir(IMAGE_FOLDER):
    if img.lower().endswith((".jpg", ".png", ".jpeg")):
        
        path = os.path.join(IMAGE_FOLDER, img)
        
        parameter, p_conf, rating, r_conf, rank = predict_image(path)
        
        results_list.append([
            img,
            parameter,
            round(p_conf, 3),
            rating,
            round(r_conf, 3),
            round(rank, 3)
        ])

df = pd.DataFrame(results_list, columns=[
    "Image",
    "Predicted_Parameter",
    "Parameter_Confidence",
    "Predicted_Rating",
    "Rating_Confidence",
    "Ranking_Score"
])

# Sort by ranking
df = df.sort_values(by="Ranking_Score", ascending=False)

df.to_csv("final_ranking_output.csv", index=False)

print("Ranking file saved.")