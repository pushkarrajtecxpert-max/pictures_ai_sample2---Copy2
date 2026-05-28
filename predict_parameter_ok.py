import os
import pandas as pd
from ultralytics import YOLO

# ================= CONFIG =================
RUNS_DIR = r"D:\pictures_ai_sample2 - Copy\runs\classify"
IMAGE_FOLDER = r"D:\pictures_ai_sample2 - Copy\tests_pictures_sample"
OUTPUT_CSV = "multi_model_predictions.csv"

# ================= LOAD ALL MODELS =================
models = {}

for folder in os.listdir(RUNS_DIR):

    # Only load folders that contain "_model"
    if folder.endswith("_model") or folder.endswith("_split_model"):

        model_path = os.path.join(RUNS_DIR, folder, "weights", "best.pt")

        if os.path.exists(model_path):
            print(f"Loading model: {folder}")
            models[folder] = YOLO(model_path)

print(f"\nTotal models loaded: {len(models)}")


# ================= PREDICTION =================
results_list = []

for img in os.listdir(IMAGE_FOLDER):
    if img.lower().endswith((".jpg", ".png", ".jpeg")):

        image_path = os.path.join(IMAGE_FOLDER, img)

        for model_name, model in models.items():

            result = model(image_path)
            probs = result[0].probs

            top_class_id = probs.top1
            confidence = float(probs.top1conf)

            class_name = result[0].names[top_class_id]

            results_list.append([
                img,
                model_name,
                class_name,
                round(confidence, 4)
            ])

# ================= SAVE RESULTS =================
df = pd.DataFrame(results_list, columns=[
    "Image",
    "Model_Name",
    "Predicted_Class",
    "Confidence"
])

df.to_csv(OUTPUT_CSV, index=False)

print("\nPrediction completed.")
print(f"Results saved to {OUTPUT_CSV}")