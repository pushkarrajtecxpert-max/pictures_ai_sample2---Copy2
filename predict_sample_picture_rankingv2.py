import os
import pandas as pd
from ultralytics import YOLO

# Load trained model
model = YOLO("runs/classify/train_new/weights/best.pt")

IMAGE_FOLDER = "D:/cdrive/picture_ai/allpictures"
OUTPUT_CSV = "image_ranking_output_3_3.csv"

results_list = []

for image_name in os.listdir(IMAGE_FOLDER):
    if image_name.lower().endswith((".jpg", ".png", ".jpeg")):
        image_path = os.path.join(IMAGE_FOLDER, image_name)

        results = model(image_path)

        for r in results:
            probs = r.probs
            predicted_class = r.names[probs.top1]
            confidence = float(probs.top1conf)

            results_list.append([
                image_name,
                predicted_class,
                confidence
            ])

df = pd.DataFrame(results_list, columns=[
    "Image_Name",
    "Predicted_Rank",
    "Confidence"
])

df.to_csv(OUTPUT_CSV, index=False)

print("Ranking completed.")