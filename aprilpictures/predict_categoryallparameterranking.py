import os
import cv2
import pandas as pd
from ultralytics import YOLO

# =========================================================
# CONFIG
# =========================================================

DETECTION_MODELS_DIR = r"D:/top_accuracy_training_detection/runs/detect"

IMAGE_FOLDER = r"D:/pictures_ai_sample2 - Copy/tests_pictures_sample"

OUTPUT_CSV = r"D:/pictures_ai_sample2 - Copy/aprilpictures/output/final_detection_results27_may.csv"

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# =========================================================
# LOAD ALL DETECTION MODELS
# =========================================================

detection_models = {}

print("\nLoading detection models...\n")

for folder in os.listdir(DETECTION_MODELS_DIR):

    model_folder = os.path.join(DETECTION_MODELS_DIR, folder)

    if not os.path.isdir(model_folder):
        continue

    weights_path = os.path.join(
        model_folder,
        "weights",
        "best.pt"
    )

    if os.path.exists(weights_path):

        parameter_name = folder.replace("_model", "")

        print(f"Loaded: {parameter_name}")

        detection_models[parameter_name] = YOLO(weights_path)

print(f"\nTotal models loaded: {len(detection_models)}")

# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_image(image_path):

    best_result = None

    for parameter_name, model in detection_models.items():

        try:

            results = model(
                image_path,
                conf=0.25,
                verbose=False
            )

        except Exception as e:

            print(f"Model failed: {parameter_name}")
            print(e)

            continue

        for r in results:

            if r.boxes is None or len(r.boxes) == 0:
                continue

            for box in r.boxes:

                try:

                    cls_id = int(box.cls.item())

                    detected_class = model.names[cls_id]

                    conf = float(box.conf.item())

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )

                except Exception:
                    continue

                # BEST DETECTION
                if best_result is None or conf > best_result["confidence"]:

                    best_result = {

                        "parameter_model": parameter_name,
                        "detected_class": detected_class,
                        "confidence": conf,

                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2
                    }

    return best_result

# =========================================================
# MAIN LOOP
# =========================================================

results_list = []

for img_name in os.listdir(IMAGE_FOLDER):

    if not img_name.lower().endswith(SUPPORTED_EXTS):
        continue

    image_path = os.path.join(
        IMAGE_FOLDER,
        img_name
    )

    print(f"\nProcessing: {img_name}")

    img = cv2.imread(image_path)

    if img is None:

        print("Invalid image")
        continue

    try:

        result = predict_image(image_path)

        if result is None:

            print("No detection found")

            results_list.append([

                img_name,

                "No Detection",
                "",
                0,

                "", "", "", ""
            ])

            continue

        print("MODEL:", result["parameter_model"])
        print("CLASS:", result["detected_class"])
        print("CONF :", round(result["confidence"], 3))

        results_list.append([

            img_name,

            result["parameter_model"],
            result["detected_class"],
            round(result["confidence"], 4),

            result["x1"],
            result["y1"],
            result["x2"],
            result["y2"]
        ])

    except Exception as e:

        print(f"Error processing {img_name}")
        print(e)

# =========================================================
# SAVE CSV
# =========================================================

df = pd.DataFrame(results_list, columns=[

    "Image",

    "Parameter_Model",
    "Detected_Class",
    "Confidence",

    "x1",
    "y1",
    "x2",
    "y2"
])

df = df.sort_values(
    by="Confidence",
    ascending=False
)

df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("\n====================================")
print("✅ Detection prediction completed")
print("CSV:", OUTPUT_CSV)