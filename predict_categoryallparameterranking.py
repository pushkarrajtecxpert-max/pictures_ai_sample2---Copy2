# ============================================================
# HYBRID YOLO PIPELINE
# ============================================================
# STEP 1  -> CATEGORY PREDICTION (Classification Model)
# STEP 2  -> PARAMETER DETECTION (Detection Model)
# STEP 3  -> RATING PREDICTION (Classification Model)
#
# OUTPUT:
#   - Annotated Images
#   - Cropped Detection Images
#   - CSV File
#
# ============================================================

import os
import cv2
import pandas as pd
from ultralytics import YOLO

# ============================================================
# CONFIG
# ============================================================

IMAGE_FOLDER = r"D:/pictures_ai_sample2 - Copy/tests_pictures_sample"

OUTPUT_CSV = (
    r"D:/pictures_ai_sample2 - Copy/aprilpictures/output/"
    r"final_detection_ranking.csv"
)

ANNOTATED_DIR = (
    r"D:/pictures_ai_sample2 - Copy/aprilpictures/output/annotated"
)

CROPPED_DIR = (
    r"D:/pictures_ai_sample2 - Copy/aprilpictures/output/cropped"
)

os.makedirs(ANNOTATED_DIR, exist_ok=True)
os.makedirs(CROPPED_DIR, exist_ok=True)

# ============================================================
# CATEGORY CLASSIFICATION MODEL
# ============================================================

CATEGORY_MODEL_PATH = (
    r"D:/pictures_ai_sample2 - Copy/runs/classify/"
    r"all_categories_new/weights/best.pt"
)

category_model = YOLO(CATEGORY_MODEL_PATH)

# ============================================================
# RATING CLASSIFICATION MODEL BASE
# ============================================================

RATING_MODEL_BASE = (
    r"D:/pictures_ai_sample2 - Copy/runs/classify"
)

# ============================================================
# DETECTION MODELS
# ============================================================

DETECTION_MODEL_MAP = {

    "Bin":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Bin_model/weights/best.pt",

    "Bolting":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Bolting_model/weights/best.pt",

    "Door & Door Lock":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Door & Door Lock_model/weights/best.pt",

    "Door (Cleaning)":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Door (Cleaning)_model/weights/best.pt",

    "Drainage (Chamber)":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Drainage (Chamber)_model/weights/best.pt",

    "Drainage (Pipe)":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Drainage (Pipe)_model/weights/best.pt",

    "Drainage (Slope)":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Drainage (Slope)_model/weights/best.pt",

    "Electric Panel":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Electric Panel_model/weights/best.pt",

    "Fan":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Fan_model/weights/best.pt",

    "Light Fixture":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Light Fixture_model/weights/best.pt",

    "Mirror":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Mirror_model/weights/best.pt",

    "Rain Water Pipe":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Rain Water Pipe_model/weights/best.pt",

    "Signage Visibility":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Signage Visibility_model/weights/best.pt",

    "Urinal Condition":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Urinal Condition_model/weights/best.pt",

    "Wall (Tile Cleaning)":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Wall (Tile Cleaning)_model/weights/best.pt",

    "Wall Finish (Plaster_Other)":
    r"D:/top_accuracy_training_detection/runs/detect/"
    r"Wall Finish (Plaster_Other)_model/weights/best.pt",
}

# ============================================================
# CACHE
# ============================================================

detection_models = {}
rating_models = {}

# ============================================================
# GET DETECTION MODEL
# ============================================================

def get_detection_model(parameter):

    if parameter not in DETECTION_MODEL_MAP:

        print(f"⚠ Detection model not found: {parameter}")
        return None

    model_path = DETECTION_MODEL_MAP[parameter]

    if not os.path.exists(model_path):

        print(f"⚠ Missing model file: {model_path}")
        return None

    if parameter not in detection_models:

        print(f"Loading detection model: {parameter}")

        detection_models[parameter] = YOLO(model_path)

    return detection_models[parameter]

# ============================================================
# GET RATING MODEL
# ============================================================

def get_rating_model(parameter):

    model_path = os.path.join(
        RATING_MODEL_BASE,
        f"{parameter}_model",
        "weights",
        "best.pt"
    )

    if not os.path.exists(model_path):

        print(f"⚠ Rating model missing: {parameter}")
        return None

    if parameter not in rating_models:

        print(f"Loading rating model: {parameter}")

        rating_models[parameter] = YOLO(model_path)

    return rating_models[parameter]

# ============================================================
# DRAW DETECTION BOXES
# ============================================================

def draw_boxes(image, boxes, names):

    for box in boxes:

        try:

            cls_id = int(box.cls[0])

            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )

            label = f"{names[cls_id]} {conf:.2f}"

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                label,
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        except Exception as e:

            print("Draw error:", e)

    return image

# ============================================================
# PREDICT IMAGE
# ============================================================

def predict_image(image_path):

    results_data = []

    image = cv2.imread(image_path)

    if image is None:

        print(f"❌ Invalid image: {image_path}")
        return results_data

    filename = os.path.basename(image_path)

    print("\n================================================")
    print("IMAGE:", filename)

    # ========================================================
    # STEP 1 -> CATEGORY CLASSIFICATION
    # ========================================================

    category_result = category_model(image_path)

    category_probs = category_result[0].probs

    category = category_result[0].names[
        category_probs.top1
    ]

    category_conf = float(
        category_probs.top1conf
    )

    print("CATEGORY:", category)
    print("CATEGORY CONF:", round(category_conf, 4))

    # ========================================================
    # STEP 2 -> DETECTION MODEL
    # ========================================================

    detection_model = get_detection_model(category)

    if detection_model is None:

        print("⚠ No detection model available")
        return results_data

    detect_results = detection_model.predict(
        image_path,
        conf=0.25,
        imgsz=640,
        verbose=False
    )

    annotated_img = image.copy()

    detection_found = False

    for r in detect_results:

        if r.boxes is None:
            continue

        if len(r.boxes) == 0:
            continue

        detection_found = True

        annotated_img = draw_boxes(
            annotated_img,
            r.boxes,
            detection_model.names
        )

        # ====================================================
        # LOOP THROUGH DETECTIONS
        # ====================================================

        for idx, box in enumerate(r.boxes):

            try:

                cls_id = int(box.cls[0])

                parameter = detection_model.names[
                    cls_id
                ]

                det_conf = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

            except Exception as e:

                print("Detection parse error:", e)
                continue

            print("PARAMETER:", parameter)

            # =================================================
            # CROP DETECTION
            # =================================================

            crop = image[y1:y2, x1:x2]

            crop_filename = (
                f"{os.path.splitext(filename)[0]}"
                f"_crop_{idx}.jpg"
            )

            crop_path = os.path.join(
                CROPPED_DIR,
                crop_filename
            )

            if crop.size > 0:

                cv2.imwrite(
                    crop_path,
                    crop
                )

            # =================================================
            # STEP 3 -> RATING PREDICTION
            # =================================================

            rating_model = get_rating_model(parameter)

            rating = "N/A"
            rating_conf = 0.0

            if rating_model is not None and crop.size > 0:

                try:

                    rating_result = rating_model(
                        crop_path
                    )

                    rating_probs = rating_result[0].probs

                    rating = rating_result[0].names[
                        rating_probs.top1
                    ]

                    rating_conf = float(
                        rating_probs.top1conf
                    )

                except Exception as e:

                    print("Rating prediction error:", e)

            # =================================================
            # SAVE RESULT
            # =================================================

            results_data.append({

                "Image":
                filename,

                "Predicted_Category":
                category,

                "Category_Confidence":
                round(category_conf, 4),

                "Predicted_Parameter":
                parameter,

                "Parameter_Confidence":
                round(det_conf, 4),

                "Predicted_Rating":
                rating,

                "Rating_Confidence":
                round(rating_conf, 4),

                "Ranking_Score":
                round(rating_conf, 4),

                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

    # ========================================================
    # SAVE ANNOTATED IMAGE
    # ========================================================

    if detection_found:

        annotated_path = os.path.join(
            ANNOTATED_DIR,
            filename
        )

        cv2.imwrite(
            annotated_path,
            annotated_img
        )

    return results_data

# ============================================================
# MAIN
# ============================================================

def main():

    all_results = []

    image_files = [

        f for f in os.listdir(IMAGE_FOLDER)

        if f.lower().endswith(
            (".jpg", ".jpeg", ".png")
        )
    ]

    print("\n========================================")
    print(f"TOTAL IMAGES: {len(image_files)}")
    print("========================================")

    for img_name in image_files:

        image_path = os.path.join(
            IMAGE_FOLDER,
            img_name
        )

        try:

            rows = predict_image(
                image_path
            )

            all_results.extend(rows)

        except Exception as e:

            print(f"\n❌ Error processing {img_name}")
            print(e)

    # ========================================================
    # SAVE CSV
    # ========================================================

    if len(all_results) > 0:

        df = pd.DataFrame(all_results)

        df = df.sort_values(
            by="Ranking_Score",
            ascending=False
        )

        df.to_csv(
            OUTPUT_CSV,
            index=False
        )

        print("\n✅ CSV SAVED:")
        print(OUTPUT_CSV)

    else:

        print("\n⚠ No detections found")

    print("\n✅ COMPLETE")

# ============================================================

if __name__ == "__main__":

    main()