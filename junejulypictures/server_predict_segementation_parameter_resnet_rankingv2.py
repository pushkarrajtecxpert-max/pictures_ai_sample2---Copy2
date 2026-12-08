import asyncio
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image, ImageOps
import numpy as np
import io
import os
import re
import csv
import traceback
import pyodbc

app = FastAPI()

# Lets the HTML portal (opened as a file or hosted on another address) call this API.
# For production, replace "*" with the portal's address, e.g. ["http://10.0.0.5:8080"].
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------- BASE PATH --------
BASE_PATH = "E:/AI/runs/classify"

# -------- SQL SERVER CONNECTION --------
# Recommended production approach:
# Create a Windows environment variable named TPM_SQL_CONN_STR,
# then restart the Windows service.
SQL_CONN_STR1 = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    "SERVER=tecxpertsqldb-ci-b.database.windows.net;"
    "DATABASE=TPM;"
    "UID=tpm_client;"
    "PWD=Tecxpert@123.!;"
    "Encrypt=yes;"
    "TrustServerCertificate=no;"
    "Connection Timeout=10;"
)
SQL_CONN_STR = os.getenv("TPM_SQL_CONN_STR", SQL_CONN_STR1)


def describe_sql_target():
    """Driver, server and database of the SQL connection (never the user or password)."""
    parts = {}
    for item in SQL_CONN_STR.split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            parts[key.strip().lower()] = value.strip()

    source = (
        "TPM_SQL_CONN_STR environment variable"
        if os.getenv("TPM_SQL_CONN_STR")
        else "default in main.py"
    )
    return (
        f"driver={parts.get('driver')} server={parts.get('server')} "
        f"database={parts.get('database') or parts.get('initial catalog')} "
        f"(from {source})"
    )


# Shown once at start-up: confirms which database the API really connects to
# and which ODBC drivers exist on this machine.
print("SQL target:", describe_sql_target())
print("ODBC drivers installed:", pyodbc.drivers())

# -------- LOAD SEGMENTATION MODEL --------
segmentation_model = YOLO(
    f"{BASE_PATH}/all_parameter_new/weights/seg-best.pt"
)

# -------- RATING MODEL CACHE --------
rating_models = {}

# -------- PARAMETER -> ACTUAL RATING FOLDER --------
PARAMETER_TO_FOLDER = {
    "Bin": "Bin_model",
    "Bleaching Powder": None,
    "JSC Name & Code Plate / Board": None,
    "Broom": None,
    "Light Fixture": "Light Fixture_model",
    "Door (Cleaning)": "Door (Cleaning)_model",
    "WC Condition": "WC Condition_model",
    "Bolting": "Bolting_model",
    "Door & Door Lock": "Door & Door Lock_model",
    "Drainage (Chamber)": "Drainage (Chamber)_model",
    "Manhole Cover & Chamber": "Manhole Cover & Chamber_model",
    "Duster": None,
    "Electric Panel": "Electric Panel_model",
    "Power supply": "Power supply_model",
    "Entrance Gate": "Entrance Gate_model",
    "Fan": "Fan_model",
    "Floor (Cleaning)": "Floor (Cleaning)_model",
    "Floor Marble/Tiles": "Floor Marble_Tiles_model",
    "Drainage (Slope)": "Drainage (Slope)_model",
    "Mirror": "Mirror_model",
    "Mirror Cleanliness": "Mirror Cleanliness_model",
    "Drainage (Pipe)": "Drainage (Pipe)_model",
    "Rain Water Pipe": "Rain Water Pipe_model",
    "Wiring & Piping": None,
    "Pump & Moter": "Pump & Moter_model",
    "Signage Visibility": "Signage Visibility_model",
    "Switches and Board": "Switches and Board_model",
    "Tap": "Tap_model",
    "Water Supply": "Water Supply_model",
    "Toilet Cleaner (Harpic)": "Toilet Cleaner (Harpic)_model",
    "Urinal Condition": "Urinal Condition_model",
    "Urinal Cleanliness": "Urinal Cleanliness_model",
    "WC Cleanliness": "WC Cleanliness_model",
    "Wall (Tile Cleaning)": "Wall (Tile Cleaning)_model",
    "Wall Finish (Plaster/Other)": "Wall Finish (Plaster_Other)_model",
    "Paint ( wall,door, window etc.)": None,
    "Wall Tiles": "Wall Tiles_model",
    "Wash Basin": "Wash Basin_model",
    "Handwash": None,
    "Water Meter": None,
    "Water Tank Connection": "Water Tank Connection_model",
    "Wiper": None,
    "Ventilation": None,
}

# object -> list of:
# (parameter, section, category, domain, prior)
OBJECT_TO_PARAMETERS = {
    "Bin": [
        ("Bin", "Surface", "Sanitary Hygiene", "Cleanliness & Hygiene", 1.0),
    ],

    "Bleaching Powder": [
        ("Bleaching Powder", "Floor Care", "Cleaning Materials", "Material", 1.0),
    ],

    "Board": [
        (
            "JSC Name & Code Plate / Board",
            "Regulatory",
            "Statuary compliance",
            "Compliance & Governance",
            1.0,
        ),
    ],

    "Broom": [
        ("Broom", "Floor Care", "Cleaning Materials", "Material", 1.0),
    ],

    "Bulb": [
        (
            "Light Fixture",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
    ],

    "Door": [
        (
            "Door (Cleaning)",
            "Hygiene compliance",
            "Cleanliness & Hygiene compliance",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "WC Condition",
            "Toilet Appliances",
            "Sanitary chinaware appliances",
            "Civil Repair & Maintenance",
            1.0,
        ),
    ],

    "Door Bolt": [
        (
            "Bolting",
            "Protective Gear",
            "User Safety",
            "WC Doors, Gates & Bolting",
            1.0,
        ),
    ],

    "Door Handle": [
        (
            "Door & Door Lock",
            "Protective Gear",
            "User Safety",
            "WC Doors, Gates & Bolting",
            1.0,
        ),
    ],

    "Door Lock": [
        (
            "Door & Door Lock",
            "Protective Gear",
            "User Safety",
            "WC Doors, Gates & Bolting",
            1.0,
        ),
    ],

    "Drainage chamber": [
        (
            "Drainage (Chamber)",
            "Drainage Condition",
            "Drainage & Disposal",
            "Disposal - Drainage & Chambers",
            1.0,
        ),
        (
            "Manhole Cover & Chamber",
            "Drainage Condition",
            "Drainage & Disposal",
            "Disposal - Drainage & Chambers",
            1.0,
        ),
    ],

    "Duster": [
        ("Duster", "Floor Care", "Cleaning Materials", "Material", 1.0),
    ],

    "Electric Panel": [
        (
            "Electric Panel",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
        (
            "Power supply",
            "Electricity connection",
            "Electric Service",
            "Electricity",
            1.0,
        ),
    ],

    "ElectricityMeter": [
        (
            "Power supply",
            "Electricity connection",
            "Electric Service",
            "Electricity",
            1.0,
        ),
        (
            "Water Meter",
            "Water Supply",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            0.18,
        ),
    ],

    "Entrance Gate": [
        (
            "Entrance Gate",
            "Protective Gear",
            "User Safety",
            "WC Doors, Gates & Bolting",
            1.0,
        ),
    ],

    "Fan": [
        (
            "Fan",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
        (
            "Ventilation",
            "Ventilation",
            "Ventilation",
            "Adequate Ventilation Facility",
            1.0,
        ),
    ],

    "Floor": [
        (
            "Floor (Cleaning)",
            "Hygiene compliance",
            "Cleanliness & Hygiene compliance",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "Floor Marble/Tiles",
            "Finishing",
            "Civil",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Drainage (Slope)",
            "Drainage Condition",
            "Drainage & Disposal",
            "Disposal - Drainage & Chambers",
            1.0,
        ),
    ],

    "Mirror": [
        (
            "Mirror",
            "Accessories",
            "Sanitary Fixtures",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Mirror Cleanliness",
            "Surface",
            "Sanitary Hygiene",
            "Cleanliness & Hygiene",
            1.0,
        ),
    ],

    "Pipe": [
        (
            "Drainage (Pipe)",
            "Drainage Condition",
            "Drainage & Disposal",
            "Disposal - Drainage & Chambers",
            1.0,
        ),
        (
            "Rain Water Pipe",
            "water fitting",
            "Plumbing & water fitting",
            "Water Supply & Arrangements",
            1.0,
        ),
        (
            "Wiring & Piping",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
    ],

    "Pump & Moter": [
        (
            "Pump & Moter",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
    ],

    "Signage Visibility": [
        (
            "Signage Visibility",
            "Access Route",
            "General external Issues",
            "Core Operational Standards",
            1.0,
        ),
    ],

    "Switches and Board": [
        (
            "Switches and Board",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
        (
            "Power supply",
            "Electricity connection",
            "Electric Service",
            "Electricity",
            1.0,
        ),
    ],

    "Tap": [
        (
            "Tap",
            "Water Fixtures",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
        (
            "Water Supply",
            "Water Supply",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
    ],

    "Toilet Brush": [
        (
            "Toilet Cleaner (Harpic)",
            "Toilet Care",
            "Cleaning Materials",
            "Material",
            1.0,
        ),
    ],

    "Tube Light": [
        (
            "Light Fixture",
            "Appliances",
            "Electric Fixtures Appliances",
            "Electricity",
            1.0,
        ),
    ],

    "Urinal": [
        (
            "Urinal Cleanliness",
            "Fixture Hygiene",
            "Sanitary Hygiene",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "Urinal Condition",
            "Toilet Appliances",
            "Sanitary chinaware appliances",
            "Civil Repair & Maintenance",
            1.0,
        ),
    ],

    "WC Cleanliness": [
        (
            "WC Cleanliness",
            "Hygiene Care",
            "Sanitary Hygiene",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "WC Condition",
            "Toilet Appliances",
            "Sanitary chinaware appliances",
            "Civil Repair & Maintenance",
            1.0,
        ),
    ],

    "Wall": [
        (
            "Wall (Tile Cleaning)",
            "Hygiene compliance",
            "Cleanliness & Hygiene compliance",
            "Cleanliness & Hygiene",
            0.72,
        ),
        (
            "Wall Finish (Plaster/Other)",
            "Masonary & structure",
            "Civil",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Paint ( wall,door, window etc.)",
            "Finishing",
            "Civil",
            "Civil Repair & Maintenance",
            1.0,
        ),
    ],

    "Wall Tile": [
        (
            "Wall Tiles",
            "Finishing",
            "Civil",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Wall (Tile Cleaning)",
            "Hygiene compliance",
            "Cleanliness & Hygiene compliance",
            "Cleanliness & Hygiene",
            1.0,
        ),
    ],

    "Wash Basin": [
        (
            "Wash Basin",
            "Basins",
            "Sanitary Fixtures",
            "Civil Repair & Maintenance",
            1.0,
        ),
        (
            "Wash Basin",
            "Surface",
            "Sanitary Hygiene",
            "Cleanliness & Hygiene",
            1.0,
        ),
        (
            "Handwash",
            "Reusable Items",
            "Cleaning Materials",
            "Material",
            1.0,
        ),
    ],

    "Water Supply": [
        (
            "Water Supply",
            "Water Supply",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
        (
            "Water Meter",
            "Water Supply",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
    ],

    "Water Tank Connection": [
        (
            "Water Tank Connection",
            "Water Storage",
            "Plumbing & Water supply",
            "Water Supply & Arrangements",
            1.0,
        ),
    ],

    "Wiper": [
        ("Wiper", "Floor Care", "Cleaning Materials", "Material", 1.0),
    ],
}

# -------- TEXT NORMALIZATION --------
def normalize_text(value):
    if value is None:
        return ""

    value = str(value).strip().lower()
    value = value.replace("&", "and")
    value = value.replace("–", "-").replace("—", "-")

    return " ".join(value.split())

# -------- POSITIVE / NEGATIVE RATING TYPE --------
# PositiveNegativeRanking.csv maps (Parameter_Name, Rating_Name) -> Observation_Type
# (Positive / Negative / Neutral). Rows whose Parameter_Name is NULL are generic
# ratings (e.g. "Dirty") that are used only when no parameter-specific row exists.
# Put the CSV next to main.py, or set the POS_NEG_CSV environment variable.
POS_NEG_CSV = os.getenv(
    "POS_NEG_CSV",
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "PositiveNegativeRanking.csv"
    )
)

_pos_neg_cache = {"mtime": None, "specific": {}, "generic": {}}


def key_of(value):
    """'Floor Marble/Tiles' and 'Floor Marble_Tiles' give the same key."""
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value or "").lower().replace("&", "and")
    )


def load_pos_neg_table():
    """Loads the CSV, and reloads it automatically if the file is edited."""
    try:
        mtime = os.path.getmtime(POS_NEG_CSV)
    except OSError:
        print(f"Positive/Negative CSV not found: {POS_NEG_CSV}")
        return _pos_neg_cache

    if _pos_neg_cache["mtime"] == mtime:
        return _pos_neg_cache

    rows = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(POS_NEG_CSV, newline="", encoding=encoding) as file:
                rows = list(csv.DictReader(file))
            break
        except UnicodeDecodeError:
            continue

    if rows is None:
        print(f"Could not decode Positive/Negative CSV: {POS_NEG_CSV}")
        return _pos_neg_cache

    specific = {}
    generic = {}

    for row in rows:
        rating_key = key_of(row.get("Rating_Name"))
        observation = (row.get("Observation_Type") or "").strip()

        if not rating_key or not observation:
            continue

        parameter_name = (row.get("Parameter_Name") or "").strip()

        if parameter_name and parameter_name.upper() != "NULL":
            specific.setdefault((key_of(parameter_name), rating_key), observation)
        else:
            generic.setdefault(rating_key, set()).add(observation)

    _pos_neg_cache.update(mtime=mtime, specific=specific, generic=generic)
    print(
        f"Loaded Positive/Negative CSV: {len(specific)} parameter-specific "
        f"and {len(generic)} generic rating(s)"
    )
    return _pos_neg_cache


def get_rating_type(parameter, rating):
    """
    Returns "Positive", "Negative" or "Neutral" for a predicted rating,
    "Unknown" if the CSV has no entry for it, or None if there is no rating.
    """
    if not parameter or not rating:
        return None

    table = load_pos_neg_table()
    rating_key = key_of(rating)

    observation = table["specific"].get((key_of(parameter), rating_key))
    if observation:
        return observation

    generic = table["generic"].get(rating_key)
    if generic and len(generic) == 1:
        return next(iter(generic))

    return "Unknown"

# -------- CHECK DATABASE FLAG --------
def get_parameter_prediction_applicability(parameter):
    """
    Checks the active parameter record in SQL Server.

    Returns:
        True  -> API should run AI prediction.
        False -> API should return Not applicable for prediction.
        None  -> No matching active Checklist_Name was found.

    Assumes column:
        IsPredictionApplicable BIT NOT NULL DEFAULT 1
    """
    if not parameter or not str(parameter).strip():
        return None

    query = """
        SELECT TOP 1 IsPredictionApplicable
        FROM dbo.TSPL_TP_Parameter_Master
        WHERE Status = ?
          AND LTRIM(RTRIM(Checklist_Name)) = LTRIM(RTRIM(?))
    """

    try:
        with pyodbc.connect(SQL_CONN_STR, timeout=10) as connection:
            cursor = connection.cursor()
            cursor.execute(query, ("Active", parameter))
            row = cursor.fetchone()

        if row is None:
            print(
                f"Active parameter not found in database: {parameter}"
            )
            return None

        return bool(row[0])

    except Exception as error:
        # Fail open: retain AI prediction if SQL is temporarily unavailable.
        # This avoids blocking all field users because of a database outage.
        print(
            f"Database check failed for parameter '{parameter}': {error}"
        )
        return None

# -------- GET / CACHE RATING MODEL --------
def get_rating_model(parameter):
    if not parameter:
        return None

    folder_name = PARAMETER_TO_FOLDER.get(parameter)

    if not folder_name:
        print(f"Rating folder mapping not found for parameter: {parameter}")
        return None

    model_path = f"{BASE_PATH}/{folder_name}/weights/best.pt"

    if not os.path.exists(model_path):
        print(
            f"Rating model not found for parameter: {parameter}. "
            f"Expected path: {model_path}"
        )
        return None

    if parameter not in rating_models:
        try:
            rating_models[parameter] = YOLO(model_path)
            print(f"Loaded rating model for: {parameter}")
        except Exception as error:
            print(
                f"Could not load rating model for '{parameter}' "
                f"from '{model_path}': {error}"
            )
            return None

    return rating_models[parameter]

# -------- PREDICT RATING FOR ONE PARAMETER --------
def predict_rating_for_parameter(parameter, image_np):
    try:
        rating_model = get_rating_model(parameter)

        if rating_model is None:
            return None, None

        rating_result = rating_model.predict(
            source=image_np,
            verbose=False,
            save=False,
            save_txt=False,
            save_crop=False
        )

        if not rating_result:
            print(f"Rating prediction returned no results for: {parameter}")
            return None, None

        result = rating_result[0]

        if result.probs is None:
            print(
                f"Rating model is not a classification model, "
                f"or it returned no class probabilities for: {parameter}"
            )
            return None, None

        rating_probs = result.probs
        rating_class_id = int(rating_probs.top1)

        model_names = result.names
        rating = (
            model_names[rating_class_id]
            if isinstance(model_names, dict)
            else model_names[rating_class_id]
        )

        rating_confidence = float(rating_probs.top1conf)

        return rating, rating_confidence

    except Exception as error:
        print(f"Rating prediction failed for '{parameter}': {error}")
        return None, None

# -------- SEGMENTATION PREDICTION --------
def run_segmentation(image_np, conf=0.25, imgsz=640):
    results = segmentation_model.predict(
        source=image_np,
        conf=conf,
        imgsz=imgsz,
        verbose=False,
        save=False,
        save_txt=False,
        save_crop=False
    )

    if not results:
        return []

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        return []

    names = segmentation_model.names
    predictions = []

    for box in result.boxes:
        class_id = int(box.cls.item())
        confidence = float(box.conf.item())

        class_name = (
            names[class_id]
            if isinstance(names, dict)
            else names[class_id]
        )

        predictions.append((class_name, confidence))

    return sorted(predictions, key=lambda item: item[1], reverse=True)

# -------- MAP DETECTED OBJECTS TO PARAMETERS --------
def filter_candidates(candidates, section=None, category=None, domain=None):
    section_norm = normalize_text(section)
    category_norm = normalize_text(category)
    domain_norm = normalize_text(domain)

    filtered = candidates

    if section_norm:
        filtered = [
            candidate for candidate in filtered
            if normalize_text(candidate["section"]) == section_norm
        ]

    if category_norm:
        filtered = [
            candidate for candidate in filtered
            if normalize_text(candidate["category"]) == category_norm
        ]

    if domain_norm:
        filtered = [
            candidate for candidate in filtered
            if normalize_text(candidate["domain"]) == domain_norm
        ]

    return filtered


def map_to_parameters(
    object_preds,
    section=None,
    category=None,
    domain=None,
    topk=3
):
    if not object_preds:
        return []

    candidates = []

    for object_name, object_confidence in object_preds:
        parameter_mappings = OBJECT_TO_PARAMETERS.get(object_name, [])

        for parameter, parameter_section, parameter_category, parameter_domain, prior in parameter_mappings:
            candidates.append({
                "parameter": parameter,
                "section": parameter_section,
                "category": parameter_category,
                "domain": parameter_domain,
                "score": float(object_confidence) * float(prior),
            })

    if not candidates:
        return []

    # Preserve all raw candidates for fallback.
    all_candidates = candidates

    # Most precise: Section + Category + Domain.
    filtered = filter_candidates(
        all_candidates,
        section=section,
        category=category,
        domain=domain
    )

    if filtered:
        candidates = filtered
    else:
        # Next: Category + Domain.
        filtered = filter_candidates(
            all_candidates,
            category=category,
            domain=domain
        )

        if filtered:
            candidates = filtered
        else:
            # Next: Domain only.
            filtered = filter_candidates(
                all_candidates,
                domain=domain
            )

            if filtered:
                candidates = filtered
            else:
                # Final fallback: use segmentation candidates without hierarchy filtering.
                candidates = all_candidates

    best_by_parameter = {}

    for candidate in candidates:
        parameter = candidate["parameter"]

        if (
            parameter not in best_by_parameter
            or candidate["score"] > best_by_parameter[parameter]["score"]
        ):
            best_by_parameter[parameter] = candidate

    ranked_parameters = list(best_by_parameter.values())
    ranked_parameters.sort(key=lambda item: item["score"], reverse=True)

    return ranked_parameters[:topk]

# -------- NORMAL AI PREDICTION --------
def predict_image(image_np, section, category, domain, received_parameter):
    object_predictions = run_segmentation(image_np)

    parameter_predictions = map_to_parameters(
        object_predictions,
        section=section,
        category=category,
        domain=domain,
        topk=3
    )

    detected_objects_top3 = [
        object_name
        for object_name, _ in object_predictions[:3]
    ]

    predicted_parameters_top3 = []

    for parameter_item in parameter_predictions:
        parameter_name = parameter_item["parameter"]
        parameter_confidence = float(parameter_item["score"])

        rating, rating_confidence = predict_rating_for_parameter(
            parameter_name,
            image_np
        )

        predicted_parameters_top3.append({
            "parameter": parameter_name,
            "confidence": round(parameter_confidence, 4),
            "rating": rating,
            "rating_type": get_rating_type(parameter_name, rating),
            "rating_confidence": (
                round(rating_confidence, 4)
                if rating_confidence is not None
                else None
            )
        })

    if predicted_parameters_top3:
        top_prediction = predicted_parameters_top3[0]

        predicted_parameter = top_prediction["parameter"]
        parameter_confidence = top_prediction["confidence"]
        predicted_rating = top_prediction["rating"]
        predicted_rating_type = top_prediction["rating_type"]
        rating_confidence = top_prediction["rating_confidence"]
    else:
        predicted_parameter = None
        parameter_confidence = None
        predicted_rating = None
        predicted_rating_type = None
        rating_confidence = None

    return {
        "received_section": section,
        "received_category": category,
        "received_domain": domain,
        "received_parameter": received_parameter,
        "prediction_applicable": True,
        "message": "Prediction completed.",
        "predicted_parameter": predicted_parameter,
        "parameter_confidence": parameter_confidence,
        "detected_objects_top3": detected_objects_top3,
        "predicted_parameters_top3": predicted_parameters_top3,
        "predicted_rating": predicted_rating,
        "predicted_rating_type": predicted_rating_type,
        "rating_confidence": rating_confidence
    }

# -------- NOT-APPLICABLE RESPONSE --------
def not_applicable_response(
    section,
    category,
    domain,
    received_parameter
):
    return {
        "received_section": section,
        "received_category": category,
        "received_domain": domain,
        "received_parameter": received_parameter,
        "prediction_applicable": False,
        "message": "Not applicable for prediction.",
        "predicted_parameter": "Not applicable for prediction",
        "parameter_confidence": None,
        "detected_objects_top3": [],
        "predicted_parameters_top3": [],
        "predicted_rating": None,
        "predicted_rating_type": None,
        "rating_confidence": None
    }

# -------- API ENDPOINT --------
async def handle_predict(
    file: UploadFile = File(...),
    section: str = Form(None),
    category: str = Form(None),
    domain: str = Form(None),
    parameter: str = Form(None)
):
    """
    Multipart form-data fields expected from mobile:

    file      : uploaded image file (required)
    section   : selected section name (optional)
    category  : selected category name (optional)
    domain    : selected domain name (optional)
    parameter : selected Checklist_Name / parameter (optional)
    """

    prediction_applicable = get_parameter_prediction_applicability(parameter)

    if prediction_applicable is False:
        return not_applicable_response(
            section=section,
            category=category,
            domain=domain,
            received_parameter=parameter
        )

    contents = await file.read()

    image = Image.open(io.BytesIO(contents))
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    image_np = np.array(image)

    return predict_image(
        image_np=image_np,
        section=section,
        category=category,
        domain=domain,
        received_parameter=parameter
    )

# Replacement block for main.py, from fetch_top_atr_recommendations
# up to (but not including) @app.post("/predict").
# Uses the existing main.py imports, SQL_CONN_STR and handle_predict.


def get_zone_name_view(cursor):
    """Use a known application view only if it exposes the needed columns."""
    cursor.execute("""
        SELECT TABLE_NAME
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = 'dbo'
          AND TABLE_NAME IN (
              'View_TPM_Collection', 'View_TPM_Performance_Base'
          )
          AND COLUMN_NAME IN ('JSC_Code', 'Zone_Code', 'Zone_Name')
        GROUP BY TABLE_NAME
        HAVING COUNT(DISTINCT COLUMN_NAME) = 3
    """)
    available = {str(row[0]).lower() for row in cursor.fetchall()}

    # Fixed allowlist; no user-supplied identifiers enter the SQL.
    for view in ('View_TPM_Collection', 'View_TPM_Performance_Base'):
        if view.lower() in available:
            return 'dbo.' + view

    raise RuntimeError(
        'Zone name mapping unavailable: neither known view exposes '
        'JSC_Code, Zone_Code and Zone_Name.'
    )


def fetch_top_atr_recommendations(
    parameter_name,
    domain_name=None,
    jsc_name=None,
    audit_month=None,
    audit_cycle=None,
    zone_name=None,
):
    """Return up to three eligible historical audit photographs."""
    conditions = [
        "f.auditor_image_status IN ('Match', 'Yes', 'No')",
        'p.IsPredictionApplicable = 1',
        'f.predict_parameter IS NOT NULL',
        'LTRIM(RTRIM(p.Checklist_Name)) = ?',
        "NULLIF(LTRIM(RTRIM(f.Files_Path)), '') IS NOT NULL",
    ]
    parameters = [parameter_name.strip()]

    for column, value in (
        ('d.Domain_Name', domain_name),
        ('h.Audit_Month', audit_month),
        ('h.Audit_Cycle', audit_cycle),
    ):
        if value is not None and str(value).strip():
            conditions.append(f'LTRIM(RTRIM({column})) = ?')
            parameters.append(str(value).strip())

    # The application sometimes displays a name with its JSC code in brackets.
    if jsc_name and jsc_name.strip():
        name = jsc_name.strip()
        conditions.append("""(
            LTRIM(RTRIM(s.Name)) = ?
            OR CONCAT(LTRIM(RTRIM(s.Name)), ' (', s.JSC_Code, ')') = ?
            OR CONCAT(LTRIM(RTRIM(s.Name)), '(', s.JSC_Code, ')') = ?
        )""")
        parameters.extend([name, name, name])

    try:
        with pyodbc.connect(SQL_CONN_STR, timeout=10) as connection:
            cursor = connection.cursor()
            if zone_name and zone_name.strip():
                zone_view = get_zone_name_view(cursor)
                conditions.append(f"""EXISTS (
                    SELECT 1
                    FROM {zone_view} z
                    WHERE z.JSC_Code = h.JSC_Code
                      AND z.Zone_Code = h.Zone_Code
                      AND LTRIM(RTRIM(z.Zone_Name)) = ?
                )""")
                parameters.append(zone_name.strip())

            query = f"""
                SELECT TOP 3
                    'https://tecxpertstorageci1.blob.core.windows.net/audit-production/'
                        + f.Files_Path AS BlobURL,
                    p.Checklist_Name AS ParameterName,
                    d.Domain_Name AS DomainName,
                    s.Name AS JSCName,
                    h.Audit_Month AS AuditMonth,
                    h.Audit_Cycle AS AuditCycle
                FROM dbo.TSPL_TP_Audit_Files f
                INNER JOIN dbo.TSPL_TP_Audit_Data_Coll_Head h
                    ON f.Audit_Code = h.Code
                LEFT JOIN dbo.TSPL_TP_Parameter_Master p
                    ON h.Parameter_Code = p.Code
                LEFT JOIN dbo.TSPL_HK_SITE_MASTER s
                    ON h.JSC_Code = s.Code
                LEFT JOIN dbo.TSPL_TP_Domain_Master d
                    ON h.Domain_Code = d.Code
                WHERE {" AND ".join(conditions)}
                ORDER BY
                    TRY_CONVERT(date, h.Audit_Month) DESC,
                    TRY_CONVERT(int, h.Audit_Cycle) DESC,
                    h.Audit_Month DESC,
                    h.Audit_Cycle DESC,
                    s.Name,
                    p.Checklist_Name,
                    h.Audit_Date DESC,
                    f.Code DESC
            """
            cursor.execute(query, parameters)
            columns = [column[0] for column in cursor.description]
            recommendations = [dict(zip(columns, row)) for row in cursor.fetchall()]
            if zone_name and zone_name.strip():
                for item in recommendations:
                    item['ZoneName'] = zone_name.strip()
            return recommendations

    except pyodbc.Error as error:
        print('ATR query error:', repr(error))
        print('SQL target:', describe_sql_target())
        sqlstate = error.args[0] if error.args else 'n/a'
        raise RuntimeError(
            f'ATR recommendation query failed (SQLSTATE {sqlstate})'
        ) from error


@app.post('/recommendations/top-3')
async def recommend_top_three_atr_photos(
    file: UploadFile = File(...),
    section: str = Form(None),
    category: str = Form(None),
    domain: str = Form(None),
    jsc: str = Form(None),
    audit_month: str = Form(None),
    audit_cycle: str = Form(None),
    parameter: str = Form(None),
    zone: str = Form(None),
):
    """Use supplied parameter and location names to find reference photos."""
    parameter = (parameter or '').strip() or None
    jsc = (jsc or '').strip() or None
    domain = (domain or '').strip() or None
    zone = (zone or '').strip() or None
    audit_month = (audit_month or '').strip() or None
    audit_cycle = (audit_cycle or '').strip() or None

    try:
        prediction = await handle_predict(
            file=file,
            section=section,
            category=category,
            domain=domain,
            parameter=parameter,
        )
        predicted_parameter = prediction.get('predicted_parameter')
        applicable = prediction.get('prediction_applicable') is not False
        if not applicable:
            predicted_parameter = None

        recommendation_parameter = parameter or predicted_parameter
        top3 = prediction.get('predicted_parameters_top3') or []
        parameter_in_top3 = None
        if parameter and applicable:
            parameter_in_top3 = any(
                normalize_text(item.get('parameter')) == normalize_text(parameter)
                for item in top3
            )

        response = {
            'received_parameter': parameter,
            'predicted_parameter': predicted_parameter,
            'recommendation_parameter': recommendation_parameter,
            'parameter_in_top3': parameter_in_top3,
            'prediction_applicable': applicable,
            'domain_filter': domain,
            'jsc_filter': jsc,
            'zone_filter': zone,
            'audit_month_filter': audit_month,
            'audit_cycle_filter': audit_cycle,
            'prediction': prediction,
            'recommendation_count': 0,
            'recommendations': [],
        }
        if not applicable:
            response['message'] = 'Not applicable for prediction.'
            return response

        if not recommendation_parameter:
            raise HTTPException(
                status_code=422,
                detail='No parameter supplied or predicted for ATR matching.',
            )

        recommendations = await asyncio.to_thread(
            fetch_top_atr_recommendations,
            parameter_name=recommendation_parameter,
            domain_name=domain,
            jsc_name=jsc,
            audit_month=audit_month,
            audit_cycle=audit_cycle,
            zone_name=zone,
        )
        response['recommendation_count'] = len(recommendations)
        response['recommendations'] = recommendations
        response['message'] = (
            'Recommendations retrieved.' if recommendations
            else 'No eligible recommendations found.'
        )
        return response

    except HTTPException:
        raise
    except RuntimeError as error:
        traceback.print_exc()
        return JSONResponse(status_code=503, content={'detail': str(error)})
    except Exception:
        traceback.print_exc()
        return JSONResponse(
            status_code=503,
            content={'detail': 'Could not generate ATR recommendations.'},
        )




@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    section: str = Form(None),
    category: str = Form(None),
    domain: str = Form(None),
    parameter: str = Form(None)
):
    # Unhandled errors would reach the browser without CORS headers and look like
    # a network failure. Catching them here returns a readable JSON error instead,
    # and prints the full traceback in this console window.
    try:
        return await handle_predict(file, section, category, domain, parameter)
    except Exception as error:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(error).__name__}: {error}"}
        )

# -------- HEALTH CHECK --------
@app.get("/")
def home():
    return {
        "message": "YOLO Prediction API is running",
        "running_file": os.path.abspath(__file__),
        "features": ["positive_negative", "cors", "json_errors"]
    }
