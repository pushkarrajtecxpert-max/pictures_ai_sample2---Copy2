"""
Runs the parameter detection (YOLO segmentation) + rating classification
(ResNet50, one model per parameter) pipeline over an image tree organized
as:

    BASE_IMAGE_FOLDER/
        <Parameter>/
            <Rating>/
                image1.jpg
                image2.jpg
                ...

(This is the layout produced by the "organize images into Parameter/Rating
folders from CSV" script.)

The Parameter and Rating folder names are treated as GROUND TRUTH labels.
For every image, the model predicts blind (folder structure is not fed
into the model), and the result is compared against the ground truth
implied by the image's path.

Output: one CSV row per image with prediction + ground truth + match
flags, plus a printed accuracy summary at the end.

ranking_score = parameter_confidence * rating_confidence
"""

import asyncio
import io
import os
import re
import traceback
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps
from torchvision import models, transforms
from ultralytics import YOLO

# ============================================================
# CONFIGURATION
# ============================================================

SEGMENTATION_MODEL_PATH = (
    "D:/top_accuracy_training_segmentation/runs/segment/all_parameter_new/weights/seg-best.pt"
)

# Root directory containing one subfolder per parameter, each with a ResNet .pth checkpoint.
RESNET_ROOT = r"D:\Sachin\Sep-2026_Resnet"

# Root of the Parameter/Rating organized image tree (ground truth folders)
BASE_IMAGE_FOLDER = r"D:\september pictures\dataset_export (2)"

OUTPUT_CSV = r"D:\pictures_ai_sample2 - Copy\Model Output\prediction_22_10.csv"

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SQL_CONN_STR = os.getenv("TPM_SQL_CONN_STR", "")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================
# OBJECT -> PARAMETER MAPPING (from segmentation classes to rating parameters)
# ============================================================

OBJECT_TO_PARAMETERS = {
    "Bin": [("Bin", "Cleanliness & Hygiene", 1.0)],
    "Bleaching Powder": [("Bleaching Powder", "Material", 1.0)],
    "Board": [("JSC Name & Code Plate / Board", "Compliance & Governance", 1.0)],
    "Broom": [("Broom", "Material", 1.0)],
    "Bulb": [("Light Fixture", "Electricity", 1.0)],
    "Door": [
        ("Door (Cleaning)", "Cleanliness & Hygiene", 1.0),
        ("WC Condition", "Civil Repair & Maintenance", 1.0),
    ],
    "Door Bolt": [("Bolting", "WC Doors, Gates & Bolting", 1.0)],
    "Door Handle": [("Door & Door Lock", "WC Doors, Gates & Bolting", 1.0)],
    "Door Lock": [("Door & Door Lock", "WC Doors, Gates & Bolting", 1.0)],
    "Drainage chamber": [
        ("Drainage (Chamber)", "Disposal - Drainage & Chambers", 1.0),
        ("Manhole Cover & Chamber", "Disposal - Drainage & Chambers", 1.0),
    ],
    "Duster": [("Duster", "Material", 1.0)],
    "Electric Panel": [
        ("Electric Panel", "Electricity", 1.0),
        ("Power supply", "Electricity", 1.0),
    ],
    "ElectricityMeter": [("Power supply", "Electricity", 1.0)],
    "Entrance Gate": [("Entrance Gate", "WC Doors, Gates & Bolting", 1.0)],
    "Fan": [
        ("Fan", "Electricity", 1.0),
        ("Ventilation", "Adequate Ventilation Facility", 1.0),
    ],
    "Floor": [
        ("Floor (Cleaning)", "Cleanliness & Hygiene", 1.0),
        ("Floor Marble/Tiles", "Civil Repair & Maintenance", 1.0),
        ("Drainage (Slope)", "Disposal - Drainage & Chambers", 1.0),
    ],
    "Mirror": [
        ("Mirror", "Civil Repair & Maintenance", 1.0),
        ("Mirror Cleanliness", "Cleanliness & Hygiene", 1.0),
    ],
    "Pipe": [
        ("Drainage (Pipe)", "Disposal - Drainage & Chambers", 1.0),
        ("Rain Water Pipe", "Water Supply & Arrangements", 1.0),
        ("Wiring & Piping", "Electricity", 1.0),
    ],
    "Pump & Moter": [("Pump & Moter", "Electricity", 1.0)],
    "Signage Visibility": [("Signage Visibility", "Core Operational Standards", 1.0)],
    "Switches and Board": [
        ("Switches and Board", "Electricity", 1.0),
        ("Power supply", "Electricity", 1.0),
    ],
    "Tap": [
        ("Tap", "Water Supply & Arrangements", 1.0),
        ("Water Supply", "Water Supply & Arrangements", 1.0),
    ],
    "Toilet Brush": [("Toilet Cleaner (Harpic)", "Material", 1.0)],
    "Tube Light": [("Light Fixture", "Electricity", 1.0)],
    "Urinal": [
        ("Urinal Cleanliness", "Cleanliness & Hygiene", 1.0),
        ("Urinal Condition", "Civil Repair & Maintenance", 1.0),
    ],
    "WC Cleanliness": [
        ("WC Cleanliness", "Cleanliness & Hygiene", 1.0),
        ("WC Condition", "Civil Repair & Maintenance", 1.0),
    ],
    "Wall": [
        ("Wall Finish (Plaster/Other)", "Civil Repair & Maintenance", 1.0),
        ("Paint ( wall,door, window etc.)", "Civil Repair & Maintenance", 1.0),
    ],
    "Wall Tile": [
        ("Wall (Tile Cleaning)", "Cleanliness & Hygiene", 1.0),
        ("Wall Tiles", "Civil Repair & Maintenance", 1.0),
    ],
    "Wash Basin": [
        ("Wash Basin", "Cleanliness & Hygiene", 1.0),
        ("Wash Basin", "Civil Repair & Maintenance", 1.0),
        ("Handwash", "Material", 1.0),
    ],
    "Water Supply": [
        ("Water Supply", "Water Supply & Arrangements", 1.0),
        ("Water Meter", "Water Supply & Arrangements", 1.0),
    ],
    "Water Tank Connection": [("Water Tank Connection", "Water Supply & Arrangements", 1.0)],
    "Wiper": [("Wiper", "Material", 1.0)],
}


def normalize_text(s):
    if not s:
        return ""
    s = str(s).strip().lower()
    s = s.replace("&", "and")
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    return " ".join(s.split())


# ============================================================
# LOAD SEGMENTATION MODEL (parameter detection)
# ============================================================

print("Loading segmentation model:", SEGMENTATION_MODEL_PATH)
segmentation_model = YOLO(SEGMENTATION_MODEL_PATH)


def run_segmentation(image_np, conf=0.25, imgsz=640):
    results = segmentation_model.predict(source=image_np, conf=conf, imgsz=imgsz, verbose=False)
    if not results:
        return []
    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    names = segmentation_model.names
    preds = []
    for box in r.boxes:
        cls_id = int(box.cls.item())
        conf_val = float(box.conf.item())
        cls_name = names[cls_id]
        preds.append((cls_name, conf_val))
    return sorted(preds, key=lambda x: x[1], reverse=True)


def map_to_parameter(object_preds, domain=None):
    if not object_preds:
        return None, None

    domain_norm = normalize_text(domain) if domain else ""
    all_candidates = []
    for obj_name, obj_conf in object_preds:
        candidates = OBJECT_TO_PARAMETERS.get(obj_name, [])
        for param, param_domain, prior in candidates:
            all_candidates.append(
                {
                    "parameter": param,
                    "domain": param_domain,
                    "score": float(obj_conf) * float(prior),
                }
            )

    if not all_candidates:
        return None, None

    if domain_norm:
        domain_candidates = [c for c in all_candidates if normalize_text(c["domain"]) == domain_norm]
        if not domain_candidates:
            return None, None
        all_candidates = domain_candidates

    best_by_parameter = {}
    for c in all_candidates:
        param = c["parameter"]
        if param not in best_by_parameter or c["score"] > best_by_parameter[param]["score"]:
            best_by_parameter[param] = c

    final_candidates = sorted(best_by_parameter.values(), key=lambda x: x["score"], reverse=True)
    best = final_candidates[0]
    return best["parameter"], best["score"]


# ============================================================
# LOAD RESNET50 RATING MODELS (one per parameter, lazy + cached)
# ============================================================
def _norm(name):
    """Normalize parameter names and strip model/split folder suffixes."""
    s = re.sub(r"_(model|split)$", "", str(name).strip(), flags=re.IGNORECASE)
    s = re.sub(r"[^a-z0-9]", "", s.lower())
    return s[:-1] if s.endswith("s") else s


def discover_resnet_models(resnet_root):
    """Index ResNet checkpoints by parameter folder, preferring *_model folders."""
    if not os.path.isdir(resnet_root):
        print(f"ResNet root not found: {resnet_root}")
        return {}

    candidates = {}
    for root, dirs, files in os.walk(resnet_root):
        checkpoints = sorted(
            filename for filename in files
            if filename.lower().endswith(".pth")
        )
        if not checkpoints:
            continue

        relative_dir = os.path.relpath(root, resnet_root)
        parameter_folder = relative_dir.split(os.sep, 1)[0]
        if parameter_folder == ".":
            continue

        key = _norm(parameter_folder)
        if not key:
            continue

        suffix = os.path.splitext(parameter_folder)[0].lower()
        if suffix.endswith("_model"):
            priority = 0
        elif suffix.endswith("_split"):
            priority = 1
        else:
            priority = 2

        checkpoint = min(
            checkpoints,
            key=lambda filename: ("best" not in filename.lower(), filename.lower())
        )
        candidates.setdefault(key, []).append(
            (priority, parameter_folder, os.path.join(root, checkpoint))
        )

    model_paths = {}
    for key, entries in candidates.items():
        entries.sort(key=lambda entry: (entry[0], entry[1].lower(), entry[2].lower()))
        if len(entries) > 1:
            print(
                f"Multiple ResNet checkpoints match '{entries[0][1]}'; "
                f"using {entries[0][2]}"
            )
        _, folder, checkpoint_path = entries[0]
        model_paths[key] = (folder, checkpoint_path)

    print(f"Discovered ResNet rating models for {len(model_paths)} parameters under {resnet_root}:")
    print("  " + ", ".join(folder for folder, _ in model_paths.values()))
    return model_paths


resnet_model_paths = discover_resnet_models(RESNET_ROOT)
resnet_models = {}  # cache: normalised parameter name -> model entry or None


def get_rating_model(parameter_name):
    """Lazily load and cache the ResNet50 rating model for a given parameter."""
    if not parameter_name:
        return None

    key = _norm(parameter_name)
    if key in resnet_models:
        return resnet_models[key]

    found = resnet_model_paths.get(key)
    if not found:
        return None
    folder, model_path = found

    try:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}

        num_classes = int(state["fc.weight"].shape[0])
        class_names = ckpt.get("class_names") if isinstance(ckpt, dict) else None
        if not class_names or len(class_names) != num_classes:
            class_names = [f"class_{i}" for i in range(num_classes)]
            print(f"WARNING: {folder} has no class_names; labels will be class_0, class_1, ...")
        image_size = int(ckpt.get("image_size", 224)) if isinstance(ckpt, dict) else 224

        model = models.resnet50(weights=None, num_classes=num_classes)
        model.load_state_dict(state)
        model = model.to(DEVICE).eval()
    except Exception as e:
        print(f"Could not load rating model '{folder}' ({model_path}): {e}")
        resnet_models[key] = None
        return None

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    entry = {"model": model, "class_names": [str(c) for c in class_names], "transform": transform}
    resnet_models[key] = entry
    return entry

def predict_rating(image_pil, parameter_name):
    """Run the matching ResNet50 rating model on the full image."""
    entry = get_rating_model(parameter_name)
    if entry is None:
        return None, None

    image_tensor = entry["transform"](image_pil).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = entry["model"](image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, dim=1)

    predicted_index = predicted.item()
    predicted_class = entry["class_names"][predicted_index]
    confidence_value = float(confidence.item())

    return predicted_class, confidence_value


def predict_image(image_pil, image_np, domain=None):
    """Blind prediction: no ground truth is used as input anywhere here."""
    object_preds = run_segmentation(image_np)
    parameter, param_conf = map_to_parameter(object_preds, domain=domain)
    rating, rating_conf = predict_rating(image_pil, parameter)

    if param_conf is not None and rating_conf is not None:
        ranking_score = param_conf * rating_conf
    else:
        ranking_score = None

    return parameter, param_conf, rating, rating_conf, ranking_score


async def handle_predict(
    file: UploadFile,
    section=None,
    category=None,
    domain=None,
    parameter=None,
):
    """Run YOLO parameter detection followed by the matching ResNet rating model."""
    applicability = get_parameter_prediction_applicability(parameter)
    if applicability is False:
        return not_applicable_response(section, category, domain, parameter)

    contents = await file.read()
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(contents))).convert("RGB")
    image_np = np.array(image)
    predicted_parameter, param_conf, rating, rating_conf, ranking_score = predict_image(
        image,
        image_np,
        domain=domain,
    )

    top3 = []
    if predicted_parameter is not None:
        top3.append({
            "parameter": predicted_parameter,
            "confidence": round(param_conf, 4) if param_conf is not None else None,
            "rating": rating,
            "rating_confidence": round(rating_conf, 4) if rating_conf is not None else None,
            "ranking_score": round(ranking_score, 4) if ranking_score is not None else None,
        })

    top = top3[0] if top3 else {}
    return {
        "received_section": section,
        "received_category": category,
        "received_domain": domain,
        "received_parameter": parameter,
        "prediction_applicable": True,
        "message": "Prediction completed.",
        "predicted_parameter": top.get("parameter"),
        "parameter_confidence": top.get("confidence"),
        "predicted_parameters_top3": top3,
        "predicted_rating": top.get("rating"),
        "predicted_rating_type": None,
        "rating_confidence": top.get("rating_confidence"),
        "predicted_ranking_score": top.get("ranking_score"),
    }


def describe_sql_target():
    parts = {}
    for item in SQL_CONN_STR.split(";"):
        if "=" in item:
            key, value = item.split("=", 1)
            parts[key.strip().lower()] = value.strip()
    source = "TPM_SQL_CONN_STR environment variable" if SQL_CONN_STR else "not configured"
    return (
        f"driver={parts.get('driver')} server={parts.get('server')} "
        f"database={parts.get('database') or parts.get('initial catalog')} "
        f"(from {source})"
    )


def _get_pyodbc():
    try:
        import pyodbc
    except ImportError as error:
        raise RuntimeError(
            "pyodbc is required for database-backed prediction and recommendations."
        ) from error
    return pyodbc


def get_parameter_prediction_applicability(parameter):
    if not parameter or not str(parameter).strip():
        return None
    if not SQL_CONN_STR:
        print("TPM_SQL_CONN_STR is not configured; skipping prediction applicability check.")
        return None

    query = """
        SELECT TOP 1 IsPredictionApplicable
        FROM dbo.TSPL_TP_Parameter_Master
        WHERE Status = ?
          AND LTRIM(RTRIM(Checklist_Name)) = LTRIM(RTRIM(?))
    """
    try:
        pyodbc = _get_pyodbc()
        with pyodbc.connect(SQL_CONN_STR, timeout=10) as connection:
            cursor = connection.cursor()
            cursor.execute(query, ("Active", parameter))
            row = cursor.fetchone()
        if row is None:
            print(f"Active parameter not found in database: {parameter}")
            return None
        return bool(row[0])
    except Exception as error:
        print(f"Database applicability check failed for '{parameter}': {error}")
        return None


def not_applicable_response(section, category, domain, received_parameter):
    return {
        "received_section": section,
        "received_category": category,
        "received_domain": domain,
        "received_parameter": received_parameter,
        "prediction_applicable": False,
        "message": "Not applicable for prediction.",
        "predicted_parameter": "Not applicable for prediction",
        "parameter_confidence": None,
        "predicted_parameters_top3": [],
        "predicted_rating": None,
        "predicted_rating_type": None,
        "rating_confidence": None,
        "predicted_ranking_score": None,
    }


def get_zone_name_view(cursor):
    """Select an allowlisted database view that contains the required zone fields."""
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
    for view in ("View_TPM_Collection", "View_TPM_Performance_Base"):
        if view.lower() in available:
            return "dbo." + view
    raise RuntimeError(
        "Zone name mapping unavailable: neither known view exposes "
        "JSC_Code, Zone_Code and Zone_Name."
    )


def fetch_top_atr_recommendations(
    parameter_name,
    domain_name=None,
    jsc_name=None,
    audit_month=None,
    audit_cycle=None,
    zone_name=None,
):
    """Fetch up to three eligible historical audit photographs from SQL Server."""
    if not SQL_CONN_STR:
        raise RuntimeError("TPM_SQL_CONN_STR environment variable is not configured.")

    pyodbc = _get_pyodbc()
    conditions = [
        "f.auditor_image_status IN ('Match', 'Yes', 'No')",
        "p.IsPredictionApplicable = 1",
        "f.predict_parameter IS NOT NULL",
        "LTRIM(RTRIM(p.Checklist_Name)) = ?",
        "NULLIF(LTRIM(RTRIM(f.Files_Path)), '') IS NOT NULL",
    ]
    parameters = [parameter_name.strip()]

    for column, value in (
        ("d.Domain_Name", domain_name),
        ("h.Audit_Month", audit_month),
        ("h.Audit_Cycle", audit_cycle),
    ):
        if value is not None and str(value).strip():
            conditions.append(f"LTRIM(RTRIM({column})) = ?")
            parameters.append(str(value).strip())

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
                    item["ZoneName"] = zone_name.strip()
            return recommendations
    except pyodbc.Error as error:
        print("ATR query error:", repr(error))
        print("SQL target:", describe_sql_target())
        sqlstate = error.args[0] if error.args else "n/a"
        raise RuntimeError(
            f"ATR recommendation query failed (SQLSTATE {sqlstate})"
        ) from error


@app.post("/recommendations/top-3")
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
    """Predict from the uploaded image, then find up to three matching audit photos."""
    parameter = (parameter or "").strip() or None
    jsc = (jsc or "").strip() or None
    domain = (domain or "").strip() or None
    zone = (zone or "").strip() or None
    audit_month = (audit_month or "").strip() or None
    audit_cycle = (audit_cycle or "").strip() or None

    try:
        prediction = await handle_predict(
            file=file,
            section=section,
            category=category,
            domain=domain,
            parameter=parameter,
        )
        predicted_parameter = prediction.get("predicted_parameter")
        applicable = prediction.get("prediction_applicable") is not False
        if not applicable:
            predicted_parameter = None

        recommendation_parameter = parameter or predicted_parameter
        top3 = prediction.get("predicted_parameters_top3") or []
        parameter_in_top3 = None
        if parameter and applicable:
            parameter_in_top3 = any(
                normalize_text(item.get("parameter")) == normalize_text(parameter)
                for item in top3
            )

        response = {
            "received_parameter": parameter,
            "predicted_parameter": predicted_parameter,
            "recommendation_parameter": recommendation_parameter,
            "parameter_in_top3": parameter_in_top3,
            "prediction_applicable": applicable,
            "domain_filter": domain,
            "jsc_filter": jsc,
            "zone_filter": zone,
            "audit_month_filter": audit_month,
            "audit_cycle_filter": audit_cycle,
            "prediction": prediction,
            "recommendation_count": 0,
            "recommendations": [],
        }
        if not applicable:
            response["message"] = "Not applicable for prediction."
            return response
        if not recommendation_parameter:
            raise HTTPException(
                status_code=422,
                detail="No parameter supplied or predicted for ATR matching.",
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
        response["recommendation_count"] = len(recommendations)
        response["recommendations"] = recommendations
        response["message"] = (
            "Recommendations retrieved."
            if recommendations
            else "No eligible recommendations found."
        )
        return response
    except HTTPException:
        raise
    except RuntimeError as error:
        traceback.print_exc()
        return JSONResponse(status_code=503, content={"detail": str(error)})
    except Exception:
        traceback.print_exc()
        return JSONResponse(
            status_code=503,
            content={"detail": "Could not generate ATR recommendations."},
        )


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    section: str = Form(None),
    category: str = Form(None),
    domain: str = Form(None),
    parameter: str = Form(None),
):
    try:
        return await handle_predict(file, section, category, domain, parameter)
    except Exception as error:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(error).__name__}: {error}"},
        )


@app.get("/")
def home():
    return {
        "message": "YOLO + ResNet prediction and ATR recommendation API is running",
        "running_file": os.path.abspath(__file__),
    }


# ============================================================
# WALK THE Parameter/Rating IMAGE TREE, COLLECTING GROUND TRUTH
# ============================================================

def collect_images_with_ground_truth(base_folder):
    """
    Walks base_folder recursively. Expects images to sit two levels deep:
        base_folder/<Parameter>/<Rating>/<image>
    Any image not exactly two levels deep is skipped with a warning
    (ground truth would be ambiguous).
    """
    items = []
    skipped = 0

    for root, dirs, files in os.walk(base_folder):
        image_files = [f for f in files if f.lower().endswith(SUPPORTED_EXTS)]
        if not image_files:
            continue

        rel_path = os.path.relpath(root, base_folder)
        parts = [] if rel_path == "." else rel_path.split(os.sep)

        if len(parts) != 2:
            skipped += len(image_files)
            continue

        gt_parameter, gt_rating = parts
        for f in image_files:
            items.append(
                {
                    "full_path": os.path.join(root, f),
                    "relative_path": os.path.join(rel_path, f),
                    "file_name": f,
                    "gt_parameter": gt_parameter,
                    "gt_rating": gt_rating,
                }
            )

    if skipped:
        print(f"WARNING: skipped {skipped} image(s) not exactly 2 folders deep (ambiguous ground truth)")

    print(f"Found {len(items)} image(s) with ground truth labels under {base_folder}")
    return items


# ============================================================
# MAIN LOOP -> CSV + ACCURACY SUMMARY
# ============================================================

def main():
    items = collect_images_with_ground_truth(BASE_IMAGE_FOLDER)

    results = []
    for idx, item in enumerate(items, start=1):
        try:
            image_pil = Image.open(item["full_path"]).convert("RGB")
            image_np = np.array(image_pil)

            parameter, param_conf, rating, rating_conf, ranking_score = predict_image(
                image_pil, image_np
            )

            parameter_match = _norm(parameter or "") == _norm(item["gt_parameter"])
            rating_match = normalize_text(rating) == normalize_text(item["gt_rating"])

            results.append(
                {
                    "Image": item["relative_path"],
                    "GT_Parameter": item["gt_parameter"],
                    "GT_Rating": item["gt_rating"],
                    "Predicted_Parameter": parameter,
                    "Parameter_Confidence": param_conf,
                    "Parameter_Match": parameter_match,
                    "Predicted_Rating": rating,
                    "Rating_Confidence": rating_conf,
                    "Rating_Match": rating_match,
                    "Ranking_Score": ranking_score,
                }
            )
            print(
                f"[{idx}/{len(items)}]",
                item["relative_path"],
                "-> pred:",
                parameter,
                rating,
                "| gt:",
                item["gt_parameter"],
                item["gt_rating"],
                "| match:",
                parameter_match,
                rating_match,
            )

        except Exception as e:
            results.append(
                {
                    "Image": item["relative_path"],
                    "GT_Parameter": item["gt_parameter"],
                    "GT_Rating": item["gt_rating"],
                    "Predicted_Parameter": "",
                    "Parameter_Confidence": "",
                    "Parameter_Match": False,
                    "Predicted_Rating": "",
                    "Rating_Confidence": "",
                    "Rating_Match": False,
                    "Ranking_Score": "",
                    "Error": str(e),
                }
            )
            print(item["relative_path"], "ERROR:", e)

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    total = len(df)
    param_acc = df["Parameter_Match"].mean() if total else 0
    rating_acc = df["Rating_Match"].mean() if total else 0
    both_acc = (df["Parameter_Match"] & df["Rating_Match"]).mean() if total else 0

    print()
    print("CSV saved to:", OUTPUT_CSV)
    print("Total images evaluated:", total)
    print(f"Parameter accuracy: {param_acc:.2%}")
    print(f"Rating accuracy (overall): {rating_acc:.2%}")
    print(f"Both parameter AND rating correct: {both_acc:.2%}")


if __name__ == "__main__":
    main()