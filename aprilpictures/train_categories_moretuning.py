"""
YOLO Classification Training — Folder-Aware
=============================================
Folder structure:
  D:/category_data_april/
    train/
      <Category>/
        <Parameter>/
          train/   <-- class folders here  (some params have annotated/ cropped/ siblings — skipped)
          val/
    val/
      <Category>/
        <Parameter>/
          <ClassName>/   <-- direct class folders (no train/val subfolder at param level in val)

Training is done per PARAMETER (one model per parameter).
Each parameter's dataset root must contain train/ and val/ with class subfolders.

For val split: since val lives at the top-level val/<Category>/<Parameter>/,
we build a temp dataset root pointing to both halves so YOLO sees:
  dataset/
    train/  -> D:/category_data_april/train/<Category>/<Parameter>/train/
    val/    -> D:/category_data_april/val/<Category>/<Parameter>/

Usage:
  python train_yolo.py
  python train_yolo.py --categories "Cleaning Materials" Drainage
  python train_yolo.py --excel_path "D:/my_other_excel.xlsx"
"""

import os
import sys
import argparse
import logging
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
TRAIN_BASE   = Path("D:/category_data_april/train")
VAL_BASE     = Path("D:/category_data_april/val")
EXCEL_PATH   = Path("D:/pictures_ai_sample2 - Copy/parameter_run_categorisation.xlsx")
MODELS_BASE  = Path("D:/top_accuracy_training/runs/classify")
BASE_MODEL   = "yolov8s-cls.pt"

# Subfolders inside a parameter that are NOT class folders
SKIP_DIRS = {"annotated", "cropped", "train", "val"}

TRAIN_CFG = dict(
    epochs   = 20,
    imgsz    = 416,
    batch    = 32,
    device   = "cpu",
    workers  = 4,
    cache    = True,
    degrees  = 2,
    translate= 0.05,
    scale    = 0.3,
    fliplr   = 0.5,
    mosaic   = 0.5,
    mixup    = 0.0,
    lr0      = 0.002,
    lrf      = 0.01,
    patience = 10,
    cos_lr   = True,
    amp      = False,
    exist_ok = True,
)

# ──────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training_run.log", encoding="utf-8"),
    ]
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def load_valid_parameters(excel_path: Path) -> list[str]:
    """Read Excel and return parameters where run == 'yes'."""
    df = pd.read_excel(excel_path)
    df.columns = df.columns.str.strip()
    mask = df["run"].astype(str).str.strip().str.lower() == "yes"
    params = df.loc[mask, "parameters"].str.strip().tolist()
    log.info(f"Parameters to train ({len(params)}): {params}")
    return params


def find_parameter_train_dir(category_dir: Path, parameter: str) -> Path | None:
    """
    Return the train-split folder for a parameter.
    Looks for:  <category_dir>/<parameter>/train/
    """
    param_dir = category_dir / parameter
    train_dir = param_dir / "train"
    if train_dir.is_dir():
        return train_dir
    # Some params store classes directly (no train/ subfolder)
    # Detect: immediate children that are NOT in SKIP_DIRS and ARE dirs
    class_dirs = [
        d for d in param_dir.iterdir()
        if d.is_dir() and d.name.lower() not in SKIP_DIRS
    ]
    if class_dirs:
        return param_dir   # classes are directly here
    return None


def find_parameter_val_dir(parameter: str) -> Path | None:
    """
    Return the val-split folder for a parameter.
    Checks val/<Category>/<parameter>/ across all categories.
    """
    for cat_dir in VAL_BASE.iterdir():
        if not cat_dir.is_dir():
            continue
        val_dir = cat_dir / parameter
        if val_dir.is_dir():
            return val_dir
    return None


def get_class_dirs(folder: Path) -> list[str]:
    """Return names of immediate subdirectories that look like class folders."""
    return [
        d.name for d in folder.iterdir()
        if d.is_dir() and d.name.lower() not in SKIP_DIRS
    ]


def build_dataset_config(train_dir: Path, val_dir: Path | None, parameter: str) -> dict | None:
    """
    YOLO classification can take a plain directory with train/ and val/ inside.
    We create a lightweight dict describing what we'll pass to model.train().

    Strategy:
      - If train_dir already IS a <param>/train/ folder and val_dir exists → perfect.
      - Return the parent of train_dir as dataset root so YOLO sees train/ and val/.
    """
    classes = get_class_dirs(train_dir)
    if not classes:
        log.warning(f"  No class folders found in {train_dir} — skipping.")
        return None

    log.info(f"  Classes ({len(classes)}): {classes}")

    # If train_dir is <param>/train/ → parent is the dataset root
    dataset_root = train_dir.parent if train_dir.name == "train" else train_dir.parent

    # Confirm val exists under the dataset root
    val_inside = dataset_root / "val"
    if not val_inside.is_dir() and val_dir:
        # val lives elsewhere; YOLO needs it at dataset_root/val
        # We rely on the caller passing val_dir as a symlink target or use data= directly
        pass

    return {
        "dataset_root": dataset_root,
        "train_dir":    train_dir,
        "val_dir":      val_dir or val_inside,
        "classes":      classes,
    }


def load_or_init_model(parameter: str) -> YOLO:
    """Load existing best.pt if available, else base model."""
    model_path = MODELS_BASE / f"{parameter}_model" / "weights" / "best.pt"
    if model_path.exists():
        log.info(f"  Loading existing model: {model_path}")
        return YOLO(str(model_path))
    log.info(f"  No saved model found — starting from {BASE_MODEL}")
    return YOLO(BASE_MODEL)


def train_parameter(parameter: str, category_dir: Path) -> bool:
    """Train one parameter model. Returns True on success."""
    log.info(f"\n{'='*60}")
    log.info(f"  PARAMETER: {parameter}  (category: {category_dir.name})")
    log.info(f"{'='*60}")

    train_dir = find_parameter_train_dir(category_dir, parameter)
    if not train_dir:
        log.warning(f"  train dir not found under {category_dir / parameter} — skipping.")
        return False

    val_dir = find_parameter_val_dir(parameter)
    if not val_dir:
        log.warning(f"  val dir not found for '{parameter}' — YOLO will auto-split from train.")

    cfg = build_dataset_config(train_dir, val_dir, parameter)
    if cfg is None:
        return False

    # YOLO classification: data= must point to a folder with train/ [and val/]
    # Use dataset_root which contains train/ subdir
    dataset_path = str(cfg["dataset_root"])

    model = load_or_init_model(parameter)

    try:
        model.train(
            data    = dataset_path,
            name    = f"{parameter}_model",
            project = str(MODELS_BASE),
            **TRAIN_CFG,
        )
        log.info(f"  ✓ Finished training: {parameter}")
        return True
    except Exception as e:
        log.error(f"  ✗ Training failed for '{parameter}': {e}")
        return False


# ──────────────────────────────────────────────
# DISCOVERY: find which category owns a parameter
# ──────────────────────────────────────────────

def build_parameter_map() -> dict[str, Path]:
    """
    Returns {parameter_name: category_dir} for every parameter
    found under TRAIN_BASE/<Category>/<Parameter>/.
    """
    mapping: dict[str, Path] = {}
    for cat_dir in TRAIN_BASE.iterdir():
        if not cat_dir.is_dir():
            continue
        for param_dir in cat_dir.iterdir():
            if param_dir.is_dir():
                mapping[param_dir.name] = cat_dir
    return mapping


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO classifiers per parameter.")
    parser.add_argument("--excel_path", type=str, default=str(EXCEL_PATH),
                        help="Path to Excel with run/parameters columns.")
    parser.add_argument("--categories", nargs="*", default=None,
                        help="Limit training to specific categories (optional).")
    parser.add_argument("--parameters", nargs="*", default=None,
                        help="Limit training to specific parameters (optional).")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load Excel filter list
    valid_parameters = load_valid_parameters(Path(args.excel_path))

    # Apply CLI overrides
    if args.parameters:
        valid_parameters = [p for p in valid_parameters if p in args.parameters]
        log.info(f"CLI filter applied — parameters: {valid_parameters}")

    # Build full map of what exists on disk
    param_map = build_parameter_map()

    results = {"ok": [], "skipped": [], "failed": []}

    for parameter in valid_parameters:

        if parameter not in param_map:
            log.warning(f"Parameter '{parameter}' not found on disk — skipping.")
            results["skipped"].append(parameter)
            continue

        category_dir = param_map[parameter]

        # Optional category filter
        if args.categories and category_dir.name not in args.categories:
            log.info(f"Skipping '{parameter}' (category '{category_dir.name}' not in filter).")
            results["skipped"].append(parameter)
            continue

        success = train_parameter(parameter, category_dir)
        (results["ok"] if success else results["failed"]).append(parameter)

    # Summary
    log.info("\n" + "="*60)
    log.info(f"DONE  ✓ {len(results['ok'])} trained  "
             f"✗ {len(results['failed'])} failed  "
             f"- {len(results['skipped'])} skipped")
    if results["failed"]:
        log.info(f"Failed: {results['failed']}")
    if results["skipped"]:
        log.info(f"Skipped: {results['skipped']}")


if __name__ == "__main__":
    main()