"""
Auto-Annotation Script — Picture Boundary as Detection Box
===========================================================
Each image gets ONE bounding box = the full image boundary (YOLO format).
Works with your existing folder structure from the classification setup.

Folder structure expected:
    base_path/
        parameter_name/
            train/   *.jpg / *.png
            val/     *.jpg / *.png

After running, each parameter folder will have:
    parameter_name/
        images/train/   (copied images)
        images/val/     (copied images)
        labels/train/   (*.txt YOLO label files)
        labels/val/     (*.txt YOLO label files)
        data.yaml
"""

import os
import shutil
import yaml
from pathlib import Path
from PIL import Image
import pandas as pd

# ─────────────────────────────────────────────
# CONFIG — edit these paths
# ─────────────────────────────────────────────
BASE_PATH   = "D:/aprilarrangedimages/train"
EXCEL_PATH  = "D:/pictures_ai_sample2 - Copy/aprilpictures/parameter_run.xlsx"
OUTPUT_BASE = "D:/detection_dataset"   # where annotated datasets will be saved

# If True  → full image boundary becomes the box (class = folder/parameter name)
# If False → you can add custom logic below (e.g., center-crop box)
USE_FULL_IMAGE_AS_BOX = True

# Train/Val split ratio (only used if no val/ folder exists yet)
VAL_SPLIT = 0.2

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
# ─────────────────────────────────────────────


def get_yolo_full_image_label(class_id: int) -> str:
    """Returns YOLO label for full-image bounding box: cx cy w h all = 0.5 1.0"""
    return f"{class_id} 0.500000 0.500000 1.000000 1.000000\n"


def get_image_files(folder: Path) -> list[Path]:
    return [f for f in sorted(folder.iterdir())
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]


def copy_and_label(src_images: list[Path],
                   dst_img_dir: Path,
                   dst_lbl_dir: Path,
                   class_id: int,
                   label_mode: str = "full"):
    """Copy images and write matching YOLO label files."""
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    for img_path in src_images:
        # Copy image
        dst_img = dst_img_dir / img_path.name
        shutil.copy2(img_path, dst_img)

        # Write label
        dst_lbl = dst_lbl_dir / (img_path.stem + ".txt")
        with open(dst_lbl, "w") as f:
            if label_mode == "full":
                f.write(get_yolo_full_image_label(class_id))
            elif label_mode == "center_half":
                # Box = centre 50% of image
                f.write(f"{class_id} 0.500000 0.500000 0.500000 0.500000\n")
            # Add more modes here if needed

    print(f"    ✓ {len(src_images)} images → {dst_img_dir.name}/")


def write_data_yaml(yaml_path: Path,
                    dataset_root: Path,
                    class_names: list[str]):
    data = {
        "path": str(dataset_root),
        "train": "images/train",
        "val": "images/val",
        "nc": len(class_names),
        "names": class_names,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    print(f"    ✓ data.yaml written → {yaml_path}")


def split_train_val(all_images: list[Path], val_ratio: float):
    """Split image list into train/val."""
    import random
    random.seed(42)
    shuffled = all_images[:]
    random.shuffle(shuffled)
    split = max(1, int(len(shuffled) * val_ratio))
    return shuffled[split:], shuffled[:split]   # train, val


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    # Load Excel to get parameters
    df = pd.read_excel(EXCEL_PATH)
    valid_parameters = df[df["run"].str.lower() == "yes"]["parameters"].tolist()
    print(f"\nParameters to annotate: {valid_parameters}\n{'─'*50}")

    output_base = Path(OUTPUT_BASE)
    output_base.mkdir(parents=True, exist_ok=True)

    for param in valid_parameters:
        src_param = Path(BASE_PATH) / param
        if not src_param.is_dir():
            print(f"⚠  Skipping '{param}' — folder not found: {src_param}")
            continue

        print(f"\n📁 Processing: {param}")
        dst_param = output_base / param
        class_id = 0   # each parameter is its own dataset → always class 0
        class_name = param

        # Detect if train/val sub-folders already exist
        src_train = src_param / "train"
        src_val   = src_param / "val"

        if src_train.is_dir():
            train_imgs = get_image_files(src_train)
            val_imgs   = get_image_files(src_val) if src_val.is_dir() else []

            if not val_imgs:
                print("    ℹ  No val/ folder found — splitting from train")
                train_imgs, val_imgs = split_train_val(train_imgs, VAL_SPLIT)
        else:
            # Flat folder — split everything inside
            all_imgs = get_image_files(src_param)
            if not all_imgs:
                print(f"    ⚠  No images found in {src_param}")
                continue
            print(f"    ℹ  Flat folder detected — splitting {len(all_imgs)} images")
            train_imgs, val_imgs = split_train_val(all_imgs, VAL_SPLIT)

        print(f"    Train: {len(train_imgs)} images | Val: {len(val_imgs)} images")

        label_mode = "full" if USE_FULL_IMAGE_AS_BOX else "center_half"

        copy_and_label(train_imgs,
                       dst_param / "images" / "train",
                       dst_param / "labels" / "train",
                       class_id, label_mode)

        copy_and_label(val_imgs,
                       dst_param / "images" / "val",
                       dst_param / "labels" / "val",
                       class_id, label_mode)

        write_data_yaml(dst_param / "data.yaml", dst_param, [class_name])

    print(f"\n{'─'*50}")
    print(f"✅ All done! Annotated datasets saved to: {OUTPUT_BASE}")
    print("\nNext step — update your training script:")
    print(f'  data="{OUTPUT_BASE}/<parameter>/data.yaml"')


if __name__ == "__main__":
    main()
