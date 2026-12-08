import os
import re
import random
import shutil
import pandas as pd
import torch
from torchvision import datasets, models, transforms
from torch import nn, optim
from torch.utils.data import DataLoader
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ============================================================
# CONFIGURATION
# ============================================================
csv_path = r"D:\SeptemberPictures\parameter_run_resnet.csv"   # <-- adjust to wherever this csv actually lives
base_dataset_path = r"D:\SeptemberPictures\sorted_by_parameter_rating_domain"
checkpoint_root = r"D:\SeptemberPictures\resnet50_model"

IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 25
LEARNING_RATE = 0.0001
NUM_WORKERS = 0

AUTO_SPLIT = True          # create a "<folder>_split/train|val" when one doesn't exist yet
VAL_FRACTION = 0.2
SPLIT_SEED = 42
IGNORED_SUBFOLDERS = {"annotated", "cropped"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("====================================")
print("Device:", device)
print("====================================")

# ============================================================
# LOAD PARAMETER LIST FROM CSV
# ============================================================
df = pd.read_csv(csv_path)
valid_parameters = df[df["run"].astype(str).str.strip().str.lower() == "yes"]["parameters"].tolist()
print("Parameters to train:", valid_parameters)


# ============================================================
# NAME NORMALIZATION / FOLDER RESOLUTION
# ============================================================
def _normalize(name):
    name = name.lower()
    name = name.replace("&", "and")
    name = re.sub(r"[_\-]+", " ", name)
    name = re.sub(r"[^\w\s]", "", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def find_split_dir(base_path, parameter):
    """Find an existing split folder by exact or normalized parameter name."""
    if not os.path.isdir(base_path):
        return None

    target_norm = _normalize(parameter)
    matches = []
    for current_dir, subdirs, _ in os.walk(base_path):
        for name in subdirs:
            if name.endswith("_split") and _normalize(name[:-len("_split")]) == target_norm:
                matches.append(os.path.join(current_dir, name))
        subdirs[:] = [name for name in subdirs if not name.endswith("_split")]

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print(f"  multiple split folders match '{parameter}': {matches}")
    return None


def find_base_dir(base_path, parameter):
    """Find a raw parameter folder by exact or normalized name at any depth."""
    if not os.path.isdir(base_path):
        return None

    target_norm = _normalize(parameter)
    matches = []
    for current_dir, subdirs, _ in os.walk(base_path):
        for name in subdirs:
            if not name.endswith("_split") and _normalize(name) == target_norm:
                matches.append(os.path.join(current_dir, name))
        subdirs[:] = [
            name for name in subdirs
            if not name.endswith("_split") and name.lower() not in IGNORED_SUBFOLDERS
        ]

    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        print(f"  multiple raw folders match '{parameter}': {matches}")
    return None


# ============================================================
# AUTO-SPLIT: build "<raw_folder>_split/train|val/<class>" from a flat
# "<raw_folder>/<class>/*.jpg" layout, stratified per class (80/20 default).
# Copies files -- never touches/deletes your original raw folder.
# ============================================================
def create_split_folder(raw_dir, split_dir, val_fraction=VAL_FRACTION, seed=SPLIT_SEED):
    class_names = [d for d in os.listdir(raw_dir)
                   if os.path.isdir(os.path.join(raw_dir, d)) and d.lower() not in IGNORED_SUBFOLDERS]
    if not class_names:
        print(f"  cannot auto-split '{raw_dir}': no class subfolders found")
        return None

    train_dir = os.path.join(split_dir, "train")
    val_dir = os.path.join(split_dir, "val")

    rng = random.Random(seed)
    total_train, total_val = 0, 0

    for class_name in class_names:
        class_src = os.path.join(raw_dir, class_name)
        files = [f for f in os.listdir(class_src)
                 if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
        if not files:
            continue

        files = files[:]
        rng.shuffle(files)
        n_val = max(1, int(len(files) * val_fraction)) if len(files) > 1 else 0
        val_files = files[:n_val]
        train_files = files[n_val:]

        train_class_dir = os.path.join(train_dir, class_name)
        val_class_dir = os.path.join(val_dir, class_name)
        os.makedirs(train_class_dir, exist_ok=True)
        os.makedirs(val_class_dir, exist_ok=True)

        for f in train_files:
            shutil.copy2(os.path.join(class_src, f), os.path.join(train_class_dir, f))
        for f in val_files:
            shutil.copy2(os.path.join(class_src, f), os.path.join(val_class_dir, f))

        total_train += len(train_files)
        total_val += len(val_files)
        print(f"    class '{class_name}': {len(train_files)} train / {len(val_files)} val")

    if total_train == 0 or total_val == 0:
        print(f"  cannot create a usable train/val split from '{raw_dir}': "
              f"{total_train} train, {total_val} val images")
        return None

    print(f"  created split: {split_dir}  ({total_train} train, {total_val} val)")
    return split_dir


def resolve_or_create_split(base_path, parameter):
    existing = find_split_dir(base_path, parameter)
    if existing:
        return existing

    if not AUTO_SPLIT:
        print(f"  no '_split' folder for '{parameter}' and AUTO_SPLIT is off")
        return None

    raw_dir = find_base_dir(base_path, parameter)
    if raw_dir is None:
        print(f"  no raw folder found for '{parameter}' either -- nothing to split")
        return None

    split_dir = raw_dir.rstrip("\\/") + "_split"
    if os.path.isdir(split_dir):
        # exists on disk under the raw folder's own name, just wasn't matched above
        return split_dir

    print(f"  no split found for '{parameter}', auto-splitting from raw folder '{raw_dir}'...")
    return create_split_folder(raw_dir, split_dir)


# ============================================================
# TRANSFORMS (same as your reference script)
# ============================================================
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def train_one_parameter(parameter):
    dataset_dir = resolve_or_create_split(base_dataset_path, parameter)
    if dataset_dir is None:
        print(f"Skipping {parameter}: no usable (or creatable) split dataset\n")
        return

    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "val")
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        print(f"Skipping {parameter}: '{dataset_dir}' has no train/ and val/ subfolders\n")
        return

    output_dir = os.path.join(checkpoint_root, os.path.basename(dataset_dir))
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "#" * 60)
    print(f"# TRAINING: {parameter}")
    print(f"# dataset: {dataset_dir}")
    print("#" * 60)

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        print(
            f"Skipping {parameter}: train and val class folders differ "
            f"(train: {train_dataset.classes}; val: {val_dataset.classes})\n"
        )
        return

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print("Number of classes:", num_classes)
    for i, cn in enumerate(class_names):
        print(i, "->", cn)

    if len(val_dataset) == 0 or len(train_dataset) == 0:
        print(f"Skipping {parameter}: train or val set is empty\n")
        return

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    print("\nTraining images:", len(train_dataset))
    print("Validation images:", len(val_dataset))

    model_path = os.path.join(output_dir, "resnet50_best.pth")

    print("\nLoading ResNet-50...")
    if os.path.exists(model_path):
        print(f"Found existing checkpoint, continuing from: {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        if checkpoint.get("num_classes") != num_classes:
            print("  class count changed since last checkpoint -- starting fresh instead")
            model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        else:
            model = models.resnet50(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0001)

    best_val_accuracy = 0.0
    history = []

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_accuracy = 100.0 * correct / total

        model.eval()
        val_loss_total, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss_total += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss_total / val_total
        val_accuracy = 100.0 * val_correct / val_total

        print(f"Train Loss: {train_loss:.4f}  Train Acc: {train_accuracy:.2f}%  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {val_accuracy:.2f}%")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": num_classes,
                "image_size": IMAGE_SIZE,
            }, model_path)
            print("BEST MODEL SAVED:", model_path)

        if val_accuracy >= 100.0:
            print(f"Reached 100% validation accuracy at epoch {epoch + 1}. Stopping early.")
            break

    pd.DataFrame(history).to_csv(os.path.join(output_dir, "training_history.csv"), index=False)
    print(f"\n[{parameter}] done. Best val accuracy: {best_val_accuracy:.2f}%  -> {model_path}\n")


if __name__ == "__main__":
    print("\nSplit folders found on disk:")
    if os.path.isdir(base_dataset_path):
        print(" ", [d for d in os.listdir(base_dataset_path) if d.endswith("_split")])

    for parameter in valid_parameters:
        try:
            train_one_parameter(parameter)
        except Exception as e:
            print(f"Training failed for {parameter}: {e}\n")
            continue