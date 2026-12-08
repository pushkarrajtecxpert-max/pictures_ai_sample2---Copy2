import os
import torch
import pandas as pd

from torchvision import datasets, models, transforms
from torch import nn, optim
from torch.utils.data import DataLoader



from PIL import Image
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ============================================================
# CONFIGURATION
# ============================================================
parameter = "Wall Finish (Plaster_Other)_split"
DATASET_DIR = r"D:\\aprilpicturesegmentation\\sorted_by_parameter_rating\\Wall Finish (Plaster_Other)_split"

TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")

OUTPUT_DIR = r"D:\\Junejuly2026\\resnet50_model\\Wall Finish (Plaster_Other)_split"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("====================================")
print("Device:", device)
print("====================================")


# ============================================================
# SETTINGS
# ============================================================

IMAGE_SIZE = 224

# Start with 8 on your CPU/RAM machine
BATCH_SIZE = 8

EPOCHS = 25

LEARNING_RATE = 0.0001

NUM_WORKERS = 0


# ============================================================
# TRANSFORMS
# ============================================================

train_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(10),

    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


val_transform = transforms.Compose([

    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# DATASET
# ============================================================

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    VAL_DIR,
    transform=val_transform
)


# ============================================================
# CLASS INFORMATION
# ============================================================

class_names = train_dataset.classes

num_classes = len(class_names)

print("Number of classes:", num_classes)

print("\nClasses:")

for i, class_name in enumerate(class_names):

    print(i, "->", class_name)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS
)


print("\nTraining images:", len(train_dataset))
print("Validation images:", len(val_dataset))


# ============================================================
# LOAD PRETRAINED RESNET-50
# ============================================================

print("\nLoading ResNet-50...")

weights = models.ResNet50_Weights.DEFAULT

model = models.resnet50(
    weights=weights
)


# ============================================================
# REPLACE CLASSIFICATION HEAD
# ============================================================

input_features = model.fc.in_features

model.fc = nn.Linear(
    input_features,
    num_classes
)


model = model.to(device)


# ============================================================
# LOSS
# ============================================================

criterion = nn.CrossEntropyLoss()


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)


# ============================================================
# TRAINING
# ============================================================

best_val_accuracy = 0.0

history = []


for epoch in range(EPOCHS):

    print("\n")
    print("=" * 60)

    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    print("=" * 60)


    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    model.train()

    running_loss = 0.0

    correct = 0

    total = 0


    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)


        optimizer.zero_grad()


        outputs = model(images)


        loss = criterion(
            outputs,
            labels
        )


        loss.backward()

        optimizer.step()


        running_loss += (
            loss.item() * images.size(0)
        )


        _, predicted = torch.max(
            outputs,
            1
        )


        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()


    train_loss = (
        running_loss / total
    )

    train_accuracy = (
        100.0 * correct / total
    )


    # --------------------------------------------------------
    # VALIDATION
    # --------------------------------------------------------

    model.eval()

    val_loss_total = 0.0

    val_correct = 0

    val_total = 0


    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)

            labels = labels.to(device)


            outputs = model(images)


            loss = criterion(
                outputs,
                labels
            )


            val_loss_total += (
                loss.item() * images.size(0)
            )


            _, predicted = torch.max(
                outputs,
                1
            )


            val_total += labels.size(0)

            val_correct += (
                predicted == labels
            ).sum().item()


    val_loss = (
        val_loss_total / val_total
    )

    val_accuracy = (
        100.0 * val_correct / val_total
    )


    print(
        f"Train Loss: {train_loss:.4f}"
    )

    print(
        f"Train Accuracy: {train_accuracy:.2f}%"
    )

    print(
        f"Val Loss: {val_loss:.4f}"
    )

    print(
        f"Val Accuracy: {val_accuracy:.2f}%"
    )


    # --------------------------------------------------------
    # SAVE HISTORY
    # --------------------------------------------------------

    history.append({

        "epoch": epoch + 1,

        "train_loss": train_loss,

        "train_accuracy": train_accuracy,

        "val_loss": val_loss,

        "val_accuracy": val_accuracy

    })


    # --------------------------------------------------------
    # SAVE BEST MODEL
    # --------------------------------------------------------

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy


        model_path = os.path.join(
            OUTPUT_DIR,
            "resnet50_best.pth"
        )


        torch.save({

            "model_state_dict":
                model.state_dict(),

            "class_names":
                class_names,

            "num_classes":
                num_classes,

            "image_size":
                IMAGE_SIZE

        }, model_path)


        print(
            "\nBEST MODEL SAVED:"
        )

        print(model_path)

# --------------------------------------------------------
    # EARLY STOP AT 100% VALIDATION ACCURACY
    # --------------------------------------------------------

    if val_accuracy >= 100.0:

        print("\n====================================")
        print(f"Reached 100% validation accuracy at epoch {epoch + 1}. Stopping early.")
        print("====================================")

        break
# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

history_file = os.path.join(
    OUTPUT_DIR,
    "training_history.csv"
)


pd.DataFrame(history).to_csv(
    history_file,
    index=False
)


print("\n====================================")

print("Training Complete")

print(
    "Best Validation Accuracy:",
    f"{best_val_accuracy:.2f}%"
)

print(
    "Model:",
    os.path.join(
        OUTPUT_DIR,
        "resnet50_best.pth"
    )
)

print(
    "History:",
    history_file
)

print("====================================")