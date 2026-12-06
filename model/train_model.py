
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from torchvision.models import MobileNet_V2_Weights


# -------------------------------
# 1. Basic settings
# -------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = PROJECT_DIR / "database"
MODEL_DIR = PROJECT_DIR / "model"

IMAGE_SIZE = 160
BATCH_SIZE = 8
MAX_IMAGES = 12000
EPOCHS = 3

DEVICE = torch.device("cpu")

random.seed(42)
torch.manual_seed(42)


# -------------------------------
# 2. Find dataset folder
# -------------------------------

color_folders = list(DATABASE_DIR.rglob("color"))

if not color_folders:
    raise FileNotFoundError(
        "Color dataset folder not found inside database!"
    )

DATASET_PATH = color_folders[0]

print("Dataset:", DATASET_PATH)


# -------------------------------
# 3. Load dataset
# -------------------------------

base_dataset = datasets.ImageFolder(DATASET_PATH)

class_names = base_dataset.classes
print("Total categories:", len(class_names))
print("Total images:", len(base_dataset))


# -------------------------------
# 4. Select images fairly
# -------------------------------

indices_by_class = {}

for index, label in enumerate(base_dataset.targets):
    indices_by_class.setdefault(label, []).append(index)

selected_indices = []

images_per_class = max(1, MAX_IMAGES // len(class_names))

for label, indices in indices_by_class.items():
    random.shuffle(indices)
    selected_indices.extend(indices[:images_per_class])

random.shuffle(selected_indices)

split_point = int(0.8 * len(selected_indices))

train_indices = selected_indices[:split_point]
val_indices = selected_indices[split_point:]

print("Training images:", len(train_indices))
print("Validation images:", len(val_indices))


# -------------------------------
# 5. Image transformations
# -------------------------------

weights = MobileNet_V2_Weights.DEFAULT

mean = weights.transforms().mean
std = weights.transforms().std

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

train_dataset = datasets.ImageFolder(
    DATASET_PATH,
    transform=transform
)

val_dataset = datasets.ImageFolder(
    DATASET_PATH,
    transform=transform
)

train_data = Subset(train_dataset, train_indices)
val_data = Subset(val_dataset, val_indices)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# -------------------------------
# 6. Load MobileNetV2
# -------------------------------

print("\nLoading MobileNetV2...")

model = models.mobilenet_v2(weights=weights)

# Freeze feature layers
for parameter in model.features.parameters():
    parameter.requires_grad = False

# Replace final classification layer
input_features = model.classifier[1].in_features

model.classifier[1] = nn.Linear(
    input_features,
    len(class_names)
)

model = model.to(DEVICE)


# -------------------------------
# 7. Loss and optimizer
# -------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)


# -------------------------------
# 8. Training
# -------------------------------

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total

    # Validation
    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (
                predicted == labels
            ).sum().item()

    val_accuracy = 100 * val_correct / val_total

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")


# -------------------------------
# 9. Save trained model
# -------------------------------

MODEL_DIR.mkdir(exist_ok=True)

save_path = MODEL_DIR / "crop_disease_model.pth"

torch.save({
    "model_state_dict": model.state_dict(),
    "class_names": class_names,
    "image_size": IMAGE_SIZE
}, save_path)

print("\nTraining completed!")
print("Model saved at:", save_path)
