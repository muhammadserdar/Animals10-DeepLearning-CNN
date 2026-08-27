import os
import random
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ==========================================
# 1. REPRODUCIBILITY & DEVICE SETUP
# ==========================================
def set_seed(seed=42):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)
  print(f"[SEED] Fixed to {seed}")


set_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}\n")

# ==========================================
# 2. DATASET & ADVANCED AUGMENTATION
# ==========================================
# It depends on which gpu i am working the below one is for kaggle there are for colab and for vs code

DATA_DIR = "/kaggle/input/datasets/alessiocorrado99/animals10/raw-img"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 64  # Increased for stability and faster throughput

NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

# Scale-invariant and geometry-aware augmentations to prevent memorization
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ColorJitter(
        brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
    ),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])

# Clean deterministic evaluation transforms
eval_transform = transforms.Compose([
    transforms.Resize((240, 240)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])

train_dataset_full = datasets.ImageFolder(
    root=DATA_DIR, transform=train_transform
)
eval_dataset_full = datasets.ImageFolder(
    root=DATA_DIR, transform=eval_transform
)

# 70% Train / 15% Val / 15% Test Split
total_count = len(train_dataset_full)
train_count = int(0.70 * total_count)
val_count = int(0.15 * total_count)
test_count = total_count - train_count - val_count

indices = torch.randperm(total_count, generator=torch.manual_seed(42)).tolist()
train_idx = indices[:train_count]
val_idx = indices[train_count : train_count + val_count]
test_idx = indices[train_count + val_count :]

train_data = Subset(train_dataset_full, train_idx)
val_data = Subset(eval_dataset_full, val_idx)
test_data = Subset(eval_dataset_full, test_idx)

# num_workers=2 and persistent_workers=True eliminate Kaggle I/O bottleneck
train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True,
)
val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True,
)
test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True,
    persistent_workers=True,
)

class_names = train_dataset_full.classes
print(
    f"✓ Dataset Loaded: {len(train_data)} train, {len(val_data)} val,"
    f" {len(test_data)} test"
)
print(f"✓ Classes ({len(class_names)}): {class_names}\n")


# ==========================================
# 3. 4-BLOCK DEEP CNN ARCHITECTURE (GAP-ENHANCED)
# ==========================================
class DeepAnimalCNN(nn.Module):

  def __init__(self, num_classes=10):
    super(DeepAnimalCNN, self).__init__()

    self.features = nn.Sequential(
        # Block 1: 224x224 -> 112x112
        nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),

        # Block 2: 112x112 -> 56x56
        nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),

        # Block 3: 56x56 -> 28x28
        nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),

        # Block 4: 28x28 -> 14x14
        nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2, 2),
    )

    # Global Average Pooling removes 25M memorization parameters
    self.gap = nn.AdaptiveAvgPool2d((1, 1))

    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Dropout(0.4),
        nn.Linear(256, 256),
        nn.BatchNorm1d(256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes),
    )

  def forward(self, x):
    x = self.features(x)
    x = self.gap(x)
    x = self.classifier(x)
    return x


model = DeepAnimalCNN(num_classes=10).to(device)

# ==========================================
# 4. OPTIMIZER, LOSS, SCHEDULER & EARLY STOPPING
# ==========================================
# Label smoothing (0.1) prevents overconfident memorization on difficult images
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)

EPOCHS = 35
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS, eta_min=1e-6
)


class EarlyStopping:

  def __init__(
      self, patience=8, save_path="/kaggle/working/best_deep_animal_model.pth"
  ):
    self.patience = patience
    self.save_path = save_path
    self.counter = 0
    self.best_loss = float("inf")
    self.stop = False

  def __call__(self, val_loss, model):
    if val_loss < self.best_loss:
      self.best_loss = val_loss
      self.counter = 0
      torch.save(model.state_dict(), self.save_path)
      print(f"  --> [Saved Best Checkpoint: Val Loss = {val_loss:.4f}]")
    else:
      self.counter += 1
      print(f"  --> EarlyStopping counter: {self.counter}/{self.patience}")
      if self.counter >= self.patience:
        self.stop = True


early_stopper = EarlyStopping(
    patience=8, save_path="/kaggle/working/best_deep_animal_model.pth"
)

# ==========================================
# 5. TRAINING & VALIDATION LOOP
# ==========================================
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []

print("=" * 65)
print("🚀 TRAINING 4-BLOCK DEEP CNN (TARGET: 90%+)")
print("=" * 65)
start_time = time.time()

for epoch in range(EPOCHS):
  # Training Phase
  model.train()
  running_train_loss = 0.0
  correct_train, total_train = 0, 0

  for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)

    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

    running_train_loss += loss.item() * images.size(0)
    _, preds = torch.max(outputs, 1)
    correct_train += torch.sum(preds == labels.data).item()
    total_train += labels.size(0)

  epoch_train_loss = running_train_loss / total_train
  epoch_train_acc = (correct_train / total_train) * 100.0

  # Validation Phase
  model.eval()
  running_val_loss = 0.0
  correct_val, total_val = 0, 0

  with torch.no_grad():
    for images, labels in val_loader:
      images, labels = images.to(device), labels.to(device)
      outputs = model(images)
      loss = criterion(outputs, labels)

      running_val_loss += loss.item() * images.size(0)
      _, preds = torch.max(outputs, 1)
      correct_val += torch.sum(preds == labels.data).item()
      total_val += labels.size(0)

  epoch_val_loss = running_val_loss / total_val
  epoch_val_acc = (correct_val / total_val) * 100.0

  train_losses.append(epoch_train_loss)
  val_losses.append(epoch_val_loss)
  train_accuracies.append(epoch_train_acc)
  val_accuracies.append(epoch_val_acc)

  scheduler.step()
  current_lr = optimizer.param_groups[0]["lr"]

  print(
      f"Epoch [{epoch+1:02d}/{EPOCHS:02d}] | Train Loss: {epoch_train_loss:.4f}"
      f" | Train Acc: {epoch_train_acc:.2f}% | Val Loss: {epoch_val_loss:.4f} |"
      f" Val Acc: {epoch_val_acc:.2f}% | LR: {current_lr:.6f}"
  )

  early_stopper(epoch_val_loss, model)
  if early_stopper.stop:
    print("\n🛑 Early stopping triggered. Restoring best model.\n")
    break

total_time = (time.time() - start_time) / 60
print(f"\n✅ Training Complete in {total_time:.2f} minutes!")

# ==========================================
# 6. FINAL TEST EVALUATION (Best Weights)
# ==========================================
print("\n🎓 Final Evaluation: Testing Peak Checkpoint on Unseen Test Split...")

model.load_state_dict(
    torch.load("/kaggle/working/best_deep_animal_model.pth")
)
model.eval()

correct_test, total_test = 0, 0
test_loss = 0.0

with torch.no_grad():
  for images, labels in test_loader:
    images, labels = images.to(device), labels.to(device)
    outputs = model(images)
    loss = criterion(outputs, labels)

    test_loss += loss.item() * images.size(0)
    _, preds = torch.max(outputs, 1)
    correct_test += torch.sum(preds == labels.data).item()
    total_test += labels.size(0)

final_test_loss = test_loss / total_test
final_test_acc = (correct_test / total_test) * 100.0

print("=" * 55)
print(
    f"🎯 FINAL TEST ACCURACY: {final_test_acc:.2f}% | TEST LOSS:"
    f" {final_test_loss:.4f}"
)
print("=" * 55)

# ==========================================
# 7. PLOT AND SAVE LEARNING CURVES
# ==========================================
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss", color="#1f77b4", lw=2)
plt.plot(
    val_losses,
    label="Val Loss",
    color="#ff7f0e",
    lw=2,
    linestyle="--",
)
plt.title("Loss Curve", fontsize=12, fontweight="bold")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)

plt.subplot(1, 2, 2)
plt.plot(train_accuracies, label="Train Accuracy", color="#2ca02c", lw=2)
plt.plot(
    val_accuracies,
    label="Val Accuracy",
    color="#d62728",
    lw=2,
    linestyle="--",
)
plt.title("Accuracy Curve", fontsize=12, fontweight="bold")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
plt.savefig("/kaggle/working/deep_cnn_curves.png", dpi=300)
plt.show()
print("📊 Saved /kaggle/working/deep_cnn_curves.png")