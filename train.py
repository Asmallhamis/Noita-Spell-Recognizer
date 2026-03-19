"""
Train a CNN (ResNet18) to classify Noita spell icons.
Uses on-the-fly data augmentation — no need to pre-generate augmented images.

Usage:
    python train.py
"""

import json
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

# ─── Configuration ───────────────────────────────────────────────────────────

RAW_ICONS_DIR = Path("data/raw_icons")
MANIFEST_PATH = Path("data/icon_manifest.json")
MODEL_DIR = Path("models")
IMG_SIZE = 64
BATCH_SIZE = 64
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
VAL_SPLIT = 0.1  # 10% for validation
AUGMENT_FACTOR = 80  # Each icon appears ~80x per epoch (via augmentation)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Data Augmentation Transforms ───────────────────────────────────────────

def get_random_bg_color():
    """Generate a random dark background color (simulates game UI)."""
    r = random.randint(10, 80)
    g = random.randint(10, 80)
    b = random.randint(10, 80)
    return (r, g, b)


def composite_on_background(img: Image.Image) -> Image.Image:
    """Composite a RGBA image onto a random dark background."""
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, get_random_bg_color())
        bg.paste(img, mask=img.split()[3])
        return bg
    return img.convert("RGB")


# Training augmentation: simulates real screenshot variations
train_transform = transforms.Compose([
    transforms.Lambda(composite_on_background),
    transforms.Resize((IMG_SIZE + 8, IMG_SIZE + 8)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomRotation(degrees=5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.85, 1.15)),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

# Validation: clean, no augmentation
val_transform = transforms.Compose([
    transforms.Lambda(composite_on_background),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])


# ─── Dataset ─────────────────────────────────────────────────────────────────

class SpellIconDataset(Dataset):
    """
    Dataset that loads raw icons and applies augmentation on-the-fly.
    Each icon is repeated `repeat` times per epoch with random augmentations.
    """

    def __init__(self, image_paths: list[Path], labels: list[int],
                 transform, repeat: int = 1):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.repeat = repeat

        # Pre-load all images into memory (they're tiny: 425 × ~1KB = ~500KB)
        self.images = []
        for p in image_paths:
            img = Image.open(p).convert("RGBA")
            self.images.append(img)

    def __len__(self):
        return len(self.image_paths) * self.repeat

    def __getitem__(self, idx):
        real_idx = idx % len(self.image_paths)
        img = self.images[real_idx].copy()
        label = self.labels[real_idx]
        img = self.transform(img)
        return img, label


# ─── Training Functions ─────────────────────────────────────────────────────

def create_model(num_classes: int) -> nn.Module:
    """Create a ResNet18 model for spell icon classification."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # Freeze early layers (feature extraction layers)
    for name, param in model.named_parameters():
        if "layer3" not in name and "layer4" not in name and "fc" not in name:
            param.requires_grad = False

    # Replace final FC layer for our number of classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += imgs.size(0)

        if (batch_idx + 1) % 50 == 0:
            print(f"    Batch {batch_idx+1}/{len(loader)} "
                  f"Loss: {loss.item():.4f} "
                  f"Acc: {correct/total*100:.1f}%")

    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * imgs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += imgs.size(0)

    return total_loss / total, correct / total


def main():
    print(f"Device: {DEVICE}")
    print(f"Loading icons from: {RAW_ICONS_DIR}")

    # Load manifest
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Build class list (sorted for reproducibility)
    all_files = sorted(manifest.keys())
    class_names = [manifest[f]["spell_name_en"] for f in all_files]
    class_to_idx = {name: idx for idx, name in enumerate(sorted(set(class_names)))}

    # Some icons might have the same spell name — handle gracefully
    unique_classes = sorted(set(class_names))
    print(f"Total icons: {len(all_files)}")
    print(f"Unique classes: {len(unique_classes)}")

    # Save class names for inference
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    class_names_path = MODEL_DIR / "class_names.json"
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(unique_classes, f, ensure_ascii=False, indent=2)

    # Prepare image paths and labels
    image_paths = [RAW_ICONS_DIR / fn for fn in all_files]
    labels = [class_to_idx[manifest[fn]["spell_name_en"]] for fn in all_files]

    # No split since we have exactly 1 base image per class!
    # We train on all images (augmented), and validate on all images (clean).
    train_paths = image_paths
    train_labels = labels
    val_paths = image_paths
    val_labels = labels

    print(f"Train set: {len(train_paths)} icons × {AUGMENT_FACTOR} augmentations = "
          f"{len(train_paths) * AUGMENT_FACTOR} samples/epoch")
    print(f"Val set: {len(val_paths)} icons × 5 = {len(val_paths) * 5} samples")

    # Create datasets
    train_dataset = SpellIconDataset(train_paths, train_labels,
                                     train_transform, repeat=AUGMENT_FACTOR)
    val_dataset = SpellIconDataset(val_paths, val_labels,
                                   val_transform, repeat=5)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=0, pin_memory=False)

    # Create model
    num_classes = len(unique_classes)
    model = create_model(num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    print(f"\nModel: ResNet18 ({num_classes} classes)")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {trainable:,} trainable / {total_params:,} total\n")

    # Training loop
    best_val_acc = 0
    for epoch in range(NUM_EPOCHS):
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        print("-" * 40)

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        print(f"  Train Loss: {train_loss:.4f}  Acc: {train_acc*100:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f}  Acc: {val_acc*100:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": unique_classes,
                "num_classes": num_classes,
                "img_size": IMG_SIZE,
                "val_acc": val_acc,
                "epoch": epoch,
            }, MODEL_DIR / "best_model.pth")
            print(f"  ★ Best model saved! (val_acc={val_acc*100:.2f}%)")

        print()

    print(f"Training complete! Best validation accuracy: {best_val_acc*100:.2f}%")

    # Export to ONNX
    print("\nExporting to ONNX...")
    checkpoint = torch.load(MODEL_DIR / "best_model.pth", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
    onnx_path = MODEL_DIR / "spell_classifier.onnx"
    torch.onnx.export(
        model, dummy_input, onnx_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"ONNX model saved to: {onnx_path}")
    print(f"Class names saved to: {class_names_path}")


if __name__ == "__main__":
    main()
