"""
PyTorch & TorchVision Image Classification Engine:
- Custom Convolutional Neural Network (SimpleConvNet)
- Transfer Learning (ResNet18 / MobileNetV3-Small)
- Image Preprocessing & Dataset Augmentation (RandomHorizontalFlip, RandomRotation, ColorJitter)
- Supports user ImageFolder directories and built-in synthetic shape dataset generation
"""

from __future__ import annotations

import base64
import copy
import io
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from .metrics import compute_classification_evaluation
from .registry import save_dl_model

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SimpleConvNet(nn.Module):
    """Lightweight 3-block Convolutional Neural Network for image classification."""

    def __init__(self, num_classes: int, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(float(dropout)),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_vision_model(
    architecture: str,
    num_classes: int,
    *,
    pretrained: bool = False,
    freeze_backbone: bool = True,
    dropout: float = 0.25,
) -> nn.Module:
    arch = architecture.lower().strip()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        try:
            net = models.resnet18(weights=weights)
        except Exception:
            net = models.resnet18(weights=None)
        if freeze_backbone:
            for p in net.parameters():
                p.requires_grad = False
        net.fc = nn.Sequential(
            nn.Dropout(float(dropout)),
            nn.Linear(net.fc.in_features, num_classes),
        )
        return net

    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        try:
            net = models.mobilenet_v3_small(weights=weights)
        except Exception:
            net = models.mobilenet_v3_small(weights=None)
        if freeze_backbone:
            for p in net.parameters():
                p.requires_grad = False
        in_feat = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_feat, num_classes)
        return net

    return SimpleConvNet(num_classes=num_classes, dropout=dropout)


def get_image_transforms(image_size: int = 64, augment: bool = True) -> tuple[transforms.Compose, transforms.Compose]:
    train_ops: List[Any] = [transforms.Resize((image_size, image_size))]
    if augment:
        train_ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=12),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
        ])
    train_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transforms.Compose(train_ops), eval_tf


def generate_synthetic_image_folder(root_dir: str, samples_per_class: int = 18, image_size: int = 64) -> str:
    """
    Creates a 3-class geometric shape ImageFolder (circle, square, triangle)
    when no external image dataset directory is provided.
    """
    rng = np.random.default_rng(42)
    classes = {
        "circle": (210, 60, 70),
        "square": (50, 110, 220),
        "triangle": (40, 175, 110),
    }

    for cls_name, base_color in classes.items():
        cls_dir = Path(root_dir) / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(samples_per_class):
            bg = tuple(int(v) for v in rng.integers(225, 252, size=3))
            img = Image.new("RGB", (image_size, image_size), bg)
            draw = ImageDraw.Draw(img)
            jitter = rng.integers(-18, 19, size=3)
            fill = tuple(int(np.clip(c + j, 20, 235)) for c, j in zip(base_color, jitter))
            pad = int(rng.integers(10, 18))
            hi = image_size - pad
            if cls_name == "circle":
                draw.ellipse([pad, pad, hi, hi], fill=fill)
            elif cls_name == "square":
                draw.rectangle([pad, pad, hi, hi], fill=fill)
            else:
                pts = [(image_size // 2, pad), (pad, hi), (hi, hi)]
                draw.polygon(pts, fill=fill)
            img.save(cls_dir / f"{cls_name}_{i}.png")

    return root_dir


def train_image_classifier(
    *,
    image_dir: Optional[str] = None,
    dataset_name: str = "vision_dataset",
    architecture: str = "simple_cnn",
    pretrained: bool = False,
    freeze_backbone: bool = False,
    augment: bool = True,
    image_size: int = 64,
    epochs: int = 8,
    batch_size: int = 12,
    learning_rate: float = 0.002,
    patience: int = 4,
    random_state: int = 42,
) -> Dict[str, Any]:
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    temp_ctx = None
    used_synthetic = False
    resolved_dir = image_dir
    if not resolved_dir or not os.path.isdir(resolved_dir):
        temp_ctx = tempfile.TemporaryDirectory()
        resolved_dir = generate_synthetic_image_folder(temp_ctx.name, samples_per_class=16, image_size=int(image_size))
        used_synthetic = True
        dataset_name = "synthetic_shapes_vision"

    try:
        train_tf, eval_tf = get_image_transforms(image_size=int(image_size), augment=bool(augment))
        full_train_ds = datasets.ImageFolder(resolved_dir, transform=train_tf)
        full_eval_ds = datasets.ImageFolder(resolved_dir, transform=eval_tf)
        class_labels = list(full_train_ds.classes)

        if len(full_train_ds) < 9 or len(class_labels) < 2:
            raise ValueError("Image classification requires at least 2 classes and 9 images.")

        indices = np.arange(len(full_train_ds))
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

        n_total = len(indices)
        n_test = max(2, int(n_total * 0.2))
        n_val = max(2, int(n_total * 0.15))
        test_idx = indices[:n_test]
        val_idx = indices[n_test : n_test + n_val]
        train_idx = indices[n_test + n_val :]

        train_loader = DataLoader(Subset(full_train_ds, train_idx), batch_size=max(2, min(int(batch_size), len(train_idx))), shuffle=True)
        val_loader = DataLoader(Subset(full_eval_ds, val_idx), batch_size=max(2, len(val_idx)), shuffle=False)
        test_loader = DataLoader(Subset(full_eval_ds, test_idx), batch_size=max(2, len(test_idx)), shuffle=False)

        model = build_vision_model(
            architecture=architecture,
            num_classes=len(class_labels),
            pretrained=bool(pretrained),
            freeze_backbone=bool(freeze_backbone),
        )

        criterion = nn.CrossEntropyLoss()
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=float(learning_rate), weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 1
        no_improve = 0
        history: List[Dict[str, Any]] = []

        for epoch in range(1, max(2, int(epochs)) + 1):
            model.train()
            tr_loss, tr_correct, tr_total = 0.0, 0, 0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                out = model(xb)
                loss = criterion(out, yb)
                loss.backward()
                optimizer.step()
                tr_loss += float(loss.item()) * xb.shape[0]
                tr_correct += int((out.argmax(dim=1) == yb).sum().item())
                tr_total += xb.shape[0]

            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    out = model(xb)
                    loss = criterion(out, yb)
                    val_loss += float(loss.item()) * xb.shape[0]
                    val_correct += int((out.argmax(dim=1) == yb).sum().item())
                    val_total += xb.shape[0]

            avg_tr_loss = tr_loss / max(tr_total, 1)
            avg_val_loss = val_loss / max(val_total, 1)
            tr_acc = tr_correct / max(tr_total, 1)
            val_acc = val_correct / max(val_total, 1)

            scheduler.step(avg_val_loss)
            history.append({
                "epoch": epoch,
                "train_loss": round(avg_tr_loss, 5),
                "val_loss": round(avg_val_loss, 5),
                "train_accuracy": round(tr_acc, 4),
                "val_accuracy": round(val_acc, 4),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 6),
            })

            if avg_val_loss < best_val_loss - 1e-5:
                best_val_loss = avg_val_loss
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= max(2, int(patience)):
                    break

        model.load_state_dict(best_state)
        model.eval()
        all_probs, all_targets = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                probs = torch.softmax(model(xb), dim=1).numpy()
                all_probs.append(probs)
                all_targets.append(yb.numpy())

        y_probs = np.concatenate(all_probs, axis=0)
        y_true = np.concatenate(all_targets, axis=0)
        y_pred = np.argmax(y_probs, axis=1)
        eval_bundle = compute_classification_evaluation(y_true, y_pred, y_probs, class_labels)

        # Save a tiny base64 sample image for Studio interactive inference preview
        sample_img_path, _ = full_eval_ds.samples[int(test_idx[0])]
        sample_b64 = base64.b64encode(Path(sample_img_path).read_bytes()).decode("ascii")

        slug = "".join(ch if ch.isalnum() else "_" for ch in dataset_name.lower()).strip("_")[:20] or "vision"
        model_family = f"vision_{architecture}_{slug}"
        model_id = f"dl_{model_family}_{int(time.time() * 1000)}"

        checkpoint_config = {
            "architecture": architecture,
            "task_type": "image_classification",
            "num_classes": len(class_labels),
            "class_labels": class_labels,
            "image_size": int(image_size),
            "freeze_backbone": bool(freeze_backbone),
            "augment": bool(augment),
        }

        training_summary = {
            "epochs_configured": int(epochs),
            "epochs_ran": len(history),
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 5),
            "augmented_training": bool(augment),
            "transfer_learning": architecture in {"resnet18", "mobilenet_v3_small"},
            "used_synthetic_shapes": used_synthetic,
            "total_images": n_total,
            "parameter_count": int(sum(p.numel() for p in model.parameters())),
        }

        saved_entry = save_dl_model(
            model_id=model_id,
            model_family=model_family,
            state_dict=best_state,
            checkpoint_config=checkpoint_config,
            metadata={
                "module": "vision_cnn",
                "task_type": "image_classification",
                "dataset_name": dataset_name,
                "architecture": f"PyTorch Vision ({architecture})",
                "class_labels": class_labels,
                "feature_schema": [{"name": "imageBase64", "type": "image", "default": sample_b64}],
                "metrics": eval_bundle["metrics"],
                "training_summary": training_summary,
                "history": history,
            },
        )

        return {
            "success": True,
            "model_id": model_id,
            "version": saved_entry["version_label"],
            "module": "vision_cnn",
            "task_type": "image_classification",
            "architecture": saved_entry["architecture"],
            "class_labels": class_labels,
            "sample_image_base64": sample_b64,
            "metrics": eval_bundle["metrics"],
            "training_summary": training_summary,
            "history": history,
            "visualizations": {
                "training_curves": history,
                **{k: v for k, v in eval_bundle.items() if k != "metrics"},
            },
            "saved_model": saved_entry,
        }
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def predict_image_model(
    bundle: Dict[str, Any],
    *,
    image_base64: Optional[str] = None,
    image_path: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = bundle["config"]
    labels = cfg["class_labels"]

    if image_base64:
        raw_b64 = image_base64.split(",")[-1]
        img = Image.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGB")
    elif image_path and os.path.exists(image_path):
        img = Image.open(image_path).convert("RGB")
    else:
        raise ValueError("Provide imageBase64 or valid imagePath for vision prediction.")

    _, eval_tf = get_image_transforms(image_size=int(cfg.get("image_size", 64)), augment=False)
    tensor_img = eval_tf(img).unsqueeze(0)

    model = build_vision_model(
        architecture=cfg["architecture"],
        num_classes=len(labels),
        pretrained=False,
        freeze_backbone=False,
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    with torch.no_grad():
        probs = torch.softmax(model(tensor_img), dim=1).numpy()[0]

    top_idx = int(np.argmax(probs))
    return {
        "success": True,
        "model_id": bundle["entry"]["model_id"],
        "task_type": "image_classification",
        "predictions": [
            {
                "row_index": 0,
                "prediction": labels[top_idx],
                "confidence": round(float(probs[top_idx]), 4),
                "probabilities": {lbl: round(float(p), 4) for lbl, p in zip(labels, probs)},
            }
        ],
    }
