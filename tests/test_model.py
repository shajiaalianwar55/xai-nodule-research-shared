from pathlib import Path
import sys

import torch


# ---------------------------------------------
# PROJECT IMPORTS
# ---------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)


from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import (
    create_resnet18_classifier,
)


# ---------------------------------------------
# LOAD ONE REAL CT IMAGE
# ---------------------------------------------

TRAIN_MANIFEST = (
    PROJECT_ROOT
    / "data_manifests"
    / "train_manifest.csv"
)

dataset = NoduleDataset(
    manifest_path=TRAIN_MANIFEST,
    project_root=PROJECT_ROOT,
)

sample = dataset[0]

image = sample["image"]

# ResNet expects a batch dimension:
#
# [3, 224, 224]
#
# becomes:
#
# [1, 3, 224, 224]

image_batch = image.unsqueeze(0)


# ---------------------------------------------
# CREATE MODEL
# ---------------------------------------------

print("\n=== RESNET18 MODEL TEST ===\n")

model = create_resnet18_classifier(
    num_classes=2,
    pretrained=True,
)

model.eval()


# ---------------------------------------------
# FORWARD PASS
# ---------------------------------------------

with torch.no_grad():

    output = model(
        image_batch
    )


print(
    f"Image ID: {sample['image_id']}"
)

print(
    f"Input shape: {image_batch.shape}"
)

print(
    f"Model output shape: {output.shape}"
)

print(
    f"Raw model output: {output}"
)


# ---------------------------------------------
# TEST EXPECTED SHAPES
# ---------------------------------------------

assert image_batch.shape == (
    1,
    3,
    224,
    224
)

assert output.shape == (
    1,
    2
)

assert torch.isfinite(output).all()


print(
    "\n[PASS] ResNet18 accepts our CT images "
    "and produces two class outputs."
)