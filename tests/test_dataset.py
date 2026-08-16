from pathlib import Path
import sys

import torch


# --------------------------------------------------
# ALLOW IMPORTS FROM PROJECT ROOT
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)


from src.data.dataset import NoduleDataset


# --------------------------------------------------
# PATHS
# --------------------------------------------------

TRAIN_MANIFEST = (
    PROJECT_ROOT
    / "data_manifests"
    / "train_manifest.csv"
)


# --------------------------------------------------
# CREATE DATASET
# --------------------------------------------------

dataset = NoduleDataset(
    manifest_path=TRAIN_MANIFEST,
    project_root=PROJECT_ROOT,
)


print("\n=== DATASET LOADER TEST ===\n")

print(
    f"Training samples: {len(dataset)}"
)


# --------------------------------------------------
# LOAD FIRST SAMPLE
# --------------------------------------------------

sample = dataset[0]

image = sample["image"]
label = sample["label"]


print(
    f"Image ID: {sample['image_id']}"
)

print(
    f"Patient ID: {sample['patient_id']}"
)

print(
    f"Label: {label.item()}"
)

print(
    f"Tensor shape: {image.shape}"
)

print(
    f"Tensor dtype: {image.dtype}"
)


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

assert len(dataset) == 3582

assert isinstance(
    image,
    torch.Tensor
)

assert image.shape == (
    3,
    224,
    224
)

assert label.item() in {
    0,
    1
}


print(
    "\n[PASS] Dataset loader works correctly."
)