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


from src.data.dataset import (
    IMAGE_SIZE,
    NoduleDataset,
)
from src.explainers.gradcam import compute_gradcam
from src.models.resnet_classifier import (
    create_resnet18_classifier,
)


# ---------------------------------------------
# PATHS
# ---------------------------------------------

VAL_MANIFEST = (
    PROJECT_ROOT
    / "data_manifests"
    / "val_manifest.csv"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "best_model_checkpoint.pt"
)

TARGET_IMAGE_ID = "LIDC-IDRI-0010-0.png"

# Provisional smoke-test layer only. Not the final research target layer.
PROVISIONAL_TARGET_LAYER = "layer4"

TARGET_CLASSES = (0, 1)

NORMALIZED_MIN = 0.0
NORMALIZED_MAX = 1.0
FLOAT_TOLERANCE = 1e-6


# ---------------------------------------------
# HELPERS
# ---------------------------------------------

def clone_state_dict(
    model: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().clone()
        for name, param in model.state_dict().items()
    }


def assert_state_dict_unchanged(
    model: torch.nn.Module,
    original_state: dict[str, torch.Tensor],
) -> None:
    current_state = model.state_dict()

    for name, original_tensor in original_state.items():
        assert torch.equal(
            current_state[name],
            original_tensor,
        ), (
            f"Model parameter changed after Grad-CAM: {name}"
        )


def load_validation_sample(
    image_id: str,
) -> dict:
    dataset = NoduleDataset(
        manifest_path=VAL_MANIFEST,
        project_root=PROJECT_ROOT,
    )

    matches = dataset.df.index[
        dataset.df["image_id"] == image_id
    ].tolist()

    assert len(matches) == 1, (
        f"Expected exactly one validation row for {image_id}, "
        f"found {len(matches)}."
    )

    return dataset[matches[0]]


def load_frozen_model(
    checkpoint_path: Path,
) -> torch.nn.Module:
    model = create_resnet18_classifier(
        num_classes=2,
        pretrained=False,
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


def assert_gradcam_result(
    result: dict,
    target_class: int,
) -> None:
    raw_cam = result["raw_cam"]
    normalized_cam = result["normalized_cam"]
    resized_cam = result["resized_cam"]

    assert raw_cam is not None
    assert normalized_cam is not None
    assert raw_cam.ndim == 2
    assert normalized_cam.ndim == 2
    assert tuple(raw_cam.shape) == (7, 7)
    assert tuple(normalized_cam.shape) == (7, 7)
    assert torch.isfinite(raw_cam).all()
    assert torch.isfinite(normalized_cam).all()
    assert torch.all(
        normalized_cam >= NORMALIZED_MIN - FLOAT_TOLERANCE
    )
    assert torch.all(
        normalized_cam <= NORMALIZED_MAX + FLOAT_TOLERANCE
    )
    assert result["target_class"] == target_class
    assert torch.isfinite(
        torch.tensor(result["target_score"])
    )

    assert resized_cam is not None
    assert tuple(resized_cam.shape) == (
        IMAGE_SIZE,
        IMAGE_SIZE,
    )
    assert torch.isfinite(resized_cam).all()


# ---------------------------------------------
# GRAD-CAM SMOKE TEST
# ---------------------------------------------

print("\n=== GRAD-CAM SMOKE TEST ===\n")

assert CHECKPOINT_PATH.exists(), (
    f"Missing checkpoint: {CHECKPOINT_PATH}"
)

sample = load_validation_sample(
    TARGET_IMAGE_ID
)
image = sample["image"]

model = load_frozen_model(
    CHECKPOINT_PATH
)

target_layer = getattr(
    model,
    PROVISIONAL_TARGET_LAYER,
)

original_state = clone_state_dict(
    model
)

results = {}

for target_class in TARGET_CLASSES:
    results[target_class] = compute_gradcam(
        model=model,
        image_tensor=image,
        target_class=target_class,
        target_layer=target_layer,
        resize_to_input=True,
    )

    assert_gradcam_result(
        results[target_class],
        target_class,
    )

assert_state_dict_unchanged(
    model,
    original_state,
)


print(
    f"Validation image: {TARGET_IMAGE_ID}"
)

print(
    f"Input shape: {tuple(image.shape)}"
)

print(
    f"Provisional target layer: {PROVISIONAL_TARGET_LAYER}"
)

print(
    f"Raw CAM shape: {tuple(results[1]['raw_cam'].shape)}"
)

print(
    f"Resized CAM shape: {tuple(results[1]['resized_cam'].shape)}"
)

print(
    "\n[PASS] Grad-CAM smoke test completed on a real "
    "validation image with unchanged model weights."
)
