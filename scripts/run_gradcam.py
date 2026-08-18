"""
Reproducible single-image Grad-CAM runner.

Generates Grad-CAM explanations for one image ID using the frozen
ResNet18 classifier, shared preprocessing, and compute_gradcam() core.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)


from src.data.dataset import (
    IMAGE_SIZE,
    NoduleDataset,
)
from src.explainers.gradcam import compute_gradcam
from src.models.resnet_classifier import (
    create_resnet18_classifier,
)


TRAIN_MANIFEST = (
    PROJECT_ROOT
    / "data_manifests"
    / "train_manifest.csv"
)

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

CHECKPOINT_SHA256 = (
    "ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528"
)

EXPLANATIONS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "explanations"
    / "gradcam"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "gradcam"
)

FROZEN_TARGET_LAYER = "layer4"

TARGET_CLASS_POLICY_STATUS = (
    "pending_joint_agreement_with_integrated_gradients"
)

TARGET_CLASS_POLICY_NOTE = (
    "provisional_not_final_frozen_policy"
)

PREPROCESSING_PIPELINE = (
    "grayscale_to_3_channels;"
    "resize_224;"
    "to_tensor;"
    "imagenet_normalization"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a reproducible Grad-CAM explanation for one "
            "image ID using the frozen ResNet18 classifier."
        ),
    )

    parser.add_argument(
        "--image-id",
        required=True,
        help="Image ID to explain, e.g. LIDC-IDRI-0010-0.png",
    )

    parser.add_argument(
        "--target-class",
        type=int,
        required=True,
        help=(
            "Explicit target class index for Grad-CAM. This is a "
            "caller-supplied value; the final shared target-class "
            "policy remains pending joint Grad-CAM / IG agreement."
        ),
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Optional manifest CSV path. If omitted, the runner "
            "searches validation then training manifests for the "
            "image ID."
        ),
    )

    return parser.parse_args()


def resolve_manifest_path(
    image_id: str,
    manifest_arg: Path | None,
) -> Path:
    if manifest_arg is not None:
        manifest_path = manifest_arg
        if not manifest_path.is_absolute():
            manifest_path = PROJECT_ROOT / manifest_path

        manifest = pd.read_csv(manifest_path)
        matches = manifest.index[
            manifest["image_id"] == image_id
        ].tolist()

        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one row for {image_id} in "
                f"{manifest_path}, found {len(matches)}."
            )

        return manifest_path

    for manifest_path in (
        VAL_MANIFEST,
        TRAIN_MANIFEST,
    ):
        manifest = pd.read_csv(manifest_path)
        matches = manifest.index[
            manifest["image_id"] == image_id
        ].tolist()

        if len(matches) == 1:
            return manifest_path

    raise RuntimeError(
        f"Image ID {image_id} not found in default manifests "
        f"({VAL_MANIFEST.name}, {TRAIN_MANIFEST.name}). "
        f"Pass --manifest explicitly if needed."
    )


def load_manifest_row(
    manifest_path: Path,
    image_id: str,
) -> pd.Series:
    manifest = pd.read_csv(manifest_path)
    matches = manifest.index[
        manifest["image_id"] == image_id
    ].tolist()

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one row for {image_id} in "
            f"{manifest_path}, found {len(matches)}."
        )

    return manifest.loc[matches[0]]


def load_preprocessed_sample(
    manifest_path: Path,
    image_id: str,
) -> dict:
    dataset = NoduleDataset(
        manifest_path=manifest_path,
        project_root=PROJECT_ROOT,
    )

    matches = dataset.df.index[
        dataset.df["image_id"] == image_id
    ].tolist()

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one dataset row for {image_id}, "
            f"found {len(matches)}."
        )

    return dataset[matches[0]]


def load_display_image(
    image_path: Path,
) -> np.ndarray:
    with Image.open(image_path) as image:
        image = image.convert("L")
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )

        return np.array(
            image,
            dtype=np.float32,
        )


def load_frozen_model(
    device: torch.device,
) -> torch.nn.Module:
    model = create_resnet18_classifier(
        num_classes=2,
        pretrained=False,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model


def save_overlay_figure(
    output_path: Path,
    display_image: np.ndarray,
    resized_cam: np.ndarray,
    image_id: str,
    patient_id: str,
    target_class: int,
    target_layer: str,
) -> None:
    cam = resized_cam.astype(np.float32)
    cam_min = cam.min()
    cam_max = cam.max()

    if cam_max - cam_min < 1e-8:
        cam_display = np.zeros_like(cam)
    else:
        cam_display = (cam - cam_min) / (cam_max - cam_min)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4),
    )

    axes[0].imshow(
        display_image,
        cmap="gray",
    )
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(
        display_image,
        cmap="gray",
    )
    axes[1].imshow(
        cam_display,
        cmap="jet",
        alpha=0.45,
    )
    axes[1].set_title("Grad-CAM Overlay")
    axes[1].axis("off")

    fig.suptitle(
        f"{image_id} | Patient: {patient_id} | "
        f"Layer: {target_layer} | Target class: {target_class}",
        fontsize=11,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    args = parse_args()

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Missing checkpoint: {CHECKPOINT_PATH}"
        )

    manifest_path = resolve_manifest_path(
        args.image_id,
        args.manifest,
    )
    manifest_row = load_manifest_row(
        manifest_path,
        args.image_id,
    )

    sample = load_preprocessed_sample(
        manifest_path,
        args.image_id,
    )

    image_tensor = sample["image"]
    image_path = PROJECT_ROOT / manifest_row["image_path"]
    display_image = load_display_image(image_path)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = load_frozen_model(device)
    target_layer = model.layer4

    start_time = time.perf_counter()

    result = compute_gradcam(
        model=model,
        image_tensor=image_tensor,
        target_class=args.target_class,
        target_layer=target_layer,
        resize_to_input=True,
    )

    runtime_seconds = time.perf_counter() - start_time

    raw_cam = result["raw_cam"].detach().cpu().numpy()
    normalized_cam = (
        result["normalized_cam"].detach().cpu().numpy()
    )
    resized_cam = result["resized_cam"].detach().cpu().numpy()

    image_output_dir = EXPLANATIONS_DIR / args.image_id
    figure_output_dir = FIGURES_DIR / args.image_id

    image_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    figure_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        image_output_dir / "raw_cam.npy",
        raw_cam,
    )
    np.save(
        image_output_dir / "normalized_cam.npy",
        normalized_cam,
    )
    np.save(
        image_output_dir / "resized_cam.npy",
        resized_cam,
    )

    Image.fromarray(
        display_image.astype(np.uint8),
        mode="L",
    ).save(
        image_output_dir / "original_image.png",
    )

    overlay_path = figure_output_dir / "overlay.png"

    save_overlay_figure(
        overlay_path,
        display_image=display_image,
        resized_cam=resized_cam,
        image_id=args.image_id,
        patient_id=str(manifest_row["patient_id"]),
        target_class=args.target_class,
        target_layer=FROZEN_TARGET_LAYER,
    )

    metadata = {
        "image_id": args.image_id,
        "patient_id": str(manifest_row["patient_id"]),
        "target_class": args.target_class,
        "target_class_policy_status":
            TARGET_CLASS_POLICY_STATUS,
        "target_class_policy_note":
            TARGET_CLASS_POLICY_NOTE,
        "target_layer": FROZEN_TARGET_LAYER,
        "target_layer_status": "frozen",
        "target_score": result["target_score"],
        "target_score_type": "pre_softmax_logit",
        "checkpoint_path": str(
            CHECKPOINT_PATH.relative_to(PROJECT_ROOT)
        ),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "preprocessing": PREPROCESSING_PIPELINE,
        "input_resolution": [IMAGE_SIZE, IMAGE_SIZE],
        "native_cam_resolution": list(raw_cam.shape),
        "resized_cam_resolution": list(resized_cam.shape),
        "normalization": {
            "method": "min_max",
            "epsilon": 1e-8,
            "apply_to": "native_resolution_cam_before_resize",
        },
        "apply_relu": True,
        "upsampling": {
            "method": "bilinear",
            "align_corners": False,
            "resize_source": "normalized_cam",
        },
        "manifest": str(
            manifest_path.relative_to(PROJECT_ROOT)
        ),
        "split": str(manifest_row.get("split", "")),
        "runtime_seconds": runtime_seconds,
        "device": str(device),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }

    metadata_path = image_output_dir / "metadata.json"

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as metadata_file:
        json.dump(
            metadata,
            metadata_file,
            indent=2,
        )

    print("\n=== GRAD-CAM RUNNER ===\n")
    print(f"Image ID: {args.image_id}")
    print(f"Manifest: {manifest_path.relative_to(PROJECT_ROOT)}")
    print(f"Target class: {args.target_class}")
    print(
        f"Target class policy: {TARGET_CLASS_POLICY_STATUS} "
        f"({TARGET_CLASS_POLICY_NOTE})"
    )
    print(f"Target layer: {FROZEN_TARGET_LAYER} (frozen)")
    print(f"Device: {device}")
    print(f"Runtime seconds: {runtime_seconds:.6f}")
    print(f"\nExplanations: {image_output_dir}")
    print(f"Figure: {overlay_path}")
    print(f"Metadata: {metadata_path}")
    print(
        "\n[PASS] Grad-CAM explanation saved for one image."
    )


if __name__ == "__main__":
    main()
