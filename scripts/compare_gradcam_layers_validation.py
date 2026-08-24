"""
Validation-only Grad-CAM target-layer visual comparison.

Compares candidate convolutional layers on a small deterministic set of
localization-eligible positive validation images.

This script does NOT freeze the final target layer or target-class policy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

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

MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "masks"
)

EXPLANATIONS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "explanations"
    / "gradcam"
    / "validation_layer_comparison"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "gradcam"
    / "validation_layer_comparison"
)

# Deterministic validation-study sample size.
NUMBER_OF_VALIDATION_IMAGES = 5

# Candidate layers for validation comparison only.
CANDIDATE_LAYERS = {
    "layer4": "layer4",
    "layer4.1": "layer4.1",
    "layer4.1.conv2": "layer4.1.conv2",
}

TARGET_CLASS_POLICY_NOTE = (
    "validation_study_choice_not_final_frozen_policy"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Grad-CAM candidate target layers on "
            "validation images only."
        ),
    )

    parser.add_argument(
        "--target-class",
        type=int,
        default=1,
        help=(
            "Explicit target class for Grad-CAM. Default 1 "
            "(nodule present) is a validation-study choice, "
            "not the final frozen research policy."
        ),
    )

    return parser.parse_args()


def select_validation_images() -> pd.DataFrame:
    manifest = pd.read_csv(
        VAL_MANIFEST,
    )

    eligible = manifest[
        (manifest["label"] == 1)
        & (
            manifest["localization_eligible"]
            .astype(str)
            .str.lower()
            .eq("true")
        )
    ].copy()

    eligible = eligible.sort_values(
        "image_id",
    ).reset_index(drop=True)

    selected = eligible.head(
        NUMBER_OF_VALIDATION_IMAGES,
    ).copy()

    return selected


def load_frozen_model() -> torch.nn.Module:
    model = create_resnet18_classifier(
        num_classes=2,
        pretrained=False,
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
    )

    model.eval()

    return model


def resolve_target_layer(
    model: torch.nn.Module,
    layer_name: str,
) -> torch.nn.Module:
    parts = layer_name.split(".")

    module: torch.nn.Module = model

    for part in parts:
        if part.isdigit():
            module = module[int(part)]
        else:
            module = getattr(module, part)

    return module


def load_preprocessed_sample(
    dataset: NoduleDataset,
    image_id: str,
) -> dict:
    matches = dataset.df.index[
        dataset.df["image_id"] == image_id
    ].tolist()

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one validation row for {image_id}, "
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


def load_expert_mask(
    image_id: str,
) -> np.ndarray:
    mask_path = MASK_DIR / image_id

    with Image.open(mask_path) as mask:
        mask = mask.convert("L")

        mask_array = np.array(mask)

        return (
            mask_array > 0
        ).astype(np.uint8)


def save_overlay_figure(
    output_path: Path,
    display_image: np.ndarray,
    expert_mask: np.ndarray,
    normalized_resized_cam: np.ndarray,
    image_id: str,
    patient_id: str,
    layer_name: str,
    target_class: int,
) -> None:
    resized_normalized = _normalize_cam_for_display(
        normalized_resized_cam,
    )

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(16, 4),
    )

    axes[0].imshow(
        display_image,
        cmap="gray",
    )
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(
        expert_mask,
        cmap="gray",
    )
    axes[1].set_title("Expert Mask")
    axes[1].axis("off")

    axes[2].imshow(
        display_image,
        cmap="gray",
    )
    axes[2].imshow(
        resized_normalized,
        cmap="jet",
        alpha=0.45,
    )
    axes[2].set_title("Grad-CAM Overlay")
    axes[2].axis("off")

    axes[3].imshow(
        display_image,
        cmap="gray",
    )
    axes[3].imshow(
        expert_mask,
        cmap="Reds",
        alpha=0.35,
    )
    axes[3].imshow(
        resized_normalized,
        cmap="jet",
        alpha=0.35,
    )
    axes[3].set_title("Expert Mask + Grad-CAM")
    axes[3].axis("off")

    fig.suptitle(
        f"{image_id} | Patient: {patient_id} | "
        f"Layer: {layer_name} | Target class: {target_class}",
        fontsize=11,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_layer_comparison_figure(
    output_path: Path,
    display_image: np.ndarray,
    expert_mask: np.ndarray,
    layer_cams: dict[str, np.ndarray],
    image_id: str,
    patient_id: str,
    target_class: int,
) -> None:
    layer_names = list(layer_cams.keys())

    fig, axes = plt.subplots(
        2,
        len(layer_names),
        figsize=(5 * len(layer_names), 8),
    )

    for column, layer_name in enumerate(layer_names):
        cam = _normalize_cam_for_display(
            layer_cams[layer_name],
        )

        axes[0, column].imshow(
            display_image,
            cmap="gray",
        )
        axes[0, column].imshow(
            cam,
            cmap="jet",
            alpha=0.45,
        )
        axes[0, column].set_title(
            f"{layer_name}\nGrad-CAM Overlay"
        )
        axes[0, column].axis("off")

        axes[1, column].imshow(
            display_image,
            cmap="gray",
        )
        axes[1, column].imshow(
            expert_mask,
            cmap="Reds",
            alpha=0.35,
        )
        axes[1, column].imshow(
            cam,
            cmap="jet",
            alpha=0.35,
        )
        axes[1, column].set_title(
            f"{layer_name}\nExpert + Grad-CAM"
        )
        axes[1, column].axis("off")

    fig.suptitle(
        f"{image_id} | Patient: {patient_id} | "
        f"Target class: {target_class} | "
        "Candidate layer comparison",
        fontsize=12,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)


def _normalize_cam_for_display(
    cam: np.ndarray,
) -> np.ndarray:
    cam = cam.astype(np.float32)

    cam_min = cam.min()
    cam_max = cam.max()

    if cam_max - cam_min < 1e-8:
        return np.zeros_like(cam)

    return (cam - cam_min) / (cam_max - cam_min)


def main() -> None:
    args = parse_args()

    EXPLANATIONS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_images = select_validation_images()

    selected_images.to_csv(
        EXPLANATIONS_DIR / "selected_validation_images.csv",
        index=False,
    )

    dataset = NoduleDataset(
        manifest_path=VAL_MANIFEST,
        project_root=PROJECT_ROOT,
    )

    model = load_frozen_model()

    summary_rows = []

    print(
        "\n=== VALIDATION GRAD-CAM LAYER COMPARISON ===\n"
    )

    print(
        f"Target class: {args.target_class} "
        f"({TARGET_CLASS_POLICY_NOTE})"
    )

    print(
        f"Validation images: {len(selected_images)}"
    )

    for _, row in selected_images.iterrows():
        image_id = row["image_id"]
        patient_id = row["patient_id"]
        image_path = PROJECT_ROOT / row["image_path"]

        sample = load_preprocessed_sample(
            dataset,
            image_id,
        )
        image_tensor = sample["image"]

        display_image = load_display_image(
            image_path,
        )
        expert_mask = load_expert_mask(
            image_id,
        )

        image_output_dir = (
            EXPLANATIONS_DIR / image_id
        )
        image_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        figure_output_dir = (
            FIGURES_DIR / image_id
        )
        figure_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(
            image_output_dir / "original_image.npy",
            display_image,
        )
        Image.fromarray(
            display_image.astype(np.uint8),
            mode="L",
        ).save(
            image_output_dir / "original_image.png",
        )

        np.save(
            image_output_dir / "expert_mask.npy",
            expert_mask,
        )
        Image.fromarray(
            (expert_mask * 255).astype(np.uint8),
            mode="L",
        ).save(
            image_output_dir / "expert_mask.png",
        )

        layer_resized_cams = {}

        for layer_name in CANDIDATE_LAYERS:
            target_layer = resolve_target_layer(
                model,
                layer_name,
            )

            result = compute_gradcam(
                model=model,
                image_tensor=image_tensor,
                target_class=args.target_class,
                target_layer=target_layer,
                resize_to_input=True,
            )

            layer_output_dir = (
                image_output_dir / layer_name.replace(".", "_")
            )
            layer_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            raw_cam = result["raw_cam"].cpu().numpy()
            normalized_cam = (
                result["normalized_cam"].cpu().numpy()
            )
            resized_cam = (
                result["resized_cam"].cpu().numpy()
            )

            np.save(
                layer_output_dir / "raw_cam.npy",
                raw_cam,
            )
            np.save(
                layer_output_dir / "normalized_cam.npy",
                normalized_cam,
            )
            np.save(
                layer_output_dir / "resized_cam.npy",
                resized_cam,
            )

            metadata = {
                "image_id": image_id,
                "patient_id": patient_id,
                "target_class": args.target_class,
                "target_class_policy_note":
                    TARGET_CLASS_POLICY_NOTE,
                "target_layer": layer_name,
                "target_layer_status":
                    "candidate_not_final_frozen_layer",
                "target_score": result["target_score"],
                "raw_cam_shape": list(raw_cam.shape),
                "normalized_cam_shape": list(
                    normalized_cam.shape
                ),
                "resized_cam_shape": list(
                    resized_cam.shape
                ),
                "input_resolution": [
                    IMAGE_SIZE,
                    IMAGE_SIZE,
                ],
                "preprocessing": (
                    "grayscale_to_3_channels;"
                    "resize_224;"
                    "to_tensor;"
                    "imagenet_normalization"
                ),
                "manifest": str(
                    VAL_MANIFEST.relative_to(
                        PROJECT_ROOT,
                    )
                ),
                "mask_source": str(
                    (MASK_DIR / image_id).relative_to(
                        PROJECT_ROOT,
                    )
                ),
            }

            with open(
                layer_output_dir / "metadata.json",
                "w",
                encoding="utf-8",
            ) as metadata_file:
                json.dump(
                    metadata,
                    metadata_file,
                    indent=2,
                )

            save_overlay_figure(
                figure_output_dir
                / f"{layer_name.replace('.', '_')}_overlay.png",
                display_image=display_image,
                expert_mask=expert_mask,
                normalized_resized_cam=resized_cam,
                image_id=image_id,
                patient_id=patient_id,
                layer_name=layer_name,
                target_class=args.target_class,
            )

            layer_resized_cams[layer_name] = resized_cam

            summary_rows.append(
                {
                    **metadata,
                    "raw_cam_path": str(
                        (
                            layer_output_dir / "raw_cam.npy"
                        ).relative_to(PROJECT_ROOT)
                    ),
                    "normalized_cam_path": str(
                        (
                            layer_output_dir
                            / "normalized_cam.npy"
                        ).relative_to(PROJECT_ROOT)
                    ),
                    "resized_cam_path": str(
                        (
                            layer_output_dir
                            / "resized_cam.npy"
                        ).relative_to(PROJECT_ROOT)
                    ),
                    "overlay_figure_path": str(
                        (
                            figure_output_dir
                            / f"{layer_name.replace('.', '_')}_overlay.png"
                        ).relative_to(PROJECT_ROOT)
                    ),
                }
            )

            print(
                f"[{image_id}] saved layer {layer_name}"
            )

        save_layer_comparison_figure(
            FIGURES_DIR
            / f"{image_id}_candidate_layer_comparison.png",
            display_image=display_image,
            expert_mask=expert_mask,
            layer_cams=layer_resized_cams,
            image_id=image_id,
            patient_id=patient_id,
            target_class=args.target_class,
        )

    pd.DataFrame(summary_rows).to_csv(
        EXPLANATIONS_DIR / "comparison_summary.csv",
        index=False,
    )

    print(
        "\n[PASS] Validation-only Grad-CAM layer comparison "
        "outputs saved."
    )

    print(
        f"\nExplanations: {EXPLANATIONS_DIR}"
    )

    print(
        f"Figures: {FIGURES_DIR}"
    )


if __name__ == "__main__":
    main()
