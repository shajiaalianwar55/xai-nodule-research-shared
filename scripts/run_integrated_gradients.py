from pathlib import Path
import argparse
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer


CHECKPOINT_SHA256 = (
    "ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528"
)


def main():

    parser = argparse.ArgumentParser(
        description="Generate an Integrated Gradients explanation."
    )

    parser.add_argument(
        "--image-id",
        required=True,
        help="Image filename, for example LIDC-IDRI-0010-0.png",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
        help="Dataset split containing the image.",
    )

    parser.add_argument(
        "--target-class",
        type=int,
        choices=[0, 1],
        default=1,
        help="Class to explain. Class 1 = nodule present.",
    )

    args = parser.parse_args()


    # --------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------

    manifest_path = (
        PROJECT_ROOT
        / "data_manifests"
        / f"{args.split}_manifest.csv"
    )

    dataset = NoduleDataset(
        manifest_path=manifest_path,
        project_root=PROJECT_ROOT,
    )


    sample = None

    for i in range(len(dataset)):

        candidate = dataset[i]

        if candidate["image_id"] == args.image_id:
            sample = candidate
            break


    if sample is None:
        raise ValueError(
            f"Image '{args.image_id}' was not found "
            f"in the {args.split} manifest."
        )


    image = sample["image"].unsqueeze(0)


    # --------------------------------------------------
    # LOAD FROZEN RESNET18
    # --------------------------------------------------

    model = create_resnet18_classifier(
        num_classes=2,
        pretrained=False,
    )

    checkpoint_path = (
        PROJECT_ROOT
        / "outputs"
        / "checkpoints"
        / "best_model_checkpoint.pt"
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


    # --------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------

    with torch.no_grad():

        logits = model(image)

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        predicted_class = int(
            torch.argmax(
                logits,
                dim=1,
            ).item()
        )

        positive_probability = float(
            probabilities[0, 1]
        )


    # --------------------------------------------------
    # TRUE BLACK BASELINE
    # --------------------------------------------------

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(1, 3, 1, 1)

    black_baseline = (
        torch.zeros_like(image) - mean
    ) / std


    # --------------------------------------------------
    # RUN INTEGRATED GRADIENTS
    # --------------------------------------------------

    explainer = IntegratedGradientsExplainer(
        model=model,
        steps=100,
    )

    result = explainer.explain(
        input_tensor=image,
        target_class=args.target_class,
        baseline=black_baseline,
        baseline_name="black_image",
    )


    raw_map = result[
        "raw_map"
    ].numpy()

    standardized_map = result[
        "standardized_map"
    ].numpy()


    # --------------------------------------------------
    # OUTPUT DIRECTORY
    # --------------------------------------------------

    image_stem = Path(
        args.image_id
    ).stem

    output_dir = (
        PROJECT_ROOT
        / "outputs"
        / "explanations"
        / "integrated_gradients"
        / image_stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------
    # SAVE NUMERICAL MAPS
    # --------------------------------------------------

    np.save(
        output_dir / "raw_attribution.npy",
        raw_map,
    )

    np.save(
        output_dir / "standardized_map.npy",
        standardized_map,
    )


    # --------------------------------------------------
    # RESTORE CT IMAGE FOR DISPLAY
    # --------------------------------------------------

    restored = (
        image * std + mean
    )

    display_image = (
        restored[0]
        .mean(dim=0)
        .clamp(0, 1)
        .numpy()
    )


    # --------------------------------------------------
    # SAVE OVERLAY
    # --------------------------------------------------

    plt.figure(
        figsize=(6, 6)
    )

    plt.imshow(
        display_image,
        cmap="gray",
    )

    plt.imshow(
        standardized_map,
        cmap="jet",
        alpha=0.5,
    )

    plt.axis("off")

    plt.title(
        f"Integrated Gradients\n{args.image_id}"
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "overlay.png",
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


    # --------------------------------------------------
    # SAVE METADATA
    # --------------------------------------------------

    metadata = {
        "image_id": args.image_id,
        "patient_id": sample["patient_id"],
        "true_label": int(sample["label"]),
        "predicted_class": predicted_class,
        "positive_probability":
            positive_probability,
        "target_class": args.target_class,

        "method": "integrated_gradients",
        "steps": 100,
        "integration_method": "right_riemann",
        "baseline": "black_image",
        "sign_rule": "positive_only",
        "channel_aggregation": "sum",
        "normalization": "divide_by_max",

        "runtime_seconds":
            result["runtime_seconds"],

        "checkpoint_sha256":
            CHECKPOINT_SHA256,
    }


    with open(
        output_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metadata,
            f,
            indent=2,
        )


    # --------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------

    print(
        "\n=== INTEGRATED GRADIENTS COMPLETE ==="
    )

    print(
        "Image:",
        args.image_id,
    )

    print(
        "True label:",
        int(sample["label"]),
    )

    print(
        "Predicted class:",
        predicted_class,
    )

    print(
        "Positive probability:",
        positive_probability,
    )

    print(
        "Target class explained:",
        args.target_class,
    )

    print(
        "Runtime:",
        result["runtime_seconds"],
        "seconds",
    )

    print(
        "\nOutputs saved to:"
    )

    print(
        output_dir
    )


if __name__ == "__main__":
    main()