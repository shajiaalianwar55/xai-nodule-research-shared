from pathlib import Path
import sys

import pandas as pd
import torch
import torchvision.transforms.functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer


# --------------------------------------------------
# LOAD VALIDATION DATA
# --------------------------------------------------

dataset = NoduleDataset(
    manifest_path=PROJECT_ROOT / "data_manifests" / "val_manifest.csv",
    project_root=PROJECT_ROOT,
)

manifest = pd.read_csv(
    PROJECT_ROOT / "data_manifests" / "val_manifest.csv"
)

# Use only positive validation images with valid masks
eligible_ids = set(
    manifest[
        (manifest["label"] == 1)
        & (manifest["localization_eligible"] == True)
    ]["image_id"]
)


# --------------------------------------------------
# LOAD FROZEN MODEL
# --------------------------------------------------

model = create_resnet18_classifier(
    num_classes=2,
    pretrained=False,
)

checkpoint = torch.load(
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "best_model_checkpoint.pt",
    map_location="cpu",
    weights_only=False,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()


# --------------------------------------------------
# IMAGENET NORMALIZATION VALUES
# --------------------------------------------------

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


# --------------------------------------------------
# SELECT 5 ELIGIBLE VALIDATION IMAGES
# --------------------------------------------------

samples = []

for i in range(len(dataset)):
    sample = dataset[i]

    if sample["image_id"] in eligible_ids:
        samples.append(sample)

    if len(samples) == 5:
        break


print("\n=== IG BASELINE COMPARISON ===")
print("Validation images:", len(samples))
print("Integration steps: 100")


results = []


# --------------------------------------------------
# RUN BASELINE COMPARISON
# --------------------------------------------------

for sample in samples:

    image = sample["image"].unsqueeze(0)

    with torch.no_grad():
        output = model(image)

        target_class = int(
            torch.argmax(output, dim=1).item()
        )

        input_score = model(image)[
            0,
            target_class
        ]

    # ----------------------------------------------
    # BASELINE 1: ZERO IN NORMALIZED SPACE
    # ----------------------------------------------

    zero_baseline = torch.zeros_like(image)

    # ----------------------------------------------
    # BASELINE 2: TRUE BLACK IMAGE
    #
    # Pixel value 0 transformed through the same
    # ImageNet normalization used by the classifier.
    # ----------------------------------------------

    black_baseline = (
        torch.zeros_like(image) - mean
    ) / std

    # ----------------------------------------------
    # BASELINE 3: BLURRED VERSION OF INPUT
    # ----------------------------------------------

    blurred_baseline = TF.gaussian_blur(
        image,
        kernel_size=[31, 31],
        sigma=[10.0, 10.0],
    )

    baselines = {
        "normalized_zero": zero_baseline,
        "black_image": black_baseline,
        "blurred_image": blurred_baseline,
    }

    print(
        "\nImage:",
        sample["image_id"]
    )

    for baseline_name, baseline in baselines.items():

        with torch.no_grad():

            baseline_score = model(
                baseline
            )[0, target_class]

        score_difference = (
            input_score - baseline_score
        ).cpu()

        explainer = IntegratedGradientsExplainer(
            model=model,
            steps=100,
        )

        result = explainer.explain(
            input_tensor=image,
            target_class=target_class,
            baseline=baseline,
        )

        attribution_sum = (
            result["raw_map"].sum()
        )

        absolute_error = torch.abs(
            attribution_sum
            - score_difference
        )

        relative_error = (
            absolute_error
            / (
                torch.abs(score_difference)
                + 1e-8
            )
        )

        results.append({
            "image_id":
                sample["image_id"],

            "baseline":
                baseline_name,

            "target_class":
                target_class,

            "score_difference":
                float(score_difference),

            "attribution_sum":
                float(attribution_sum),

            "relative_error":
                float(relative_error),

            "runtime_seconds":
                result["runtime_seconds"],
        })

        print(
            f"  {baseline_name}: "
            f"error={float(relative_error):.4f}, "
            f"runtime={result['runtime_seconds']:.2f}s"
        )


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

df = pd.DataFrame(results)

print("\n=== BASELINE SUMMARY ===")

summary = df.groupby(
    "baseline"
).agg(
    mean_relative_error=(
        "relative_error",
        "mean",
    ),
    median_relative_error=(
        "relative_error",
        "median",
    ),
    mean_runtime_seconds=(
        "runtime_seconds",
        "mean",
    ),
)

print(summary)

print(
    "\n[PASS] IG baseline comparison complete."
)