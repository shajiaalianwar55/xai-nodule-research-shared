from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier

from src.evaluation.faithfulness import (
    mask_input_pixels,
    class_probability,
    confidence_drop,
)


SEED = 42
RANDOM_REPEATS = 10
TARGET_CLASS = 1

rng = np.random.default_rng(SEED)


# --------------------------------------------------
# LOAD EXISTING XAI DELETION RESULTS
# --------------------------------------------------

xai_results_path = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
    / "validation_faithfulness_curves.csv"
)

xai_results = pd.read_csv(
    xai_results_path
)

# Ignore the original, unmasked fraction 0 rows.
xai_removed = xai_results[
    xai_results["fraction_removed"] > 0
].copy()


image_ids = sorted(
    xai_removed["image_id"].unique()
)

fractions = sorted(
    xai_removed["fraction_removed"].unique()
)


print("\n=== FAITHFULNESS RANDOM CONTROL ===")

print(
    "Validation images:",
    len(image_ids),
)

print(
    "Random repeats per fraction:",
    RANDOM_REPEATS,
)

print(
    "Fractions:",
    fractions,
)


# --------------------------------------------------
# LOAD VALIDATION DATASET
# --------------------------------------------------

dataset = NoduleDataset(
    manifest_path=PROJECT_ROOT
    / "data_manifests"
    / "val_manifest.csv",
    project_root=PROJECT_ROOT,
)

dataset_index = {}

for i in range(len(dataset)):

    sample = dataset[i]

    dataset_index[
        sample["image_id"]
    ] = sample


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
# IMAGENET NORMALIZATION
# --------------------------------------------------

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


random_rows = []


# --------------------------------------------------
# RANDOM DELETION CONTROL
# --------------------------------------------------

for case_number, image_id in enumerate(
    image_ids,
    start=1,
):

    sample = dataset_index[
        image_id
    ]

    image = sample[
        "image"
    ].unsqueeze(0)


    original_probability = class_probability(
        model=model,
        image_tensor=image,
        target_class=TARGET_CLASS,
    )


    # Candidate replacement tensors
    replacements = {
        "black_image": (
            torch.zeros_like(image)
            - mean
        ) / std,

        "normalized_zero":
            torch.zeros_like(image),

        "blurred_image":
            TF.gaussian_blur(
                image,
                kernel_size=[31, 31],
                sigma=[10.0, 10.0],
            ),
    }


    height, width = image.shape[-2:]

    total_pixels = (
        height * width
    )


    for fraction in fractions:

        number_to_remove = max(
            1,
            int(
                np.ceil(
                    fraction
                    * total_pixels
                )
            ),
        )


        # Generate the random masks once.
        # The exact same masks are then used for
        # all replacement types.
        random_masks = []

        for _ in range(
            RANDOM_REPEATS
        ):

            selected_indices = rng.choice(
                total_pixels,
                size=number_to_remove,
                replace=False,
            )

            mask_flat = np.zeros(
                total_pixels,
                dtype=bool,
            )

            mask_flat[
                selected_indices
            ] = True

            random_mask = mask_flat.reshape(
                height,
                width,
            )

            random_masks.append(
                random_mask
            )


        for (
            replacement_name,
            replacement_tensor,
        ) in replacements.items():

            for repeat_number, random_mask in enumerate(
                random_masks,
                start=1,
            ):

                masked_image = mask_input_pixels(
                    image_tensor=image,
                    pixel_mask=random_mask,
                    replacement_tensor=replacement_tensor,
                )

                masked_probability = class_probability(
                    model=model,
                    image_tensor=masked_image,
                    target_class=TARGET_CLASS,
                )

                drop = confidence_drop(
                    original_probability=
                        original_probability,

                    masked_probability=
                        masked_probability,
                )

                random_rows.append({
                    "image_id":
                        image_id,

                    "replacement":
                        replacement_name,

                    "fraction_removed":
                        float(fraction),

                    "repeat":
                        repeat_number,

                    "random_confidence_drop":
                        drop,
                })


    print(
        f"[{case_number}/{len(image_ids)}] "
        f"{image_id}"
    )


# --------------------------------------------------
# AVERAGE RANDOM CONTROL PER IMAGE
# --------------------------------------------------

random_results = pd.DataFrame(
    random_rows
)


random_mean = (
    random_results
    .groupby([
        "image_id",
        "replacement",
        "fraction_removed",
    ])
    .agg(
        mean_random_drop=(
            "random_confidence_drop",
            "mean",
        ),
    )
    .reset_index()
)


# --------------------------------------------------
# COMPARE EACH XAI METHOD AGAINST RANDOM
# --------------------------------------------------

comparison = xai_removed.merge(
    random_mean,
    on=[
        "image_id",
        "replacement",
        "fraction_removed",
    ],
    how="inner",
)


comparison[
    "xai_over_random_advantage"
] = (
    comparison[
        "confidence_drop"
    ]
    - comparison[
        "mean_random_drop"
    ]
)


# --------------------------------------------------
# OVERALL CURVE SUMMARY
# --------------------------------------------------

overall_summary = (
    comparison
    .groupby([
        "replacement",
        "method",
    ])
    .agg(
        mean_xai_drop=(
            "confidence_drop",
            "mean",
        ),

        mean_random_drop=(
            "mean_random_drop",
            "mean",
        ),

        mean_xai_over_random_advantage=(
            "xai_over_random_advantage",
            "mean",
        ),
    )
    .reset_index()
)


print(
    "\n=== OVERALL RANDOM CONTROL SUMMARY ==="
)

print(
    overall_summary.to_string(
        index=False
    )
)


# --------------------------------------------------
# 20% ENDPOINT SUMMARY
# --------------------------------------------------

endpoint = comparison[
    np.isclose(
        comparison[
            "fraction_removed"
        ],
        0.20,
    )
].copy()


endpoint_summary = (
    endpoint
    .groupby([
        "replacement",
        "method",
    ])
    .agg(
        mean_xai_drop=(
            "confidence_drop",
            "mean",
        ),

        mean_random_drop=(
            "mean_random_drop",
            "mean",
        ),

        mean_xai_over_random_advantage=(
            "xai_over_random_advantage",
            "mean",
        ),
    )
    .reset_index()
)


print(
    "\n=== 20% RANDOM CONTROL SUMMARY ==="
)

print(
    endpoint_summary.to_string(
        index=False
    )
)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output_dir = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)

random_results.to_csv(
    output_dir
    / "validation_faithfulness_random_runs.csv",
    index=False,
)

comparison.to_csv(
    output_dir
    / "validation_faithfulness_random_comparison.csv",
    index=False,
)

overall_summary.to_csv(
    output_dir
    / "validation_faithfulness_random_summary.csv",
    index=False,
)


print(
    "\n[PASS] Random deletion control complete."
)