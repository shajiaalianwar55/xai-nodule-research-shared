from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer
from src.explainers.gradcam import compute_gradcam

from src.evaluation.localization import (
    iou_score,
    dice_score,
)


SEED = 42
NUM_PATIENTS = 20
TARGET_CLASS = 1
IG_STEPS = 100

random.seed(SEED)


# --------------------------------------------------
# CANDIDATE SHARED PIXEL FRACTIONS
#
# Example:
# 0.05 = keep the top 5% most important pixels
# --------------------------------------------------

fractions = [
    0.005,
    0.010,
    0.015,
    0.020,
    0.025,
    0.030,
    0.040,
]


# --------------------------------------------------
# HELPER: KEEP EXACTLY TOP X% OF PIXELS
# --------------------------------------------------

def top_fraction_mask(
    attribution_map: np.ndarray,
    fraction: float,
) -> np.ndarray:

    flat = attribution_map.flatten()

    # If the explanation contains no positive
    # attribution, return an empty mask.
    if np.max(flat) <= 0:
        return np.zeros_like(
            attribution_map,
            dtype=bool,
        )

    number_of_pixels = flat.size

    k = max(
        1,
        int(
            np.ceil(
                fraction
                * number_of_pixels
            )
        ),
    )

    # Stable sorting gives deterministic behavior
    # even when some values are tied.
    indices = np.argsort(
        -flat,
        kind="stable",
    )[:k]

    binary_flat = np.zeros(
        number_of_pixels,
        dtype=bool,
    )

    binary_flat[
        indices
    ] = True

    return binary_flat.reshape(
        attribution_map.shape
    )


# --------------------------------------------------
# VALIDATION CASES ONLY
# --------------------------------------------------

manifest = pd.read_csv(
    PROJECT_ROOT
    / "data_manifests"
    / "val_manifest.csv"
)

eligible = manifest[
    (manifest["label"] == 1)
    & (manifest["localization_eligible"] == True)
].copy()


patients = sorted(
    eligible["patient_id"].unique()
)

selected_patients = random.sample(
    patients,
    NUM_PATIENTS,
)

selected_rows = []

for patient_id in selected_patients:

    patient_rows = eligible[
        eligible["patient_id"] == patient_id
    ]

    row = patient_rows.sample(
        n=1,
        random_state=SEED,
    ).iloc[0]

    selected_rows.append(row)

selected = pd.DataFrame(
    selected_rows
)


# --------------------------------------------------
# DATASET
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
# FROZEN MODEL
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

gradcam_target_layer = model.layer4


# --------------------------------------------------
# TRUE BLACK IG BASELINE
# --------------------------------------------------

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


# --------------------------------------------------
# GENERATE BOTH METHODS ON SAME VALIDATION CASES
# --------------------------------------------------

generated_maps = []


print(
    "\n=== SHARED TOP-FRACTION SELECTION ==="
)

print(
    "Validation patients:",
    NUM_PATIENTS,
)

print(
    "Target class:",
    TARGET_CLASS,
)


for case_number, (_, row) in enumerate(
    selected.iterrows(),
    start=1,
):

    image_id = row[
        "image_id"
    ]

    sample = dataset_index[
        image_id
    ]

    image = sample[
        "image"
    ].unsqueeze(0)


    # Expert mask
    mask_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "masks"
        / image_id
    )

    expert_mask = (
        np.array(
            Image.open(
                mask_path
            ).convert("L")
        ) > 0
    )


    # ----------------------------------------------
    # INTEGRATED GRADIENTS
    # ----------------------------------------------

    black_baseline = (
        torch.zeros_like(image)
        - mean
    ) / std

    ig_explainer = IntegratedGradientsExplainer(
        model=model,
        steps=IG_STEPS,
    )

    ig_result = ig_explainer.explain(
        input_tensor=image,
        target_class=TARGET_CLASS,
        baseline=black_baseline,
        baseline_name="black_image",
    )

    ig_map = (
        ig_result[
            "standardized_map"
        ]
        .numpy()
    )


    # ----------------------------------------------
    # GRAD-CAM
    # ----------------------------------------------

    gradcam_result = compute_gradcam(
        model=model,
        image_tensor=image,
        target_class=TARGET_CLASS,
        target_layer=gradcam_target_layer,
        resize_to_input=True,
    )

    gradcam_map = (
        gradcam_result[
            "resized_cam"
        ]
        .detach()
        .cpu()
        .numpy()
    )


    generated_maps.append({
        "image_id":
            image_id,

        "patient_id":
            row["patient_id"],

        "expert_mask":
            expert_mask,

        "integrated_gradients":
            ig_map,

        "gradcam":
            gradcam_map,
    })


    print(
        f"[{case_number}/{NUM_PATIENTS}] "
        f"{image_id}"
    )


# --------------------------------------------------
# TEST EACH SHARED TOP-FRACTION RULE
# --------------------------------------------------

rows = []


for fraction in fractions:

    for case in generated_maps:

        expert_mask = case[
            "expert_mask"
        ]

        for method in [
            "gradcam",
            "integrated_gradients",
        ]:

            attribution_map = case[
                method
            ]

            predicted_mask = (
                top_fraction_mask(
                    attribution_map,
                    fraction,
                )
            )

            dice = dice_score(
                predicted_mask,
                expert_mask,
            )

            iou = iou_score(
                predicted_mask,
                expert_mask,
            )

            rows.append({
                "fraction":
                    fraction,

                "percent_pixels":
                    fraction * 100,

                "method":
                    method,

                "image_id":
                    case["image_id"],

                "dice":
                    dice,

                "iou":
                    iou,
            })


results = pd.DataFrame(
    rows
)


# --------------------------------------------------
# METHOD-SPECIFIC SUMMARY
# --------------------------------------------------

method_summary = (
    results
    .groupby([
        "fraction",
        "percent_pixels",
        "method",
    ])
    .agg(
        mean_dice=(
            "dice",
            "mean",
        ),
        mean_iou=(
            "iou",
            "mean",
        ),
    )
    .reset_index()
)


# --------------------------------------------------
# SHARED SCORE
#
# Average Grad-CAM and IG performance so neither
# method receives its own optimized sparsity rule.
# --------------------------------------------------

shared_summary = (
    method_summary
    .groupby([
        "fraction",
        "percent_pixels",
    ])
    .agg(
        shared_mean_dice=(
            "mean_dice",
            "mean",
        ),
        shared_mean_iou=(
            "mean_iou",
            "mean",
        ),
    )
    .reset_index()
)


best_row = shared_summary.loc[
    shared_summary[
        "shared_mean_dice"
    ].idxmax()
]

best_fraction = float(
    best_row["fraction"]
)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print(
    "\n=== SHARED TOP-FRACTION SUMMARY ==="
)

print(
    shared_summary.to_string(
        index=False
    )
)


print(
    "\n=== SELECTED SHARED TOP FRACTION ==="
)

print(
    "Fraction:",
    best_fraction,
)

print(
    "Top pixels:",
    f"{best_fraction * 100:.1f}%",
)

print(
    "Shared mean Dice:",
    float(
        best_row[
            "shared_mean_dice"
        ]
    ),
)

print(
    "Shared mean IoU:",
    float(
        best_row[
            "shared_mean_iou"
        ]
    ),
)


print(
    "\nMethod performance at selected fraction:"
)

print(
    method_summary[
        method_summary[
            "fraction"
        ] == best_fraction
    ].to_string(
        index=False
    )
)


# --------------------------------------------------
# SAVE VALIDATION RESULTS
# --------------------------------------------------

output_dir = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


method_summary.to_csv(
    output_dir
    / "validation_top_fraction_method_summary.csv",
    index=False,
)

shared_summary.to_csv(
    output_dir
    / "validation_shared_top_fraction_summary.csv",
    index=False,
)


print(
    "\n[PASS] Shared top-fraction selection complete."
)