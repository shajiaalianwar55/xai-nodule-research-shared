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
    threshold_map,
    iou_score,
    dice_score,
)


SEED = 42
NUM_PATIENTS = 20
TARGET_CLASS = 1
IG_STEPS = 100

random.seed(SEED)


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


# Select one image from each of 20 different patients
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


# Frozen Grad-CAM layer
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
# CANDIDATE THRESHOLDS
# --------------------------------------------------

thresholds = np.arange(
    0.10,
    0.91,
    0.05,
)

generated_maps = []


print(
    "\n=== SHARED THRESHOLD SELECTION ==="
)

print(
    "Validation patients:",
    NUM_PATIENTS,
)

print(
    "Target class:",
    TARGET_CLASS,
)


# --------------------------------------------------
# GENERATE BOTH EXPLANATIONS ON SAME CASES
# --------------------------------------------------

for case_number, (_, row) in enumerate(
    selected.iterrows(),
    start=1,
):

    image_id = row["image_id"]

    sample = dataset_index[
        image_id
    ]

    image = sample[
        "image"
    ].unsqueeze(0)


    # ----------------------------------------------
    # EXPERT MASK
    # ----------------------------------------------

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

    ig_explainer = (
        IntegratedGradientsExplainer(
            model=model,
            steps=IG_STEPS,
        )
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

        "ig_map":
            ig_map,

        "gradcam_map":
            gradcam_map,
    })


    print(
        f"[{case_number}/{NUM_PATIENTS}] "
        f"{image_id}"
    )


# --------------------------------------------------
# TEST EVERY THRESHOLD
# --------------------------------------------------

rows = []


for threshold in thresholds:

    for case in generated_maps:

        expert_mask = case[
            "expert_mask"
        ]

        for method in [
            "integrated_gradients",
            "gradcam",
        ]:

            if method == "integrated_gradients":
                attribution = case[
                    "ig_map"
                ]

            else:
                attribution = case[
                    "gradcam_map"
                ]


            predicted_mask = threshold_map(
                attribution,
                threshold=float(
                    threshold
                ),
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
                "threshold":
                    float(threshold),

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
        "threshold",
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
# SHARED THRESHOLD SCORE
#
# Average the two methods' mean Dice scores.
# This avoids optimizing a separate threshold
# specifically for either method.
# --------------------------------------------------

shared_summary = (
    method_summary
    .groupby(
        "threshold"
    )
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

best_threshold = float(
    best_row[
        "threshold"
    ]
)


print(
    "\n=== SHARED THRESHOLD SUMMARY ==="
)

print(
    shared_summary.to_string(
        index=False
    )
)


print(
    "\n=== SELECTED SHARED THRESHOLD ==="
)

print(
    "Threshold:",
    best_threshold,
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
    "\nMethod performance at selected threshold:"
)

print(
    method_summary[
        method_summary[
            "threshold"
        ] == best_threshold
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
    / "validation_threshold_method_summary.csv",
    index=False,
)

shared_summary.to_csv(
    output_dir
    / "validation_shared_threshold_summary.csv",
    index=False,
)


print(
    "\n[PASS] Shared threshold selection complete."
)