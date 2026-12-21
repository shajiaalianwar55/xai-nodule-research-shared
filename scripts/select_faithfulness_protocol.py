from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer
from src.explainers.gradcam import compute_gradcam

from src.evaluation.faithfulness import deletion_curve


SEED = 42
NUM_PATIENTS = 20
TARGET_CLASS = 1
IG_STEPS = 100

DELETION_FRACTIONS = [
    0.01,
    0.025,
    0.05,
    0.10,
    0.20,
]

random.seed(SEED)


# --------------------------------------------------
# LOAD VALIDATION DATA
# --------------------------------------------------

manifest = pd.read_csv(
    PROJECT_ROOT
    / "data_manifests"
    / "val_manifest.csv"
)

# Use positive validation images.
eligible = manifest[
    manifest["label"] == 1
].copy()


# --------------------------------------------------
# SELECT ONE IMAGE FROM EACH OF 10 PATIENTS
# --------------------------------------------------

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

gradcam_target_layer = model.layer4


# --------------------------------------------------
# IMAGENET NORMALIZATION
# --------------------------------------------------

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


rows = []


print(
    "\n=== FAITHFULNESS PROTOCOL VALIDATION ==="
)

print(
    "Validation patients:",
    NUM_PATIENTS,
)

print(
    "Deletion fractions:",
    DELETION_FRACTIONS,
)


# --------------------------------------------------
# RUN BOTH METHODS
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


    # Only use images the frozen classifier
    # actually predicts as class 1.
    with torch.no_grad():

        logits = model(image)

        predicted_class = int(
            torch.argmax(
                logits,
                dim=1,
            ).item()
        )

    if predicted_class != TARGET_CLASS:

        print(
            f"[SKIP] {image_id}: "
            f"predicted class {predicted_class}"
        )

        continue


    # --------------------------------------------------
    # CREATE EXPLANATIONS
    # --------------------------------------------------

    black_baseline = (
        torch.zeros_like(image)
        - mean
    ) / std


    # Integrated Gradients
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


    # Grad-CAM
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


    attribution_maps = {
        "integrated_gradients": ig_map,
        "gradcam": gradcam_map,
    }


    # --------------------------------------------------
    # CANDIDATE PIXEL REPLACEMENTS
    # --------------------------------------------------

    normalized_zero = torch.zeros_like(
        image
    )

    true_black = (
        torch.zeros_like(image)
        - mean
    ) / std

    blurred_image = TF.gaussian_blur(
        image,
        kernel_size=[31, 31],
        sigma=[10.0, 10.0],
    )

    replacements = {
        "black_image": true_black,
        "normalized_zero": normalized_zero,
        "blurred_image": blurred_image,
    }


    # --------------------------------------------------
    # DELETION CURVES
    # --------------------------------------------------

    for method, attribution_map in attribution_maps.items():

        for replacement_name, replacement in replacements.items():

            curve = deletion_curve(
                model=model,
                image_tensor=image,
                attribution_map=attribution_map,
                target_class=TARGET_CLASS,
                replacement_tensor=replacement,
                fractions=DELETION_FRACTIONS,
            )

            for point in curve:

                rows.append({
                    "image_id":
                        image_id,

                    "patient_id":
                        row["patient_id"],

                    "method":
                        method,

                    "replacement":
                        replacement_name,

                    "fraction_removed":
                        point[
                            "fraction_removed"
                        ],

                    "probability":
                        point[
                            "probability"
                        ],

                    "confidence_drop":
                        point[
                            "confidence_drop"
                        ],
                })


    print(
        f"[{case_number}/{NUM_PATIENTS}] "
        f"{image_id}"
    )


# --------------------------------------------------
# RESULTS
# --------------------------------------------------

results = pd.DataFrame(
    rows
)


# Exclude fraction 0 when summarizing final drops.
removed = results[
    results["fraction_removed"] > 0
].copy()


summary = (
    removed
    .groupby([
        "replacement",
        "method",
        "fraction_removed",
    ])
    .agg(
        mean_confidence_drop=(
            "confidence_drop",
            "mean",
        ),
        median_confidence_drop=(
            "confidence_drop",
            "median",
        ),
        mean_probability=(
            "probability",
            "mean",
        ),
    )
    .reset_index()
)


# --------------------------------------------------
# ENDPOINT SUMMARY AT 20% REMOVAL
# --------------------------------------------------

endpoint = summary[
    np.isclose(
        summary["fraction_removed"],
        0.20,
    )
].copy()


print(
    "\n=== 20% DELETION SUMMARY ==="
)

print(
    endpoint.to_string(
        index=False
    )
)


# --------------------------------------------------
# SIMPLE MONOTONICITY CHECK
# --------------------------------------------------

monotonic_rows = []

for (
    image_id,
    method,
    replacement
), group in results.groupby(
    [
        "image_id",
        "method",
        "replacement",
    ]
):

    group = group.sort_values(
        "fraction_removed"
    )

    probabilities = (
        group[
            "probability"
        ]
        .to_numpy()
    )

    # Fraction of consecutive deletion steps
    # where confidence stayed the same or fell.
    monotonic_steps = np.mean(
        np.diff(
            probabilities
        ) <= 1e-8
    )

    monotonic_rows.append({
        "image_id":
            image_id,

        "method":
            method,

        "replacement":
            replacement,

        "monotonic_fraction":
            monotonic_steps,
    })


monotonic_df = pd.DataFrame(
    monotonic_rows
)


monotonic_summary = (
    monotonic_df
    .groupby([
        "replacement",
        "method",
    ])
    .agg(
        mean_monotonic_fraction=(
            "monotonic_fraction",
            "mean",
        )
    )
    .reset_index()
)


print(
    "\n=== MONOTONICITY SUMMARY ==="
)

print(
    monotonic_summary.to_string(
        index=False
    )
)


# --------------------------------------------------
# SAVE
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


results.to_csv(
    output_dir
    / "validation_faithfulness_curves.csv",
    index=False,
)

summary.to_csv(
    output_dir
    / "validation_faithfulness_summary.csv",
    index=False,
)

monotonic_summary.to_csv(
    output_dir
    / "validation_faithfulness_monotonicity.csv",
    index=False,
)


print(
    "\n[PASS] Faithfulness protocol validation complete."
)