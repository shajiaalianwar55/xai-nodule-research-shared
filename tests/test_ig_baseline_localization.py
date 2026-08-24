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


SEED = 42
NUM_PATIENTS = 10
STEPS = 100

random.seed(SEED)


# --------------------------------------------------
# LOAD VALIDATION MANIFEST
# --------------------------------------------------

manifest = pd.read_csv(
    PROJECT_ROOT / "data_manifests" / "val_manifest.csv"
)

eligible = manifest[
    (manifest["label"] == 1)
    & (manifest["localization_eligible"] == True)
].copy()


# --------------------------------------------------
# SELECT ONE IMAGE FROM 10 DIFFERENT PATIENTS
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

selected = pd.DataFrame(selected_rows)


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
    dataset_index[sample["image_id"]] = sample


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


results = []


print("\n=== IG BASELINE LOCALIZATION TEST ===")
print("Unique validation patients:", NUM_PATIENTS)
print("Integration steps:", STEPS)


# --------------------------------------------------
# RUN BOTH BASELINES
# --------------------------------------------------

for _, row in selected.iterrows():

    image_id = row["image_id"]

    sample = dataset_index[image_id]

    image = sample["image"].unsqueeze(0)

    # Use nodule class as the target because these are
    # positive localization examples.
    target_class = 1

    normalized_zero = torch.zeros_like(image)

    black_image = (
        torch.zeros_like(image) - mean
    ) / std

    baselines = {
        "normalized_zero": normalized_zero,
        "black_image": black_image,
    }


    # --------------------------------------------------
    # LOAD EXPERT MASK
    # --------------------------------------------------

    mask_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "masks"
        / image_id
    )

    mask = Image.open(
        mask_path
    ).convert("L")

    mask = np.array(mask) > 0


    print("\nImage:", image_id)
    print("Patient:", row["patient_id"])


    for baseline_name, baseline in baselines.items():

        explainer = IntegratedGradientsExplainer(
            model=model,
            steps=STEPS,
        )

        result = explainer.explain(
            input_tensor=image,
            target_class=target_class,
            baseline=baseline,
        )

        attribution = (
            result["standardized_map"]
            .numpy()
        )


        # ----------------------------------------------
        # POINTING GAME
        # ----------------------------------------------

        max_index = np.unravel_index(
            np.argmax(attribution),
            attribution.shape,
        )

        pointing_hit = bool(
            mask[max_index]
        )


        # ----------------------------------------------
        # ATTRIBUTION MASS INSIDE EXPERT MASK
        # ----------------------------------------------

        total_mass = attribution.sum()

        inside_mass = attribution[
            mask
        ].sum()

        mass_fraction = (
            inside_mass / total_mass
            if total_mass > 0
            else 0.0
        )


        results.append({
            "image_id": image_id,
            "patient_id": row["patient_id"],
            "baseline": baseline_name,
            "pointing_hit": int(pointing_hit),
            "mass_inside_mask": float(mass_fraction),
            "runtime_seconds":
                result["runtime_seconds"],
        })


        print(
            f"  {baseline_name}: "
            f"pointing_hit={pointing_hit}, "
            f"mass_inside={mass_fraction:.4f}"
        )


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

df = pd.DataFrame(results)

summary = df.groupby(
    "baseline"
).agg(
    pointing_game_accuracy=(
        "pointing_hit",
        "mean",
    ),
    mean_mass_inside_mask=(
        "mass_inside_mask",
        "mean",
    ),
    median_mass_inside_mask=(
        "mass_inside_mask",
        "median",
    ),
)

print("\n=== LOCALIZATION SUMMARY ===")
print(summary)

print(
    "\n[PASS] Validation baseline localization comparison complete."
)