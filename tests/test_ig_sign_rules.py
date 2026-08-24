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
# VALIDATION DATA
# --------------------------------------------------

manifest = pd.read_csv(
    PROJECT_ROOT / "data_manifests" / "val_manifest.csv"
)

eligible = manifest[
    (manifest["label"] == 1)
    & (manifest["localization_eligible"] == True)
].copy()


# One image from each of 10 different patients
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


# --------------------------------------------------
# TRUE BLACK BASELINE
# --------------------------------------------------

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


results = []


print("\n=== IG SIGN RULE COMPARISON ===")
print("Validation patients:", NUM_PATIENTS)
print("Baseline: black image")
print("Integration steps:", STEPS)


# --------------------------------------------------
# RUN IG
# --------------------------------------------------

for _, row in selected.iterrows():

    image_id = row["image_id"]

    sample = dataset_index[image_id]

    image = sample["image"].unsqueeze(0)

    black_baseline = (
        torch.zeros_like(image) - mean
    ) / std


    # Positive examples, so explain the nodule class.
    target_class = 1


    explainer = IntegratedGradientsExplainer(
        model=model,
        steps=STEPS,
    )

    result = explainer.explain(
        input_tensor=image,
        target_class=target_class,
        baseline=black_baseline,
    )

    raw = result["raw_map"]


    # --------------------------------------------------
    # THREE WAYS TO INTERPRET SIGN
    # --------------------------------------------------

    positive_only = torch.clamp(
        raw,
        min=0,
    )

    negative_magnitude = torch.clamp(
        -raw,
        min=0,
    )

    absolute = torch.abs(raw)


    maps = {
        "positive_only": positive_only,
        "negative_magnitude": negative_magnitude,
        "absolute": absolute,
    }


    # --------------------------------------------------
    # EXPERT MASK
    # --------------------------------------------------

    mask_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "masks"
        / image_id
    )

    mask = np.array(
        Image.open(mask_path).convert("L")
    ) > 0


    print("\nImage:", image_id)


    for rule_name, attribution_map in maps.items():

        attribution = (
            attribution_map
            .detach()
            .cpu()
            .numpy()
        )

        total_mass = attribution.sum()

        inside_mass = attribution[
            mask
        ].sum()

        mass_fraction = (
            inside_mass / total_mass
            if total_mass > 0
            else 0.0
        )


        # Strongest attribution pixel
        if total_mass > 0:

            max_index = np.unravel_index(
                np.argmax(attribution),
                attribution.shape,
            )

            pointing_hit = bool(
                mask[max_index]
            )

        else:
            pointing_hit = False


        results.append({
            "image_id": image_id,
            "patient_id": row["patient_id"],
            "sign_rule": rule_name,
            "pointing_hit":
                int(pointing_hit),
            "mass_inside_mask":
                float(mass_fraction),
        })


        print(
            f"  {rule_name}: "
            f"pointing_hit={pointing_hit}, "
            f"mass_inside={mass_fraction:.4f}"
        )


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

df = pd.DataFrame(results)

summary = df.groupby(
    "sign_rule"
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

print("\n=== SIGN RULE SUMMARY ===")
print(summary)

print(
    "\n[PASS] IG sign-rule comparison complete."
)