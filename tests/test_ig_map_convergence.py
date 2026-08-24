from pathlib import Path
import random
import sys

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer


SEED = 42
NUM_PATIENTS = 10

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

patients = sorted(
    eligible["patient_id"].unique()
)

selected_patients = random.sample(
    patients,
    NUM_PATIENTS,
)

selected_ids = []

for patient_id in selected_patients:

    patient_rows = eligible[
        eligible["patient_id"] == patient_id
    ]

    row = patient_rows.sample(
        n=1,
        random_state=SEED,
    ).iloc[0]

    selected_ids.append(
        row["image_id"]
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


print("\n=== IG MAP CONVERGENCE TEST ===")
print("Validation patients:", NUM_PATIENTS)
print("Comparing: 50 steps vs 100 steps")


for image_id in selected_ids:

    sample = dataset_index[image_id]

    image = sample["image"].unsqueeze(0)

    black_baseline = (
        torch.zeros_like(image) - mean
    ) / std


    # ----------------------------------------------
    # 50 STEPS
    # ----------------------------------------------

    explainer_50 = IntegratedGradientsExplainer(
        model=model,
        steps=50,
    )

    result_50 = explainer_50.explain(
        input_tensor=image,
        target_class=1,
        baseline=black_baseline,
        baseline_name="black_image",
    )


    # ----------------------------------------------
    # 100 STEPS
    # ----------------------------------------------

    explainer_100 = IntegratedGradientsExplainer(
        model=model,
        steps=100,
    )

    result_100 = explainer_100.explain(
        input_tensor=image,
        target_class=1,
        baseline=black_baseline,
        baseline_name="black_image",
    )


    map_50 = result_50[
        "standardized_map"
    ].flatten()

    map_100 = result_100[
        "standardized_map"
    ].flatten()


    # Pearson correlation
    correlation = torch.corrcoef(
        torch.stack([
            map_50,
            map_100,
        ])
    )[0, 1]


    # Mean pixel difference after normalization
    mean_absolute_difference = torch.mean(
        torch.abs(
            map_50 - map_100
        )
    )


    results.append({
        "image_id": image_id,
        "correlation":
            float(correlation),
        "mean_absolute_difference":
            float(mean_absolute_difference),
    })


    print(
        f"{image_id}: "
        f"correlation={float(correlation):.4f}, "
        f"MAE={float(mean_absolute_difference):.4f}"
    )


df = pd.DataFrame(results)


print("\n=== MAP CONVERGENCE SUMMARY ===")

print(
    "Mean correlation:",
    df["correlation"].mean(),
)

print(
    "Median correlation:",
    df["correlation"].median(),
)

print(
    "Mean absolute map difference:",
    df["mean_absolute_difference"].mean(),
)

print(
    "\n[PASS] IG map convergence comparison complete."
)