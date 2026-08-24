from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

dataset = NoduleDataset(
    manifest_path=PROJECT_ROOT / "data_manifests" / "val_manifest.csv",
    project_root=PROJECT_ROOT,
)

manifest = pd.read_csv(
    PROJECT_ROOT / "data_manifests" / "val_manifest.csv"
)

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
# NORMALIZATION VALUES
# --------------------------------------------------

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)


# --------------------------------------------------
# CHOOSE 3 VALIDATION IMAGES
# --------------------------------------------------

samples = []

for i in range(len(dataset)):
    sample = dataset[i]

    if sample["image_id"] in eligible_ids:
        samples.append(sample)

    if len(samples) == 3:
        break


output_dir = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "ig_baseline_comparison"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# GENERATE COMPARISONS
# --------------------------------------------------

for sample in samples:

    image = sample["image"].unsqueeze(0)

    with torch.no_grad():
        output = model(image)

        target_class = int(
            torch.argmax(output, dim=1).item()
        )

    # Baseline 1
    normalized_zero = torch.zeros_like(image)

    # Baseline 2
    black_image = (
        torch.zeros_like(image) - mean
    ) / std

    explainer = IntegratedGradientsExplainer(
        model=model,
        steps=100,
    )

    zero_result = explainer.explain(
        input_tensor=image,
        target_class=target_class,
        baseline=normalized_zero,
    )

    black_result = explainer.explain(
        input_tensor=image,
        target_class=target_class,
        baseline=black_image,
    )


    # ----------------------------------------------
    # RESTORE IMAGE FOR DISPLAY
    # ----------------------------------------------

    restored = (
        image * std + mean
    )

    display_image = (
        restored[0]
        .mean(dim=0)
        .clamp(0, 1)
        .numpy()
    )


    # ----------------------------------------------
    # CREATE FIGURE
    # ----------------------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4),
    )

    axes[0].imshow(
        display_image,
        cmap="gray",
    )

    axes[0].set_title(
        "Original CT"
    )


    axes[1].imshow(
        display_image,
        cmap="gray",
    )

    axes[1].imshow(
        zero_result["standardized_map"],
        alpha=0.5,
        cmap="jet",
    )

    axes[1].set_title(
        "IG: normalized-zero baseline"
    )


    axes[2].imshow(
        display_image,
        cmap="gray",
    )

    axes[2].imshow(
        black_result["standardized_map"],
        alpha=0.5,
        cmap="jet",
    )

    axes[2].set_title(
        "IG: black-image baseline"
    )


    for ax in axes:
        ax.axis("off")


    fig.suptitle(
        sample["image_id"]
    )

    plt.tight_layout()

    save_path = (
        output_dir
        / f"{Path(sample['image_id']).stem}_baseline_comparison.png"
    )

    plt.savefig(
        save_path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()

    print("Saved:", save_path)


print(
    "\n[PASS] Baseline visual comparisons generated."
)