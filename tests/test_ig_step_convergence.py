from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer


# Load one validation image
dataset = NoduleDataset(
    manifest_path=PROJECT_ROOT / "data_manifests" / "val_manifest.csv",
    project_root=PROJECT_ROOT,
)

sample = dataset[0]
image = sample["image"].unsqueeze(0)
baseline = torch.zeros_like(image)


# Load frozen model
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

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# Frozen target for this comparison
with torch.no_grad():
    output = model(image)
    target_class = int(torch.argmax(output, dim=1).item())

    input_score = model(image)[0, target_class]
    baseline_score = model(baseline)[0, target_class]

score_difference = (
    input_score - baseline_score
).cpu()


print("\n=== IG STEP CONVERGENCE TEST ===")
print("Image ID:", sample["image_id"])
print("Target class:", target_class)
print("Model score difference:", float(score_difference))
print()


for steps in [20, 50, 100]:

    explainer = IntegratedGradientsExplainer(
        model=model,
        steps=steps,
    )

    result = explainer.explain(
        input_tensor=image,
        target_class=target_class,
        baseline=baseline,
    )

    attribution_sum = result["raw_map"].sum()

    absolute_error = torch.abs(
        attribution_sum - score_difference
    )

    relative_error = (
        absolute_error
        / (torch.abs(score_difference) + 1e-8)
    )

    print(f"Steps: {steps}")
    print(
        "  Attribution sum:",
        float(attribution_sum)
    )
    print(
        "  Relative error:",
        float(relative_error)
    )
    print(
        "  Runtime:",
        result["runtime_seconds"],
        "seconds",
    )
    print()


print("[PASS] Step convergence comparison complete.")