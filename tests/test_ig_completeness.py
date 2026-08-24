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


# Use model's predicted class as target
with torch.no_grad():
    output = model(image)
    target_class = int(torch.argmax(output, dim=1).item())

baseline = torch.zeros_like(image)


# Run IG
explainer = IntegratedGradientsExplainer(
    model=model,
    steps=50,
)

result = explainer.explain(
    input_tensor=image,
    target_class=target_class,
    baseline=baseline,
)


# Calculate target score difference
with torch.no_grad():
    input_score = model(image)[0, target_class]
    baseline_score = model(baseline)[0, target_class]

score_difference = input_score - baseline_score


# Sum all IG attributions
attribution_sum = result["raw_map"].sum()


# Completeness error
absolute_error = torch.abs(
    attribution_sum - score_difference.cpu()
)

relative_error = (
    absolute_error
    / (torch.abs(score_difference.cpu()) + 1e-8)
)


print("\n=== IG COMPLETENESS TEST ===")

print("Image ID:", sample["image_id"])
print("Target class:", target_class)

print(
    "Model score difference:",
    float(score_difference)
)

print(
    "Sum of IG attributions:",
    float(attribution_sum)
)

print(
    "Absolute error:",
    float(absolute_error)
)

print(
    "Relative error:",
    float(relative_error)
)

print("\n[PASS] Completeness test executed.")