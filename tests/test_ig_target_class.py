from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer


# --------------------------------------------------
# LOAD ONE VALIDATION IMAGE
# --------------------------------------------------

dataset = NoduleDataset(
    manifest_path=PROJECT_ROOT / "data_manifests" / "val_manifest.csv",
    project_root=PROJECT_ROOT,
)

sample = dataset[0]
image = sample["image"].unsqueeze(0)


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
# TRUE BLACK BASELINE
# --------------------------------------------------

mean = torch.tensor(
    [0.485, 0.456, 0.406]
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.229, 0.224, 0.225]
).view(1, 3, 1, 1)

black_baseline = (
    torch.zeros_like(image) - mean
) / std


# --------------------------------------------------
# RUN IG FOR BOTH TARGET CLASSES
# --------------------------------------------------

explainer = IntegratedGradientsExplainer(
    model=model,
    steps=100,
)

result_class_0 = explainer.explain(
    input_tensor=image,
    target_class=0,
    baseline=black_baseline,
    baseline_name="black_image",
)

result_class_1 = explainer.explain(
    input_tensor=image,
    target_class=1,
    baseline=black_baseline,
    baseline_name="black_image",
)


map_0 = result_class_0["raw_map"]
map_1 = result_class_1["raw_map"]


# --------------------------------------------------
# COMPARE MAPS
# --------------------------------------------------

mean_absolute_difference = torch.mean(
    torch.abs(map_0 - map_1)
)

correlation = torch.corrcoef(
    torch.stack([
        map_0.flatten(),
        map_1.flatten(),
    ])
)[0, 1]


print("\n=== IG TARGET CLASS TEST ===")

print("Image ID:", sample["image_id"])
print("True label:", int(sample["label"]))

print(
    "Mean absolute map difference:",
    float(mean_absolute_difference),
)

print(
    "Map correlation:",
    float(correlation),
)


assert mean_absolute_difference > 0

print(
    "\n[PASS] IG explanation changes when target class changes."
)