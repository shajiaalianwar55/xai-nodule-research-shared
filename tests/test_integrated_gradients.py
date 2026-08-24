from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer


# Load one VALIDATION image
dataset = NoduleDataset(
    manifest_path=PROJECT_ROOT / "data_manifests" / "val_manifest.csv",
    project_root=PROJECT_ROOT,
)

sample = dataset[0]

image = sample["image"].unsqueeze(0)
label = int(sample["label"])

print("\n=== INTEGRATED GRADIENTS TEST ===")
print("Image ID:", sample["image_id"])
print("True label:", label)
print("Input shape:", image.shape)


# Load frozen ResNet18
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


# Get the model prediction
with torch.no_grad():
    output = model(image)
    probability = torch.softmax(output, dim=1)
    predicted_class = int(torch.argmax(output, dim=1).item())

print("Predicted class:", predicted_class)
print(
    "Positive probability:",
    float(probability[0, 1])
)


# Run Integrated Gradients
explainer = IntegratedGradientsExplainer(
    model=model,
    steps=50,
)

result = explainer.explain(
    input_tensor=image,
    target_class=predicted_class,
)

raw_map = result["raw_map"]
standardized_map = result["standardized_map"]

print("\nRaw map shape:", raw_map.shape)
print(
    "Standardized map shape:",
    standardized_map.shape
)

print(
    "Standardized minimum:",
    float(standardized_map.min())
)

print(
    "Standardized maximum:",
    float(standardized_map.max())
)

print(
    "Runtime:",
    result["runtime_seconds"],
    "seconds",
)


assert raw_map.shape == torch.Size([224, 224])
assert standardized_map.shape == torch.Size([224, 224])
assert torch.isfinite(raw_map).all()
assert torch.isfinite(standardized_map).all()

print("\n[PASS] Integrated Gradients generated successfully.")