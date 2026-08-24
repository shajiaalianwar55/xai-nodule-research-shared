from pathlib import Path
import sys

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer


dataset = NoduleDataset(
    manifest_path=PROJECT_ROOT / "data_manifests" / "val_manifest.csv",
    project_root=PROJECT_ROOT,
)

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


results = []

# Use first 10 validation images for this development test
for index in range(10):

    sample = dataset[index]

    image = sample["image"].unsqueeze(0)
    baseline = torch.zeros_like(image)

    with torch.no_grad():
        output = model(image)

        target_class = int(
            torch.argmax(output, dim=1).item()
        )

        input_score = model(image)[0, target_class]
        baseline_score = model(baseline)[0, target_class]

    score_difference = (
        input_score - baseline_score
    ).cpu()

    print(
        f"\nImage {index + 1}/10:",
        sample["image_id"]
    )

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

        attribution_sum = (
            result["raw_map"].sum()
        )

        absolute_error = torch.abs(
            attribution_sum - score_difference
        )

        relative_error = (
            absolute_error
            / (
                torch.abs(score_difference)
                + 1e-8
            )
        )

        results.append({
            "image_id": sample["image_id"],
            "steps": steps,
            "relative_error": float(relative_error),
            "runtime_seconds":
                result["runtime_seconds"],
        })

        print(
            f"  {steps} steps:"
            f" error={float(relative_error):.4f},"
            f" runtime={result['runtime_seconds']:.2f}s"
        )


df = pd.DataFrame(results)

print("\n=== SUMMARY ===")

summary = df.groupby("steps").agg(
    mean_relative_error=(
        "relative_error",
        "mean"
    ),
    median_relative_error=(
        "relative_error",
        "median"
    ),
    mean_runtime_seconds=(
        "runtime_seconds",
        "mean"
    ),
)

print(summary)

print(
    "\n[PASS] Multi-image convergence test complete."
)