"""Create the README's four-panel comparison from the fixed validation case."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_final_evaluation import (
    Evaluator,
    check_frozen_config,
    dataset_and_index,
    get_image,
    load_mask,
)

IMAGE_ID = "LIDC-IDRI-0010-0.png"
OUTPUT = PROJECT_ROOT / "docs/figures/attribution_comparison.png"


def main():
    cfg = yaml.safe_load(
        (PROJECT_ROOT / "configs/evaluation.yaml").read_text(encoding="utf-8")
    )
    check_frozen_config(cfg)

    # This is a fixed validation example, not a test result or a case
    # selected after inspecting the new comparison.
    dataset, index = dataset_and_index(
        PROJECT_ROOT / "data_manifests/val_manifest.csv"
    )
    if IMAGE_ID not in index:
        raise ValueError("The fixed validation case is missing.")
    row = dataset.df.iloc[index[IMAGE_ID]]
    if int(row["label"]) != 1 or not bool(row["localization_eligible"]):
        raise ValueError("The example must have a valid positive reference mask.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    evaluator = Evaluator(cfg, device)  # verifies checkpoint SHA-256
    image = get_image(dataset, index, IMAGE_ID, device)
    gray = (
        (image * evaluator.std + evaluator.mean)[0]
        .mean(dim=0).clamp(0, 1).detach().cpu().numpy()
    )
    mask = load_mask(row["mask_id"])
    ig = evaluator.explain(image, "integrated_gradients")
    gradcam = evaluator.explain(image, "gradcam")
    for attribution in (ig, gradcam):
        evaluator.validate_map(attribution)
        if np.any(attribution < 0) or np.any(attribution > 1 + 1e-6):
            raise ValueError("Expected standardized maps in the range [0,1].")

    # The same CT background and overlay scale are used in all panels.
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.35), layout="constrained")
    for ax, label in zip(
        axes, ("Original CT", "Reference mask", "Integrated Gradients", "Grad-CAM")
    ):
        ax.imshow(gray, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(label, fontsize=12, fontweight="semibold", pad=10)
        ax.set_axis_off()

    # A translucent green region and outline make even small masks legible.
    green = np.zeros((*mask.shape, 4), dtype=np.float32)
    green[..., :3] = (0.20, 0.90, 0.42)
    green[..., 3] = mask.astype(np.float32) * 0.36
    axes[1].imshow(green, interpolation="nearest")
    axes[1].contour(mask.astype(float), levels=[0.5], colors=["#43ef85"], linewidths=1.2)

    norm = Normalize(0, 1)
    for ax, values in zip(axes[2:], (ig, gradcam)):
        ax.imshow(
            values, cmap="magma", norm=norm,
            alpha=0.85 * np.sqrt(np.clip(values, 0, 1)),
            interpolation="nearest",
        )
    colorbar = fig.colorbar(
        ScalarMappable(norm=norm, cmap="magma"), ax=list(axes[2:]),
        orientation="horizontal", fraction=0.085, pad=0.025,
        ticks=[0, 0.5, 1],
    )
    colorbar.set_label("Normalized attribution (per map)", fontsize=9)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    predicted_class, probability = evaluator.predict(image)
    print(f"Validation image: {IMAGE_ID}")
    print(f"Predicted class: {predicted_class}; P(nodule present): {probability:.6f}")
    print(f"[PASS] Saved {OUTPUT}")
    print("Review the image and confirm dataset sharing terms before committing it.")


if __name__ == "__main__":
    main()
