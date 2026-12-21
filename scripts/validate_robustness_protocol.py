"""Validation-only pilot; does not read or tune on the test split."""

from pathlib import Path
import argparse
import hashlib
import sys

import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NoduleDataset, IMAGENET_MEAN, IMAGENET_STD
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer
from src.explainers.gradcam import compute_gradcam
from src.evaluation.robustness import perturb_grayscale, attribution_stability

SEED = 42
TARGET_CLASS = 1
IG_STEPS = 100
PERTURBATIONS = (
    "gaussian_noise_0.01",
    "brightness_plus_0.05",
    "brightness_minus_0.05",
)


def predict(model, image):
    with torch.no_grad():
        probabilities = torch.softmax(model(image), dim=1)[0]
    return int(probabilities.argmax().item()), float(probabilities[TARGET_CLASS].item())


def maps(model, image, ig, mean, std):
    baseline = (torch.zeros_like(image) - mean) / std
    ig_map = ig.explain(
        input_tensor=image, target_class=TARGET_CLASS,
        baseline=baseline, baseline_name="black_image",
    )["standardized_map"].numpy()
    gc_map = compute_gradcam(
        model=model, image_tensor=image, target_class=TARGET_CLASS,
        target_layer=model.layer4, resize_to_input=True,
    )["resized_cam"].detach().cpu().numpy()
    return {"integrated_gradients": ig_map, "gradcam": gc_map}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20,
                        help="Number of distinct validation patients (1 for a smoke test).")
    args = parser.parse_args()
    if not 1 <= args.limit <= 20:
        parser.error("--limit must be between 1 and 20.")

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/evaluation.yaml").read_text())
    fraction = float(cfg["localization"]["threshold"]["value"])
    checkpoint_path = PROJECT_ROOT / cfg["model"]["checkpoint"]
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != cfg["model"]["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint SHA-256 does not match the frozen config.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    model = create_resnet18_classifier(num_classes=2, pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    ig = IntegratedGradientsExplainer(model=model, steps=IG_STEPS)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    dataset = NoduleDataset(
        manifest_path=PROJECT_ROOT / "data_manifests/val_manifest.csv",
        project_root=PROJECT_ROOT,
    )
    positive = dataset.df[dataset.df["label"] == 1].sort_values(
        ["patient_id", "image_id"]
    )
    # Choose patients randomly without replacement; scan their candidate
    # images in deterministic order until finding one correctly classified.
    patients = np.array(sorted(positive["patient_id"].unique()))
    rng = np.random.default_rng(SEED)
    patients = rng.permutation(patients)

    rows = []
    selected = 0
    for patient_id in patients:
        candidates = positive[positive["patient_id"] == patient_id]
        for idx in candidates.index:
            sample = dataset[int(idx)]
            image = sample["image"].unsqueeze(0).to(device)
            original_class, original_prob = predict(model, image)
            if original_class == TARGET_CLASS:
                break
        else:
            continue

        # Reverse ImageNet normalization so perturbation magnitudes are
        # expressed in the shared original [0,1] intensity space.
        grayscale = ((image * std + mean)[0]
                     .mean(dim=0).clamp(0, 1).detach().cpu().numpy())
        original_maps = maps(model, image, ig, mean, std)
        selected += 1
        for perturbation in PERTURBATIONS:
            perturb_seed = SEED + selected - 1
            perturbed = perturb_grayscale(grayscale, perturbation, perturb_seed)
            image_changed = torch.from_numpy(perturbed).to(
                device=device, dtype=image.dtype
            )[None, None].expand(1, 3, -1, -1)
            image_changed = (image_changed - mean) / std

            changed_class, changed_prob = predict(model, image_changed)
            changed_maps = maps(model, image_changed, ig, mean, std)
            for method, original_map in original_maps.items():
                row = {
                    "patient_id": patient_id,
                    "image_id": sample["image_id"],
                    "method": method,
                    "perturbation": perturbation,
                    "seed": perturb_seed,
                    "original_probability": original_prob,
                    "perturbed_probability": changed_prob,
                    "absolute_probability_change": abs(original_prob - changed_prob),
                    "prediction_unchanged": changed_class == original_class,
                    **attribution_stability(original_map, changed_maps[method], fraction),
                }
                rows.append(row)

        print(f"[{selected}/{args.limit}] {sample['image_id']}", flush=True)
        if selected == args.limit:
            break

    if selected != args.limit:
        raise RuntimeError(f"Only {selected} eligible validation patients found.")

    results = pd.DataFrame(rows)
    # Report all pairs, including prediction changes, and separately the
    # subset where the classifier's decision is preserved.
    groups = []
    for scope, data in [
        ("all_pairs", results),
        ("prediction_unchanged", results[results["prediction_unchanged"]]),
    ]:
        summary = data.groupby(["perturbation", "method"]).agg(
            n_pairs=("image_id", "size"),
            n_valid_maps=("pearson", "count"),
            n_degenerate=("degenerate_map", "sum"),
            mean_pearson=("pearson", "mean"),
            median_pearson=("pearson", "median"),
            mean_top_fraction_iou=("top_fraction_iou", "mean"),
            mean_absolute_probability_change=("absolute_probability_change", "mean"),
            prediction_unchanged_rate=("prediction_unchanged", "mean"),
        ).reset_index()
        summary.insert(0, "scope", scope)
        groups.append(summary)

    summary = pd.concat(groups, ignore_index=True)
    out = PROJECT_ROOT / "outputs/metrics"
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.limit == 20 else f"_pilot_{args.limit}"
    results.to_csv(out / f"validation_robustness_results{suffix}.csv", index=False)
    summary.to_csv(out / f"validation_robustness_summary{suffix}.csv", index=False)
    print(f"Device: {device}; patients: {selected}; output directory: {out}")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
