"""Frozen four-dimension XAI evaluation. Test mode requires a Tesla T4."""

from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torchvision
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import NoduleDataset, IMAGENET_MEAN, IMAGENET_STD
from src.models.resnet_classifier import create_resnet18_classifier
from src.explainers.integrated_gradients import IntegratedGradientsExplainer
from src.explainers.gradcam import compute_gradcam
from src.evaluation.localization import pointing_game, top_fraction_mask, iou_score, dice_score
from src.evaluation.faithfulness import deletion_curve, mask_input_pixels, class_probability
from src.evaluation.robustness import perturb_grayscale, attribution_stability
from src.evaluation.final_reporting import METHODS, summarize, paired_differences


TARGET = 1
IG_STEPS = 100
SEED = 42
PERTURBATIONS = (
    "gaussian_noise_0.01", "brightness_minus_0.05", "brightness_plus_0.05"
)


def sha256(path):
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_frozen_config(cfg):
    loc = cfg["localization"]
    faith = cfg["faithfulness"]
    rob = cfg["robustness"]
    runtime = cfg["runtime"]
    timing = runtime["timing"]
    subset = faith["subset"]
    for section in [loc["threshold"], subset, faith["deletion"], rob, runtime]:
        require(section["status"] == "frozen", "All evaluation protocols must be frozen.")
    require(cfg["model"]["architecture"] == "resnet18", "Unexpected model.")
    require(loc["target_class"] == subset["target_class"] ==
            rob["subset"]["target_class"] == runtime["subset"]["target_class"] == TARGET,
            "Target class mismatch.")
    require(loc["threshold"]["method"] == "top_fraction" and
            loc["threshold"]["value"] == rob["top_fraction"] == 0.025,
            "Unexpected localization/robustness top fraction.")
    require(loc["output_resolution"] == {"height": 224, "width": 224},
            "Unexpected attribution resolution.")
    require(rob["subset"]["manifest"] == runtime["subset"]["manifest"] == subset["manifest"]
            and rob["subset"]["sample_count"] == runtime["subset"]["sample_count"] ==
            subset["sample_count"] == 132, "Shared subset mismatch.")
    require(loc["expected_sample_count"] == 410 and loc["eligibility"] ==
            {"label": 1, "localization_eligible": True}, "Unexpected localization protocol.")
    deletion = faith["deletion"]
    require(deletion["replacement"]["method"] == "normalized_zero" and
            deletion["fractions"] == [0.01, 0.025, 0.05, 0.10, 0.20],
            "Unexpected deletion protocol.")
    control = deletion["random_control"]
    require(control["enabled"] and control["seed"] == SEED and control["repeats"] == 10,
            "Unexpected random control.")
    pert = rob["perturbations"]
    require(pert["gaussian_noise_std"] == 0.01 and
            pert["brightness_offsets"] == [-0.05, 0.05] and
            pert["intensity_space"] == "unnormalized_0_to_1" and
            pert["clipping_range"] == [0.0, 1.0] and
            rob["noise_repeats"] == 1 and rob["seed"] == SEED,
            "Unexpected robustness protocol.")
    expected_timing = {
        "batch_size": 1, "warmup_runs_per_method": 5, "warmup_split": "val",
        "repetitions_per_image": 3, "cuda_synchronization": True,
        "include_model_loading": False, "include_image_loading": False,
        "include_explanation_computation": True, "include_map_transfer_to_cpu": True,
        "include_file_saving": False,
    }
    require(timing == expected_timing and runtime["hardware"] == "Tesla T4"
            and runtime["platform"] == "Kaggle", "Unexpected runtime protocol.")


def load_mask(mask_id):
    with Image.open(PROJECT_ROOT / "data/processed/masks" / str(mask_id)) as img:
        mask = np.asarray(img.convert("L")) > 0
    require(mask.shape == (224, 224) and mask.any(),
            f"Invalid localization mask: {mask_id}")
    return mask


class Evaluator:
    def __init__(self, cfg, device):
        self.device = device
        checkpoint = PROJECT_ROOT / cfg["model"]["checkpoint"]
        require(sha256(checkpoint) == cfg["model"]["checkpoint_sha256"],
                "Frozen checkpoint hash mismatch.")
        self.model = create_resnet18_classifier(num_classes=2, pretrained=False)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.model.load_state_dict(weights["model_state_dict"])
        self.model.to(device).eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        self.ig = IntegratedGradientsExplainer(self.model, steps=IG_STEPS)

    def predict(self, image):
        with torch.no_grad():
            p = torch.softmax(self.model(image), dim=1)[0]
        return int(p.argmax().item()), float(p[TARGET].item())

    def explain(self, image, method):
        if method == "integrated_gradients":
            baseline = (torch.zeros_like(image) - self.mean) / self.std
            result = self.ig.explain(
                input_tensor=image, target_class=TARGET,
                baseline=baseline, baseline_name="black_image",
            )["standardized_map"].numpy()
        elif method == "gradcam":
            result = compute_gradcam(
                self.model, image, TARGET, self.model.layer4, resize_to_input=True,
            )["resized_cam"].detach().cpu().numpy()
        else:
            raise ValueError(f"Unknown method {method}")
        return result

    def validate_map(self, attribution):
        require(attribution.shape == (224, 224) and np.isfinite(attribution).all(),
                "Invalid attribution map.")

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def timed_explanation(self, image, method):
        self.sync()
        start = time.perf_counter()
        attribution = self.explain(image, method)
        self.sync()
        seconds = time.perf_counter() - start
        self.validate_map(attribution)
        return attribution, seconds

    def perturbed(self, image, perturbation, seed):
        gray = ((image * self.std + self.mean)[0].mean(dim=0)
                .clamp(0, 1).detach().cpu().numpy())
        changed = perturb_grayscale(gray, perturbation, seed)
        tensor = torch.from_numpy(changed).to(self.device)[None, None]
        return (tensor.expand(1, 3, -1, -1) - self.mean) / self.std


def dataset_and_index(manifest):
    ds = NoduleDataset(manifest, PROJECT_ROOT)
    require(ds.df["image_id"].is_unique, f"Duplicate images in {manifest}.")
    return ds, {k: i for i, k in enumerate(ds.df["image_id"])}


def get_image(ds, index, image_id, device):
    sample = ds[index[image_id]]
    return sample["image"].unsqueeze(0).to(device)


def validation_case(evaluator):
    ds, index = dataset_and_index(PROJECT_ROOT / "data_manifests/val_manifest.csv")
    candidates = ds.df[(ds.df["label"] == TARGET) & ds.df["localization_eligible"].eq(True)]
    for _, row in candidates.sort_values("image_id").iterrows():
        image = get_image(ds, index, row["image_id"], evaluator.device)
        predicted, _ = evaluator.predict(image)
        if predicted == TARGET:
            return ds, index, row
    raise ValueError("No eligible correctly predicted validation image found.")


def test_cases(cfg):
    ds, index = dataset_and_index(PROJECT_ROOT / cfg["dataset"]["test_manifest"])
    require(ds.df["split"].eq("test").all(), "Unexpected split in test manifest.")
    loc = ds.df[(ds.df["label"] == TARGET) & ds.df["localization_eligible"].eq(True)]
    subset = pd.read_csv(PROJECT_ROOT / cfg["faithfulness"]["subset"]["manifest"])
    require(len(loc) == cfg["localization"]["expected_sample_count"],
            "Unexpected number of localization images.")
    require(len(subset) == cfg["faithfulness"]["subset"]["sample_count"]
            and subset["image_id"].is_unique and subset["patient_id"].is_unique
            and subset["label"].eq(TARGET).all()
            and subset["predicted_label"].eq(TARGET).all() and subset["correct"].eq(True).all()
            and subset["split"].eq("test").all(), "Invalid shared test subset.")
    match = subset.merge(ds.df[["image_id", "patient_id", "label", "image_path"]],
                         on="image_id", how="left", suffixes=("_sub", "_test"),
                         validate="one_to_one")
    for col in ("patient_id", "label", "image_path"):
        require(match[f"{col}_sub"].eq(match[f"{col}_test"]).all(),
                f"Shared subset differs from test manifest: {col}")
    return ds, index, loc, subset


def random_control(evaluator, image, original_probability, fractions, repeats, rng, keys):
    rows = []
    h, w = image.shape[-2:]
    replacement = torch.zeros_like(image)
    for fraction in fractions:
        k = max(1, int(np.ceil(fraction * h * w)))
        for repeat in range(1, repeats + 1):
            selected = rng.choice(h * w, size=k, replace=False)
            mask = np.zeros(h * w, dtype=bool)
            mask[selected] = True
            masked = mask_input_pixels(image, mask.reshape(h, w), replacement)
            prob = class_probability(evaluator.model, masked, TARGET)
            rows.append({**keys, "fraction_removed": fraction, "repeat": repeat,
                         "probability": prob, "random_confidence_drop": original_probability - prob})
    return rows


def write_csv(frame, directory, name):
    frame.to_csv(directory / (name + ".csv"), index=False)


def report(frame, directory, name, groups, pairing_keys, metrics):
    write_csv(frame, directory, name + "_results")
    write_csv(summarize(frame, ["method", *groups], metrics), directory, name + "_summary")
    paired = paired_differences(frame, pairing_keys, metrics)
    write_csv(paired, directory, name + "_paired_differences")
    paired["comparison"] = "IG_minus_GradCAM"
    write_csv(summarize(paired, ["comparison", *groups],
                        [m + "_ig_minus_gradcam" for m in metrics]),
              directory, name + "_paired_summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="One validation image; no test data.")
    mode.add_argument("--final", action="store_true", help="Frozen full test evaluation on Tesla T4.")
    parser.add_argument("--output-dir", type=Path, help="New output directory; must not exist.")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / "configs/evaluation.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    check_frozen_config(cfg)
    torch.manual_seed(SEED)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    if args.final:
        require(device.type == "cuda" and "T4" in hardware.upper(),
                "Final protocol requires a Tesla T4 GPU. Use --smoke for local CPU checks.")
        require(Path("/kaggle/working").is_dir(), "Final protocol requires Kaggle.")
    directory = args.output_dir or (
        PROJECT_ROOT / "outputs/metrics" /
        ("final_evaluation_smoke" if args.smoke else "final_evaluation_test")
    )
    directory.mkdir(parents=True, exist_ok=False)
    evaluator = Evaluator(cfg, device)
    val_ds, val_index, val_row = validation_case(evaluator)
    warmup_image = get_image(val_ds, val_index, val_row["image_id"], device)
    if args.smoke:
        ds, index = val_ds, val_index
        loc = subset = pd.DataFrame([val_row])
        warmups, repetitions, random_repeats = 1, 1, 2
    else:
        ds, index, loc, subset = test_cases(cfg)
        warmups, repetitions, random_repeats = 5, 3, 10

    fraction = cfg["localization"]["threshold"]["value"]
    fractions = cfg["faithfulness"]["deletion"]["fractions"]
    rng = np.random.default_rng(SEED)
    subset = subset.sort_values("image_id")
    subset_order = {image_id: i for i, image_id in enumerate(subset["image_id"])}
    loc_index = loc.set_index("image_id")
    all_ids = sorted(set(loc["image_id"]) | set(subset["image_id"]))
    metadata = {
        "mode": "validation_smoke" if args.smoke else "final_test",
        "status": "running",
        "device": str(device), "hardware": hardware,
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda, "numpy": np.__version__,
        "config_sha256": sha256(config_path),
        "checkpoint_sha256": cfg["model"]["checkpoint_sha256"],
        "seed": SEED, "ig_steps": IG_STEPS, "ig_baseline": "black_image",
        "gradcam_layer": "layer4", "target_class": TARGET,
        "warmup_image": str(val_row["image_id"]),
        "warmup_runs": warmups, "runtime_repetitions": repetitions,
        "random_repeats": random_repeats,
        "localization_images": len(loc), "shared_subset_images": len(subset),
    }
    def save_metadata():
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    save_metadata()

    # Isolate runtime timing from perturbation and deletion evaluation.
    # Reuse the first measured map for each method in later evaluations.
    print(f"Device: {hardware}; warmup runs per method: {warmups}", flush=True)
    for _ in range(warmups):
        for method in METHODS:
            evaluator.timed_explanation(warmup_image, method)
    cache = {}
    timing_rows = []
    for i, (_, row) in enumerate(subset.iterrows()):
        image_id, patient_id = str(row["image_id"]), str(row["patient_id"])
        image = get_image(ds, index, image_id, device)
        predicted, _ = evaluator.predict(image)
        require(predicted == TARGET, f"Frozen shared image no longer predicted positive: {image_id}")
        cache[image_id] = {}
        for repeat in range(1, repetitions + 1):
            # Alternate order to balance systematic method-order effects.
            methods = METHODS if (i + repeat) % 2 else METHODS[::-1]
            for method in methods:
                attribution, seconds = evaluator.timed_explanation(image, method)
                if repeat == 1:
                    cache[image_id][method] = attribution
                timing_rows.append({"image_id": image_id, "patient_id": patient_id,
                                    "method": method, "repeat": repeat, "runtime_seconds": seconds})
        print(f"[Runtime {i + 1}/{len(subset)}] {image_id}", flush=True)

    timing = pd.DataFrame(timing_rows)
    write_csv(timing, directory, "runtime_trials")
    runtime = timing.groupby(["image_id", "patient_id", "method"], as_index=False).agg(
        mean_runtime_seconds=("runtime_seconds", "mean"),
        median_runtime_seconds=("runtime_seconds", "median"),
        std_runtime_seconds=("runtime_seconds", "std"),
    )
    report(runtime, directory, "runtime", [], ["image_id", "patient_id"],
           ["mean_runtime_seconds", "median_runtime_seconds", "std_runtime_seconds"])

    localization_rows, faith_rows, random_rows, robustness_rows = [], [], [], []
    for i, image_id in enumerate(all_ids, start=1):
        image = get_image(ds, index, image_id, device)
        patient_id = str(ds.df.iloc[index[image_id]]["patient_id"])
        keys = {"image_id": image_id, "patient_id": patient_id}
        predicted, original_prob = evaluator.predict(image)
        original_maps = cache.pop(image_id, None)
        if original_maps is None:
            original_maps = {method: evaluator.explain(image, method) for method in METHODS}
        for attribution in original_maps.values():
            evaluator.validate_map(attribution)

        # Localization includes all eligible positive masks, including
        # cases that the model misclassified; class 1 is always explained.
        if image_id in loc_index.index:
            expert_mask = load_mask(loc_index.loc[image_id, "mask_id"])
            for method, attribution in original_maps.items():
                empty = bool(np.max(attribution) <= 0)
                binary_mask = top_fraction_mask(attribution, fraction)
                localization_rows.append({
                    **keys, "method": method, "predicted_class": predicted,
                    "empty_attribution": empty,
                    "pointing_game": 0 if empty else pointing_game(attribution, expert_mask),
                    "iou": iou_score(binary_mask, expert_mask),
                    "dice": dice_score(binary_mask, expert_mask),
                })

        if image_id in subset_order:
            random_rows.extend(random_control(evaluator, image, original_prob, fractions,
                                               random_repeats, rng, keys))
            replacement = torch.zeros_like(image)
            for method, attribution in original_maps.items():
                for point in deletion_curve(evaluator.model, image, attribution,
                                            TARGET, replacement, fractions):
                    faith_rows.append({**keys, "method": method,
                                       "empty_attribution": bool(np.max(attribution) <= 0), **point})

            for perturbation in PERTURBATIONS:
                noise_seed = SEED + subset_order[image_id]
                changed = evaluator.perturbed(image, perturbation, noise_seed)
                perturbed_class, perturbed_prob = evaluator.predict(changed)
                for method in METHODS:
                    changed_map = evaluator.explain(changed, method)
                    evaluator.validate_map(changed_map)
                    robustness_rows.append({
                        **keys, "method": method, "perturbation": perturbation,
                        "seed": noise_seed, "original_probability": original_prob,
                        "perturbed_probability": perturbed_prob,
                        "absolute_probability_change": abs(original_prob - perturbed_prob),
                        "prediction_unchanged": predicted == perturbed_class,
                        **attribution_stability(original_maps[method], changed_map, fraction),
                    })

        print(f"[Evaluation {i}/{len(all_ids)}] {image_id}", flush=True)

    keys = ["image_id", "patient_id"]
    require(len(localization_rows) == 2 * len(loc), "Incomplete localization results.")
    require(len(faith_rows) == 2 * len(subset) * (len(fractions) + 1),
            "Incomplete faithfulness results.")
    require(len(random_rows) == len(subset) * len(fractions) * random_repeats,
            "Incomplete random control.")
    require(len(robustness_rows) == 2 * len(subset) * len(PERTURBATIONS),
            "Incomplete robustness results.")
    require(len(timing_rows) == 2 * len(subset) * repetitions, "Incomplete timing results.")

    report(pd.DataFrame(localization_rows), directory, "localization", [], keys,
           ["pointing_game", "iou", "dice"])
    faith = pd.DataFrame(faith_rows)
    random_frame = pd.DataFrame(random_rows)
    write_csv(random_frame, directory, "faithfulness_random_trials")
    write_csv(faith, directory, "faithfulness_curves")
    random_mean = random_frame.groupby([*keys, "fraction_removed"], as_index=False).agg(
        mean_random_drop=("random_confidence_drop", "mean"))
    comparison = faith[faith["fraction_removed"] > 0].merge(
        random_mean, on=[*keys, "fraction_removed"], validate="many_to_one"
    )
    comparison["xai_over_random_advantage"] = comparison["confidence_drop"] - comparison["mean_random_drop"]
    faith_metrics = ["probability", "confidence_drop", "mean_random_drop", "xai_over_random_advantage"]
    report(comparison, directory, "faithfulness", ["fraction_removed"],
           [*keys, "fraction_removed"], faith_metrics)
    # Average the prespecified nonzero fractions within each image before
    # aggregating over patients, keeping the paired sampling unit intact.
    by_image = comparison.groupby([*keys, "method"], as_index=False)[faith_metrics].mean()
    report(by_image, directory, "faithfulness_overall", [], keys, faith_metrics)

    robustness = pd.DataFrame(robustness_rows)
    write_csv(robustness, directory, "robustness_all_pairs")
    scoped = pd.concat([
        robustness.assign(scope="all_pairs"),
        robustness[robustness["prediction_unchanged"]].assign(scope="prediction_unchanged"),
    ], ignore_index=True)
    scoped["prediction_unchanged"] = scoped["prediction_unchanged"].astype(float)
    scoped["degenerate_map"] = scoped["degenerate_map"].astype(float)
    report(scoped, directory, "robustness", ["scope", "perturbation"],
           [*keys, "scope", "perturbation"],
           ["pearson", "top_fraction_iou", "absolute_probability_change",
            "prediction_unchanged", "degenerate_map"])
    metadata["status"] = "complete"
    save_metadata()
    print(f"[PASS] {metadata['mode']} complete: {directory}", flush=True)


if __name__ == "__main__":
    main()
