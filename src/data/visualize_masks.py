from pathlib import Path
import random

import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data_manifests"
    / "dataset_manifest.csv"
)

MASK_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "masks"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
    / "mask_sanity_checks"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RANDOM_SEED = 42
NUMBER_OF_SAMPLES = 20
TARGET_SIZE = (224, 224)


# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

print("\n=== MASK VISUAL SANITY CHECK ===\n")

df = pd.read_csv(MANIFEST_PATH)

eligible = df[
    (df["label"] == 1)
    & (
        df["localization_eligible"]
        .astype(str)
        .str.lower()
        .eq("true")
    )
].copy()

print(
    f"Localization-eligible positive images: "
    f"{len(eligible)}"
)

assert len(eligible) == 2617


# --------------------------------------------------
# SELECT REPRODUCIBLE RANDOM SAMPLE
# --------------------------------------------------

random.seed(RANDOM_SEED)

selected_indices = random.sample(
    list(eligible.index),
    NUMBER_OF_SAMPLES
)

selected = eligible.loc[
    selected_indices
].reset_index(drop=True)


# --------------------------------------------------
# CREATE ONE FIGURE PER SAMPLE
# --------------------------------------------------

for number, row in selected.iterrows():

    image_path = (
        PROJECT_ROOT
        / row["image_path"]
    )

    mask_path = (
        MASK_DIR
        / row["image_id"]
    )

    # ------------------------------
    # LOAD CT IMAGE
    # ------------------------------

    with Image.open(image_path) as image:

        image = image.convert("L")

        image = image.resize(
            TARGET_SIZE,
            Image.Resampling.BILINEAR
        )

        image_array = np.array(
            image,
            dtype=np.float32
        )


    # ------------------------------
    # LOAD EXPERT MASK
    # ------------------------------

    with Image.open(mask_path) as mask:

        mask = mask.convert("L")

        mask_array = np.array(mask)

        mask_binary = (
            mask_array > 0
        ).astype(np.uint8)


    assert image_array.shape == (224, 224)
    assert mask_binary.shape == (224, 224)


    # ------------------------------
    # SAVE COMPARISON FIGURE
    # ------------------------------

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4)
    )

    # Original CT
    axes[0].imshow(
        image_array,
        cmap="gray"
    )

    axes[0].set_title(
        "CT Image"
    )

    axes[0].axis("off")


    # Expert mask
    axes[1].imshow(
        mask_binary,
        cmap="gray"
    )

    axes[1].set_title(
        "Expert Explanation Mask"
    )

    axes[1].axis("off")


    # Overlay
    axes[2].imshow(
        image_array,
        cmap="gray"
    )

    axes[2].imshow(
        mask_binary,
        alpha=0.45,
        cmap="Reds"
    )

    axes[2].set_title(
        "Mask Overlay"
    )

    axes[2].axis("off")


    fig.suptitle(
        f"{row['image_id']} | "
        f"Patient: {row['patient_id']}",
        fontsize=11
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR
        / f"{number + 1:02d}_{row['image_id']}"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(
        f"[{number + 1:02d}/20] "
        f"Saved {row['image_id']}"
    )


# --------------------------------------------------
# SAVE SAMPLE LIST
# --------------------------------------------------

selected[
    [
        "image_id",
        "patient_id",
        "split"
    ]
].to_csv(
    OUTPUT_DIR
    / "reviewed_samples.csv",
    index=False
)


print("\n[PASS] 20 sanity-check figures generated.")

print("\nOpen this folder:")

print(OUTPUT_DIR)

print(
    "\nReview every overlay manually before "
    "continuing to model training."
)