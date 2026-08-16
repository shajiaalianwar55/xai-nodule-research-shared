from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data_manifests"
    / "dataset_manifest.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data_manifests"
)

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

print("\n=== PATIENT-LEVEL DATASET SPLIT ===\n")

df = pd.read_csv(MANIFEST_PATH)

print(f"Manifest rows: {len(df)}")
print(f"Unique patients: {df['patient_id'].nunique()}")

assert len(df) == 5250
assert df["patient_id"].nunique() == 875


# --------------------------------------------------
# BUILD PATIENT SUMMARY
# --------------------------------------------------

patient_summary = (
    df.groupby("patient_id")
    .agg(
        total_images=("image_id", "count"),

        positive_images=(
            "label",
            lambda values: (values == 1).sum()
        ),

        negative_images=(
            "label",
            lambda values: (values == 0).sum()
        ),
    )
    .reset_index()
)

patient_summary["has_negative"] = (
    patient_summary["negative_images"] > 0
)

print("\nPatient categories:")

print(
    patient_summary["has_negative"]
    .value_counts()
    .rename(
        index={
            True: "Positive + negative samples",
            False: "Positive samples only"
        }
    )
)


# --------------------------------------------------
# FIRST SPLIT
#
# 70% train
# 30% temporary
# --------------------------------------------------

train_patients, temp_patients = train_test_split(
    patient_summary,
    test_size=0.30,
    random_state=RANDOM_SEED,
    stratify=patient_summary["has_negative"],
)


# --------------------------------------------------
# SECOND SPLIT
#
# Split temporary set equally:
#
# 15% validation
# 15% test
# --------------------------------------------------

val_patients, test_patients = train_test_split(
    temp_patients,
    test_size=0.50,
    random_state=RANDOM_SEED,
    stratify=temp_patients["has_negative"],
)


# --------------------------------------------------
# CLEAN INDEX
# --------------------------------------------------

train_patients = train_patients.reset_index(drop=True)
val_patients = val_patients.reset_index(drop=True)
test_patients = test_patients.reset_index(drop=True)


# --------------------------------------------------
# LEAKAGE CHECK
# --------------------------------------------------

train_ids = set(train_patients["patient_id"])
val_ids = set(val_patients["patient_id"])
test_ids = set(test_patients["patient_id"])


train_val_overlap = train_ids & val_ids
train_test_overlap = train_ids & test_ids
val_test_overlap = val_ids & test_ids


print("\n=== PATIENT LEAKAGE CHECK ===")

print(
    f"Train / Validation overlap: "
    f"{len(train_val_overlap)}"
)

print(
    f"Train / Test overlap: "
    f"{len(train_test_overlap)}"
)

print(
    f"Validation / Test overlap: "
    f"{len(val_test_overlap)}"
)


assert len(train_val_overlap) == 0
assert len(train_test_overlap) == 0
assert len(val_test_overlap) == 0


all_split_patients = (
    train_ids
    | val_ids
    | test_ids
)

assert len(all_split_patients) == 875

print("[PASS] No patient leakage detected.")


# --------------------------------------------------
# ASSIGN SPLIT TO EVERY IMAGE
# --------------------------------------------------

patient_to_split = {}

for patient_id in train_ids:
    patient_to_split[patient_id] = "train"

for patient_id in val_ids:
    patient_to_split[patient_id] = "validation"

for patient_id in test_ids:
    patient_to_split[patient_id] = "test"


df["split"] = df["patient_id"].map(
    patient_to_split
)


assert df["split"].isna().sum() == 0


# --------------------------------------------------
# CREATE SAMPLE MANIFESTS
# --------------------------------------------------

train_manifest = (
    df[df["split"] == "train"]
    .copy()
)

val_manifest = (
    df[df["split"] == "validation"]
    .copy()
)

test_manifest = (
    df[df["split"] == "test"]
    .copy()
)


# --------------------------------------------------
# SAVE PATIENT LISTS
# --------------------------------------------------

train_patients.to_csv(
    OUTPUT_DIR / "train_patients.csv",
    index=False
)

val_patients.to_csv(
    OUTPUT_DIR / "val_patients.csv",
    index=False
)

test_patients.to_csv(
    OUTPUT_DIR / "test_patients.csv",
    index=False
)


# --------------------------------------------------
# SAVE SAMPLE MANIFESTS
# --------------------------------------------------

train_manifest.to_csv(
    OUTPUT_DIR / "train_manifest.csv",
    index=False
)

val_manifest.to_csv(
    OUTPUT_DIR / "val_manifest.csv",
    index=False
)

test_manifest.to_csv(
    OUTPUT_DIR / "test_manifest.csv",
    index=False
)


# Save updated master manifest containing split column
df.to_csv(
    MANIFEST_PATH,
    index=False
)


# --------------------------------------------------
# SPLIT SUMMARY
# --------------------------------------------------

def summarize_split(name, manifest, patient_table):

    positive = (
        manifest["label"] == 1
    ).sum()

    negative = (
        manifest["label"] == 0
    ).sum()

    localization_eligible = (
        manifest["localization_eligible"]
        .astype(str)
        .str.lower()
        .eq("true")
        .sum()
    )

    return {
        "split": name,
        "patients": len(patient_table),
        "images": len(manifest),
        "positive_images": int(positive),
        "negative_images": int(negative),
        "localization_eligible_positive_images":
            int(localization_eligible),
    }


summary_rows = [
    summarize_split(
        "train",
        train_manifest,
        train_patients
    ),

    summarize_split(
        "validation",
        val_manifest,
        val_patients
    ),

    summarize_split(
        "test",
        test_manifest,
        test_patients
    ),
]


summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "split_summary.csv",
    index=False
)


# --------------------------------------------------
# OUTPUT
# --------------------------------------------------

print("\n=== PATIENT COUNTS ===")

print(
    f"Train patients:      "
    f"{len(train_patients)}"
)

print(
    f"Validation patients: "
    f"{len(val_patients)}"
)

print(
    f"Test patients:       "
    f"{len(test_patients)}"
)


print("\n=== IMAGE AND CLASS COUNTS ===")

print(
    summary_df.to_string(index=False)
)


# --------------------------------------------------
# FINAL VALIDATION
# --------------------------------------------------

assert (
    len(train_manifest)
    + len(val_manifest)
    + len(test_manifest)
    == 5250
)

assert (
    len(train_patients)
    + len(val_patients)
    + len(test_patients)
    == 875
)


print("\n[PASS] Patient-level split completed successfully.")

print(
    "\nSplit files saved inside:"
)

print(OUTPUT_DIR)

print(
    "\nIMPORTANT: Freeze these split files. "
    "Do not regenerate them for later experiments."
)