from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------
# LOAD TEST MANIFEST + FROZEN CLASSIFIER PREDICTIONS
# --------------------------------------------------

manifest = pd.read_csv(
    PROJECT_ROOT
    / "data_manifests"
    / "test_manifest.csv"
)

predictions = pd.read_csv(
    PROJECT_ROOT
    / "outputs"
    / "predictions"
    / "predictions.csv"
)


merged = manifest.merge(
    predictions[
        [
            "image_id",
            "predicted_label",
            "correct",
            "positive_probability",
        ]
    ],
    on="image_id",
    how="inner",
)


# --------------------------------------------------
# FAITHFULNESS ELIGIBILITY
#
# Use correctly predicted positive examples.
# Both methods will explain class 1.
# --------------------------------------------------

eligible = merged[
    (merged["label"] == 1)
    & (merged["predicted_label"] == 1)
    & (merged["correct"] == True)
].copy()


# --------------------------------------------------
# ONE IMAGE PER PATIENT
#
# Sort first so the choice is deterministic.
# No XAI result is used to choose the sample.
# --------------------------------------------------

eligible = eligible.sort_values(
    [
        "patient_id",
        "image_id",
    ]
)

subset = (
    eligible
    .groupby(
        "patient_id",
        as_index=False,
    )
    .first()
)


# --------------------------------------------------
# SAVE
# --------------------------------------------------

output_path = (
    PROJECT_ROOT
    / "data_manifests"
    / "faithfulness_subset.csv"
)

subset.to_csv(
    output_path,
    index=False,
)


print(
    "\n=== FAITHFULNESS SUBSET ==="
)

print(
    "Eligible correctly predicted positive images:",
    len(eligible),
)

print(
    "Unique patients selected:",
    len(subset),
)

print(
    "One image per patient:",
    subset["patient_id"].nunique()
    == len(subset),
)

print(
    "\nSaved to:"
)

print(
    output_path
)

print(
    "\n[PASS] Fixed faithfulness subset created."
)