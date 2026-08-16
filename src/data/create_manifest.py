from pathlib import Path
import csv
import re


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Nodule-XAI"
    / "LIDC-IDRI"
)

POS_DIR = DATASET_ROOT / "image" / "pos"
NEG_DIR = DATASET_ROOT / "image" / "neg"

MASK_CSV = (
    DATASET_ROOT
    / "attention_label"
    / "results_img_LIDC_factual.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data_manifests"
    / "dataset_manifest.csv"
)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def get_patient_id(filename):
    """
    Extract:
        LIDC-IDRI-0001

    from filenames such as:
        LIDC-IDRI-0001-0.png
        LIDC-IDRI-0001-0-lll.png
    """

    match = re.match(r"(LIDC-IDRI-\d{4})", filename)

    if match:
        return match.group(1)

    raise ValueError(
        f"Could not extract patient ID from: {filename}"
    )


def relative_path(path):
    """
    Store paths relative to the project folder
    instead of storing machine-specific C:\\Users\\... paths.
    """

    return path.relative_to(PROJECT_ROOT).as_posix()


# --------------------------------------------------
# LOAD POSITIVE MASK INFORMATION
# --------------------------------------------------

print("\n=== LOADING EXPLANATION INFORMATION ===\n")

csv.field_size_limit(1_000_000_000)

mask_info = {}

with open(
    MASK_CSV,
    "r",
    encoding="utf-8",
    newline=""
) as file:

    reader = csv.DictReader(file)

    for row in reader:

        image_name = row["img_idx"]
        attention = row["attention"]

        has_marked_pixels = "1.0" in attention

        mask_info[image_name] = {
            "mask_available": True,
            "mask_valid": has_marked_pixels,
            "matrix_size": row["matrix_resize"].strip(),
            "image_check": row["img_check"].strip(),
        }


print(
    f"Loaded explanation records: {len(mask_info)}"
)


# --------------------------------------------------
# BUILD MANIFEST
# --------------------------------------------------

print("\n=== BUILDING DATASET MANIFEST ===\n")

rows = []


# --------------------------------------------------
# POSITIVE IMAGES
# --------------------------------------------------

positive_images = sorted(POS_DIR.glob("*.png"))

for image_path in positive_images:

    image_name = image_path.name
    patient_id = get_patient_id(image_name)

    info = mask_info.get(image_name)

    if info is None:
        mask_available = False
        mask_valid = False
        matrix_size = ""
        image_check = ""
        localization_status = "missing_mask"

    else:
        mask_available = info["mask_available"]
        mask_valid = info["mask_valid"]
        matrix_size = info["matrix_size"]
        image_check = info["image_check"]

        if mask_valid:
            localization_status = "eligible"
        else:
            localization_status = "empty_mask"

    rows.append({
        "image_id": image_name,
        "patient_id": patient_id,
        "image_path": relative_path(image_path),

        "label": 1,
        "class_name": "positive",

        "mask_available": mask_available,
        "mask_valid": mask_valid,
        "mask_id": image_name if mask_available else "",
        "mask_matrix_size": matrix_size,
        "image_check": image_check,

        "classification_eligible": True,
        "localization_eligible": mask_valid,

        "localization_status": localization_status,

        # Filled later after patient-level splitting
        "split": "",
    })


# --------------------------------------------------
# NEGATIVE IMAGES
# --------------------------------------------------

negative_images = sorted(NEG_DIR.glob("*.png"))

for image_path in negative_images:

    image_name = image_path.name
    patient_id = get_patient_id(image_name)

    rows.append({
        "image_id": image_name,
        "patient_id": patient_id,
        "image_path": relative_path(image_path),

        "label": 0,
        "class_name": "negative",

        "mask_available": False,
        "mask_valid": False,
        "mask_id": "",
        "mask_matrix_size": "",
        "image_check": "",

        "classification_eligible": True,

        # No nodule exists, so there is no positive
        # nodule localization mask to compare against.
        "localization_eligible": False,

        "localization_status": "negative_no_nodule_mask",

        # Filled later after patient-level splitting
        "split": "",
    })


# --------------------------------------------------
# WRITE CSV
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

fieldnames = [
    "image_id",
    "patient_id",
    "image_path",

    "label",
    "class_name",

    "mask_available",
    "mask_valid",
    "mask_id",
    "mask_matrix_size",
    "image_check",

    "classification_eligible",
    "localization_eligible",
    "localization_status",

    "split",
]


with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(rows)


# --------------------------------------------------
# VALIDATION SUMMARY
# --------------------------------------------------

positive_rows = [
    row for row in rows
    if row["label"] == 1
]

negative_rows = [
    row for row in rows
    if row["label"] == 0
]

localization_rows = [
    row for row in rows
    if row["localization_eligible"]
]

empty_mask_rows = [
    row for row in rows
    if row["localization_status"] == "empty_mask"
]

patient_ids = {
    row["patient_id"]
    for row in rows
}


print(f"Manifest rows: {len(rows)}")
print(f"Positive rows: {len(positive_rows)}")
print(f"Negative rows: {len(negative_rows)}")

print(
    f"Unique patient IDs: {len(patient_ids)}"
)

print(
    f"Localization-eligible positive images: "
    f"{len(localization_rows)}"
)

print(
    f"Positive images with empty masks: "
    f"{len(empty_mask_rows)}"
)


# --------------------------------------------------
# HARD ASSERTIONS
# --------------------------------------------------

assert len(rows) == 5250
assert len(positive_rows) == 2625
assert len(negative_rows) == 2625
assert len(localization_rows) == 2617
assert len(empty_mask_rows) == 8

assert len({
    row["image_id"]
    for row in rows
}) == 5250


print("\n[PASS] Manifest validation checks passed.")

print("\nManifest saved to:")

print(OUTPUT_PATH)