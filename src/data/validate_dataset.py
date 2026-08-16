from pathlib import Path
from collections import Counter
from PIL import Image
import csv
import hashlib
import re
import sys


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ZIP_PATH = PROJECT_ROOT / "data" / "raw" / "Nodule-XAI.zip"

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

REPORT_PATH = PROJECT_ROOT / "docs" / "data_audit.md"


EXPECTED_ZIP_HASH = (
    "fa59dd77338f12765e0c4f9de25fef463d8c89cf8bd8244628efd8b4b03fc006"
)


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def get_patient_id(filename):
    """
    Extract patient ID such as:
    LIDC-IDRI-0001
    from:
    LIDC-IDRI-0001-0.png
    """
    match = re.match(r"(LIDC-IDRI-\d{4})", filename)

    if match:
        return match.group(1)

    return None


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            sha256.update(block)

    return sha256.hexdigest()


# --------------------------------------------------
# BASIC PATH CHECK
# --------------------------------------------------

print("\n=== NODULE-XAI DATASET AUDIT ===\n")

required_paths = [
    ZIP_PATH,
    DATASET_ROOT,
    POS_DIR,
    NEG_DIR,
    MASK_CSV,
]

missing_paths = []

for path in required_paths:
    if path.exists():
        print(f"[PASS] Found: {path}")
    else:
        print(f"[FAIL] Missing: {path}")
        missing_paths.append(path)

if missing_paths:
    print("\nDataset structure is incomplete.")
    print("Fix the missing paths before continuing.")
    sys.exit(1)


# --------------------------------------------------
# ZIP HASH
# --------------------------------------------------

print("\n=== ARCHIVE CHECK ===")

actual_hash = calculate_sha256(ZIP_PATH)

print(f"Expected SHA-256: {EXPECTED_ZIP_HASH}")
print(f"Actual SHA-256:   {actual_hash}")

hash_matches = actual_hash == EXPECTED_ZIP_HASH

if hash_matches:
    print("[PASS] ZIP checksum matches our audited copy.")
else:
    print("[WARNING] ZIP checksum is different.")


# --------------------------------------------------
# IMAGE COUNTS
# --------------------------------------------------

print("\n=== IMAGE COUNTS ===")

positive_images = sorted(POS_DIR.glob("*.png"))
negative_images = sorted(NEG_DIR.glob("*.png"))

positive_count = len(positive_images)
negative_count = len(negative_images)
total_count = positive_count + negative_count

print(f"Positive images: {positive_count}")
print(f"Negative images: {negative_count}")
print(f"Total images:    {total_count}")


# --------------------------------------------------
# PATIENT IDs
# --------------------------------------------------

print("\n=== PATIENT IDS ===")

positive_patient_ids = {
    get_patient_id(image.name)
    for image in positive_images
}

negative_patient_ids = {
    get_patient_id(image.name)
    for image in negative_images
}

positive_patient_ids.discard(None)
negative_patient_ids.discard(None)

all_patient_ids = positive_patient_ids | negative_patient_ids

print(f"Unique positive patient IDs: {len(positive_patient_ids)}")
print(f"Unique negative patient IDs: {len(negative_patient_ids)}")
print(f"Unique patients overall:     {len(all_patient_ids)}")

shared_patient_ids = positive_patient_ids & negative_patient_ids

print(
    f"Patients appearing in both positive and negative folders: "
    f"{len(shared_patient_ids)}"
)


# --------------------------------------------------
# IMAGE INTEGRITY AND DIMENSIONS
# --------------------------------------------------

print("\n=== IMAGE INTEGRITY ===")

corrupted_images = []
dimension_counter = Counter()

all_images = positive_images + negative_images

for index, image_path in enumerate(all_images, start=1):

    try:
        with Image.open(image_path) as image:
            dimension_counter[image.size] += 1
            image.verify()

    except Exception as error:
        corrupted_images.append(
            (image_path.name, str(error))
        )

    if index % 1000 == 0:
        print(f"Checked {index}/{len(all_images)} images...")

print(f"Corrupted/unreadable images: {len(corrupted_images)}")
print(f"Different stored image dimensions: {len(dimension_counter)}")

print("\nMost common dimensions:")

for dimensions, count in dimension_counter.most_common(5):
    print(f"  {dimensions[0]} x {dimensions[1]}: {count} images")


# --------------------------------------------------
# EXPLANATION CSV
# --------------------------------------------------

print("\n=== EXPLANATION MASK CSV ===")

# The attention field is extremely large.
# Python's default CSV limit is too small.
csv.field_size_limit(1_000_000_000)

csv_rows = 0
csv_image_ids = set()

empty_masks = []
bad_matrix_sizes = []
bad_image_checks = []

with open(
    MASK_CSV,
    "r",
    encoding="utf-8",
    newline=""
) as csv_file:

    reader = csv.DictReader(csv_file)

    print(f"CSV columns: {reader.fieldnames}")

    for row in reader:

        csv_rows += 1

        image_name = row["img_idx"]
        attention = row["attention"]
        image_check = row["img_check"]
        matrix_resize = row["matrix_resize"]

        csv_image_ids.add(image_name)

        # A valid positive explanation should contain
        # at least one pixel marked 1.0
        if "1.0" not in attention:
            empty_masks.append(image_name)

        if matrix_resize.strip() != "(224, 224)":
            bad_matrix_sizes.append(
                (image_name, matrix_resize)
            )

        if image_check.strip().lower() != "good":
            bad_image_checks.append(
                (image_name, image_check)
            )

        if csv_rows % 500 == 0:
            print(f"Processed {csv_rows} explanation records...")


print(f"\nExplanation CSV rows: {csv_rows}")
print(f"Unique explanation image IDs: {len(csv_image_ids)}")
print(f"Empty explanation masks: {len(empty_masks)}")
print(f"Unexpected mask sizes: {len(bad_matrix_sizes)}")
print(f"Non-good img_check values: {len(bad_image_checks)}")


# --------------------------------------------------
# MASK TO IMAGE CORRESPONDENCE
# --------------------------------------------------

print("\n=== IMAGE / MASK CORRESPONDENCE ===")

positive_image_names = {
    image.name
    for image in positive_images
}

missing_masks = positive_image_names - csv_image_ids
orphan_masks = csv_image_ids - positive_image_names

print(
    f"Positive images without explanation record: "
    f"{len(missing_masks)}"
)

print(
    f"Explanation records without positive image: "
    f"{len(orphan_masks)}"
)


# --------------------------------------------------
# EXPECTED DATASET CHECKS
# --------------------------------------------------

print("\n=== EXPECTED VALUES ===")

checks = {
    "Total images = 5250": total_count == 5250,
    "Positive images = 2625": positive_count == 2625,
    "Negative images = 2625": negative_count == 2625,
    "Explanation records = 2625": csv_rows == 2625,
    "Unique positive patients = 875":
        len(positive_patient_ids) == 875,
    "No corrupted images":
        len(corrupted_images) == 0,
    "No missing positive explanation records":
        len(missing_masks) == 0,
    "All masks declared 224 x 224":
        len(bad_matrix_sizes) == 0,
}

for description, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {description}")


# --------------------------------------------------
# WRITE AUDIT REPORT
# --------------------------------------------------

report_lines = [
    "# Nodule-XAI Initial Data Audit",
    "",
    "## Archive",
    "",
    f"- SHA-256: `{actual_hash}`",
    f"- Expected checksum match: {hash_matches}",
    "",
    "## Image Counts",
    "",
    f"- Positive images: {positive_count}",
    f"- Negative images: {negative_count}",
    f"- Total images: {total_count}",
    "",
    "## Patient Counts",
    "",
    f"- Unique positive patient IDs: {len(positive_patient_ids)}",
    f"- Unique negative patient IDs: {len(negative_patient_ids)}",
    f"- Unique patient IDs overall: {len(all_patient_ids)}",
    f"- Patient IDs represented in both classes: {len(shared_patient_ids)}",
    "",
    "## Image Integrity",
    "",
    f"- Corrupted images: {len(corrupted_images)}",
    f"- Different stored PNG dimensions: {len(dimension_counter)}",
    "",
    "## Explanation Annotations",
    "",
    f"- Explanation records: {csv_rows}",
    f"- Empty masks: {len(empty_masks)}",
    f"- Unexpected mask dimensions: {len(bad_matrix_sizes)}",
    f"- Positive images without mask record: {len(missing_masks)}",
    f"- Mask records without matching positive image: {len(orphan_masks)}",
    "",
    "## Empty Mask Samples",
    "",
]

if empty_masks:

    for image_name in empty_masks:
        report_lines.append(f"- {image_name}")

else:
    report_lines.append("- None")

REPORT_PATH.write_text(
    "\n".join(report_lines),
    encoding="utf-8"
)

print("\n=== AUDIT COMPLETE ===")

print(f"Report saved to:")
print(REPORT_PATH)

print("\nDo not proceed to patient splitting until this audit is reviewed.")