from pathlib import Path
import csv

import numpy as np
from PIL import Image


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

MASK_CSV = (
    DATASET_ROOT
    / "attention_label"
    / "results_img_LIDC_factual.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "masks"
)


# --------------------------------------------------
# SETUP
# --------------------------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

csv.field_size_limit(1_000_000_000)

EXPECTED_HEIGHT = 224
EXPECTED_WIDTH = 224
EXPECTED_VALUES = EXPECTED_HEIGHT * EXPECTED_WIDTH


print("\n=== NODULE-XAI MASK CONVERSION ===\n")

print(f"Input CSV:")
print(MASK_CSV)

print(f"\nOutput directory:")
print(OUTPUT_DIR)


# --------------------------------------------------
# CONVERSION
# --------------------------------------------------

converted_count = 0
empty_mask_count = 0
invalid_count = 0

empty_mask_names = []


with open(
    MASK_CSV,
    "r",
    encoding="utf-8",
    newline=""
) as csv_file:

    reader = csv.DictReader(csv_file)

    for row in reader:

        image_name = row["img_idx"]
        attention_text = row["attention"]

        # Remove the square brackets from the textual
        # representation so NumPy can efficiently parse
        # the comma-separated numbers.
        cleaned = (
            attention_text
            .replace("[", "")
            .replace("]", "")
        )

        values = np.fromstring(
            cleaned,
            sep=",",
            dtype=np.float32
        )

        # --------------------------------------------------
        # VALIDATE NUMBER OF PIXELS
        # --------------------------------------------------

        if values.size != EXPECTED_VALUES:

            print(
                f"[FAIL] {image_name}: "
                f"expected {EXPECTED_VALUES} values, "
                f"found {values.size}"
            )

            invalid_count += 1
            continue


        # --------------------------------------------------
        # RESHAPE INTO 224 x 224 MASK
        # --------------------------------------------------

        mask = values.reshape(
            EXPECTED_HEIGHT,
            EXPECTED_WIDTH
        )


        # --------------------------------------------------
        # CONVERT TO BINARY
        # --------------------------------------------------

        mask_binary = (
            mask > 0.5
        ).astype(np.uint8)


        # --------------------------------------------------
        # CHECK EMPTY MASK
        # --------------------------------------------------

        if mask_binary.sum() == 0:

            empty_mask_count += 1
            empty_mask_names.append(image_name)


        # --------------------------------------------------
        # SAVE AS PNG
        #
        # 0   -> black
        # 255 -> white
        # --------------------------------------------------

        mask_png = mask_binary * 255

        output_path = (
            OUTPUT_DIR
            / image_name
        )

        Image.fromarray(
            mask_png,
            mode="L"
        ).save(output_path)


        converted_count += 1


        if converted_count % 500 == 0:

            print(
                f"Converted "
                f"{converted_count}/2625 masks..."
            )


# --------------------------------------------------
# VERIFY SAVED FILES
# --------------------------------------------------

print("\n=== VERIFYING SAVED MASK FILES ===\n")

saved_files = sorted(
    OUTPUT_DIR.glob("*.png")
)

wrong_dimensions = []
wrong_pixel_values = []


for mask_path in saved_files:

    with Image.open(mask_path) as image:

        if image.size != (
            EXPECTED_WIDTH,
            EXPECTED_HEIGHT
        ):
            wrong_dimensions.append(
                mask_path.name
            )

        array = np.array(image)

        unique_values = set(
            np.unique(array).tolist()
        )

        if not unique_values.issubset(
            {0, 255}
        ):
            wrong_pixel_values.append(
                mask_path.name
            )


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print(f"Converted masks: {converted_count}")
print(f"Saved PNG masks: {len(saved_files)}")
print(f"Empty masks: {empty_mask_count}")
print(f"Invalid masks: {invalid_count}")

print(
    f"Masks with incorrect dimensions: "
    f"{len(wrong_dimensions)}"
)

print(
    f"Masks with unexpected pixel values: "
    f"{len(wrong_pixel_values)}"
)


print("\nEmpty mask samples:")

for image_name in empty_mask_names:
    print(f"  {image_name}")


# --------------------------------------------------
# HARD VALIDATION
# --------------------------------------------------

assert converted_count == 2625
assert len(saved_files) == 2625
assert empty_mask_count == 8
assert invalid_count == 0
assert len(wrong_dimensions) == 0
assert len(wrong_pixel_values) == 0


print(
    "\n[PASS] All explanation masks "
    "converted successfully."
)

print(
    "\nIMPORTANT: Empty masks remain stored, "
    "but will not be used for localization metrics."
)