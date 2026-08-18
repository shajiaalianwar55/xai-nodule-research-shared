# Grad-CAM Findings

Documentation of evidence obtained from the validation-only Grad-CAM layer
comparison, the frozen target-layer decision, and the verified single-image
runner outputs. Target-class policy and shared evaluation settings remain
unfrozen pending joint Grad-CAM / Integrated Gradients agreement.

---

## Environment

- Researcher: Grad-CAM researcher (local development)
- Date: 2026-08-19
- Git commit: not recorded in repository run outputs
- Laptop / GPU: local Windows development environment (`.venv`); Step 6D runner used CPU (`device: cpu`, `cuda_available: false`)
- PyTorch version: `2.10.0+cpu` (recorded in Step 6D runner metadata)
- Validation comparison script: `scripts/compare_gradcam_layers_validation.py`
- Validation comparison run: completed successfully (`last_exit_code: 0`)
- Single-image runner: `scripts/run_gradcam.py`
- Single-image runner verification: completed successfully for `LIDC-IDRI-0010-0.png` with `--target-class 1` and `--manifest data_manifests/val_manifest.csv` (`last_exit_code: 0`)

---

## Frozen classifier

- Model: ResNet18, 2 output classes
- Class mapping: `0 = no nodule`, `1 = nodule present`
- Model construction for Grad-CAM: `create_resnet18_classifier(num_classes=2, pretrained=False)`
- Checkpoint path: `outputs/checkpoints/best_model_checkpoint.pt`
- Checkpoint loading: `checkpoint["model_state_dict"]`
- Model mode during Grad-CAM: `model.eval()`
- Checkpoint SHA-256 (verified): `ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528`

---

## Preprocessing

Shared repository preprocessing used via `NoduleDataset`:

1. grayscale input
2. repeat to 3 channels
3. resize to 224 × 224
4. convert to PyTorch tensor
5. ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)

This preprocessing was not modified for Grad-CAM.

---

## Validation data used

- Manifest: `data_manifests/val_manifest.csv`
- Split used: **validation only**
- Selection rule: localization-eligible positive validation images (`label == 1` and `localization_eligible == true`), sorted by `image_id`, first 5 rows
- Number of validation images: **5**
- Validation image IDs:
  1. `LIDC-IDRI-0010-0.png`
  2. `LIDC-IDRI-0010-1.png`
  3. `LIDC-IDRI-0010-2.png`
  4. `LIDC-IDRI-0025-0.png`
  5. `LIDC-IDRI-0040-0.png`
- Expert mask source: `data/processed/masks/{image_id}`
- Test manifest: **not used**
- 410-case test subset: **not accessed and not evaluated**

Selection record: `outputs/explanations/gradcam/validation_layer_comparison/selected_validation_images.csv`

---

## Method choices (current status)

### Candidate layers tested

The following candidate convolutional layers were compared on validation images only:

1. `model.layer4`
2. `model.layer4.1`
3. `model.layer4.1.conv2`

### Final target layer

**FROZEN — `model.layer4`**

Recorded in `configs/gradcam.yaml`.

### Why this layer

`model.layer4` was selected after validation-only comparison based on architectural appropriateness and documentation clarity, **not** because it was shown to be quantitatively or qualitatively superior on the validation set.

Justification:

- `model.layer4` is the final residual stage immediately before global average pooling.
- For the verified 224 × 224 input, its output is a 512-channel spatial representation with shape `[B, 512, 7, 7]`.
- In this ResNet18, `model.layer4.1` produces the same final stage output as `model.layer4`, so it does not provide an independent advantage.
- `model.layer4.1.conv2` is an intermediate pre-BN, pre-residual-add, pre-final-ReLU tensor rather than the final activated block output.
- The validation comparison on five validation examples did **not** establish a clear qualitative localization-quality winner among the three candidates.
- `model.layer4` was therefore chosen as the clearest conventional final-stage target for documentation and reproducibility.

### Target class used in this validation study

- Target class: **1** (nodule present)
- Status: **provisional validation-study choice**
- Explicit note recorded in outputs: `validation_study_choice_not_final_frozen_policy`
- This is **NOT** the final frozen target-class policy.

### Final target-class policy

**UNFROZEN — not selected.**

### ReLU

Current Grad-CAM core applies ReLU to the weighted activation map.

Status: **recorded in `configs/gradcam.yaml`** (`apply_relu: true`).

### Upsampling

Current resize uses bilinear interpolation with `align_corners: false` to upsample the normalized CAM to input spatial size (224 × 224).

Status: **recorded in `configs/gradcam.yaml`**.

### Normalization

Current Grad-CAM core min–max normalizes the raw ReLU CAM at feature-map resolution before optional resize.

Status: **recorded in `configs/gradcam.yaml`** (`method: min_max`, `epsilon: 1e-8`).

### Output resolution

- Raw CAM resolution: **7 × 7**
- Resized visualization CAM resolution: **224 × 224**
- Input / preprocessing resolution: **224 × 224**

Status: **recorded in `configs/gradcam.yaml`** for Grad-CAM outputs. Shared final evaluation output-map policy with Integrated Gradients remains pending.

---

## Validation comparison outputs

Summary file:

- `outputs/explanations/gradcam/validation_layer_comparison/comparison_summary.csv`

Numerical outputs per image and candidate layer:

- `raw_cam.npy` (7 × 7)
- `normalized_cam.npy` (7 × 7)
- `resized_cam.npy` (224 × 224)
- `metadata.json`

Figures:

- Per-image/per-layer overlays under `outputs/figures/gradcam/validation_layer_comparison/{image_id}/`
- Per-image candidate-layer comparison figures: `{image_id}_candidate_layer_comparison.png`

Grad-CAM computations completed in this validation comparison: **15** (5 validation images × 3 candidate layers).

No test-set images were used.

For each image, `target_score` was identical across all three candidate layers in `comparison_summary.csv`. This is expected because the target score comes from the final classifier logits, not from the hooked layer.

---

## Single-image runner verification

Verified using:

```text
python scripts/run_gradcam.py --image-id LIDC-IDRI-0010-0.png --target-class 1 --manifest data_manifests/val_manifest.csv
```

Results:

- Runner completed successfully (`last_exit_code: 0`).
- Manifest used: `data_manifests/val_manifest.csv`
- Split: validation
- Frozen target layer used: `model.layer4`
- Target class supplied explicitly: `1` (provisional validation-study choice, not final policy)
- Outputs saved under:
  - `outputs/explanations/gradcam/LIDC-IDRI-0010-0.png/`
  - `outputs/figures/gradcam/LIDC-IDRI-0010-0.png/overlay.png`

Saved runner artifacts for `LIDC-IDRI-0010-0.png`:

- `raw_cam.npy`
- `normalized_cam.npy`
- `resized_cam.npy`
- `metadata.json`
- `original_image.png`
- `overlay.png`

This verification does **not** establish localization accuracy. It confirms that the reproducible runner produces the expected artifact set on a real validation image.

---

## Step 7 numerical artifact verification

Direct NumPy verification was performed on the Step 6D runner outputs for `LIDC-IDRI-0010-0.png`:

### `raw_cam.npy`

- shape: `(7, 7)`
- dtype: `float32`
- finite: `True`
- minimum: `0.0`
- maximum: `0.33257195353507996`

### `normalized_cam.npy`

- shape: `(7, 7)`
- dtype: `float32`
- finite: `True`
- minimum: `0.0`
- maximum: `1.0`

### `resized_cam.npy`

- shape: `(224, 224)`
- dtype: `float32`
- finite: `True`
- minimum: `0.0`
- maximum: `0.99757319688797`

### Metadata vs array consistency

- `native_cam_resolution` in metadata: `[7, 7]` — matches raw and normalized CAM shapes
- `resized_cam_resolution` in metadata: `[224, 224]` — matches resized CAM shape

These checks confirm artifact integrity and output-contract consistency. They do **not** by themselves establish localization performance.

---

## Validation observations

### What changed when the target layer changed?

Qualitative review of the generated validation overlays suggests that, for the five validation images inspected, the three candidate layers (`layer4`, `layer4.1`, `layer4.1.conv2`) produced **broadly similar** Grad-CAM patterns.

No substantial qualitative differences were obvious in the saved candidate-layer comparison figures for the reviewed examples (including `LIDC-IDRI-0010-0.png`, `LIDC-IDRI-0025-0.png`, and `LIDC-IDRI-0040-0.png`).

This is a **qualitative visual observation only**. No numeric layer ranking was performed.

### Were maps coarse or focused?

The saved maps appear **coarse** at attribution level because the raw CAM resolution is 7 × 7 before bilinear upsampling to 224 × 224.

After upsampling, the heatmaps look smooth but remain spatially broad rather than tightly localized to small nodule regions.

### Did changing the target class change the map?

Not assessed in the validation layer comparison run (that run used `target_class=1` only).

A separate smoke test (`tests/test_gradcam.py`) verified that Grad-CAM executes for both class 0 and class 1 on one validation image using a provisional layer (`model.layer4`), with unchanged model weights after backward propagation.

### Visual overlap with expert masks

Qualitative review of the generated overlays suggests that high-activation Grad-CAM regions often **visually overlap** the expert-mask regions on the reviewed validation examples.

Important limitations:

- Visual overlap does **not** establish quantitative localization accuracy.
- Grad-CAM activations often appear **much broader** than the expert mask on the reviewed examples.
- No IoU, Dice, Pointing Game, thresholding, or other localization metric was calculated in this step.

---

## Example explanations (validation study)

Representative reviewed validation examples:

### `LIDC-IDRI-0010-0.png`

- Patient: `LIDC-IDRI-0010`
- Target class used: 1 (provisional validation-study choice)
- Candidate layers tested: `layer4`, `layer4.1`, `layer4.1.conv2`
- Target score: `3.6455917358398438`
- Qualitative note: coarse heatmap centered on a bright nodule-like region; expert mask sits within the high-activation area but is much smaller than the heatmap

### `LIDC-IDRI-0025-0.png`

- Patient: `LIDC-IDRI-0025`
- Target class used: 1 (provisional validation-study choice)
- Qualitative note: three candidate layers appear broadly similar; high activation overlaps the expert-mask region in the combined overlay

### `LIDC-IDRI-0040-0.png`

- Patient: `LIDC-IDRI-0040`
- Target class used: 1 (provisional validation-study choice)
- Qualitative note: three candidate layers appear broadly similar; peak activation overlaps the expert-mask region, but the heatmap is broader than the mask

These examples are for validation documentation only. They supported the target-layer review but did **not** establish quantitative localization superiority for any candidate layer.

### `LIDC-IDRI-0010-0.png` — runner verification example

- Patient: `LIDC-IDRI-0010`
- Frozen target layer used: `model.layer4`
- Target class used: 1 (provisional validation-study choice)
- Target score: `3.6455917358398438`
- Runner metadata checkpoint SHA-256: `ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528`
- Qualitative note: overlay shows coarse heatmap centered on a nodule-like region; this visual appearance alone does not prove localization accuracy

---

## Failure cases

The README asks for failure cases. The items below are **evidence-supported limitations or negative findings** from completed validation, smoke-test, and runner work. They are **not** claims of quantitative localization failure because no localization metric was computed.

1. **Coarse native CAM resolution (observed limitation).** All reviewed validation and runner outputs used 7 × 7 native CAMs before upsampling, producing spatially coarse attributions rather than tightly focused nodule maps.

2. **Heatmaps visually broader than expert masks (observed qualitative limitation).** On reviewed validation overlays, high-activation regions often covered a much larger area than the corresponding expert nodule mask. Visual overlap was sometimes present, but this does not establish localization accuracy.

3. **No clear qualitative winner among candidate layers (observed limitation).** Across five validation images and three candidate layers (15/15 successful runs), the saved overlays appeared broadly similar. This means validation did not distinguish the candidates on qualitative localization grounds.

4. **No quantitative localization performance established (methodological limitation).** No IoU, Dice, Pointing Game, thresholding, or other localization metric was computed during Grad-CAM development to this point.

5. **No Grad-CAM execution failures observed (negative finding).** Validation comparison (15/15), smoke test, and the verified single-image runner completed without execution errors. This does not rule out future failure modes on other images or under different settings.

No additional labeled failure cases were identified from the current evidence base.

---

## Limitations

- Validation sample size is small (5 validation images).
- Candidate-layer comparison is qualitative only; no localization metric was computed.
- Target class 1 was used as a provisional validation-study choice, not a frozen policy.
- Final target layer is frozen as `model.layer4`, but this selection was based on architectural/documentation grounds rather than demonstrated localization superiority.
- The 410 positive test-case localization evaluation has **not** been performed.
- Shared Grad-CAM / Integrated Gradients evaluation settings (target-class rule, threshold policy, IoU/Dice/Pointing Game implementation, aggregation) are not yet established in this repository.
- A reasonable-looking overlay does **not** by itself demonstrate that Grad-CAM is clinically or quantitatively accurate.

---

## README alignment (requirements not yet completed)

The README requires the following before final test evaluation and final Grad-CAM/IG comparison:

1. **Target-layer selection before final test evaluation**
   - Candidate layers were compared on validation examples only.
   - Final target layer: **`model.layer4` (FROZEN and documented here and in `configs/gradcam.yaml`)**.

2. **Validation-only comparison for candidate layers**
   - Completed for 5 validation images using `val_manifest.csv` only.

3. **Documentation of target-layer justification**
   - Completed in this file and in `configs/gradcam.yaml`.

4. **Shared/frozen target-class and evaluation settings before final Grad-CAM/IG comparison**
   - README requires the same target-class rule, threshold policy, output-map resolution alignment, expert-mask alignment, and shared metric implementation for Grad-CAM and Integrated Gradients.
   - Current status: **not frozen** in this repository.

---

## Notes for final Kaggle evaluation

- 410-case test-set localization evaluation: **NOT performed**
- Validation comparison and runner verification used validation images only
- Final target layer: **FROZEN — `model.layer4`**
- Final target-class policy: **UNFROZEN — pending joint Grad-CAM / Integrated Gradients agreement**
- Grad-CAM method settings (ReLU, normalization, upsampling, output resolution) are recorded in `configs/gradcam.yaml`
- Shared localization metrics and threshold policy: **NOT established in code**
