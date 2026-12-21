# Nodule-XAI: Research methodology, evidence, and current status

**Research snapshot:** 21 December 2026  
**Repository:** `shajiaalianwar55/xai-nodule-research-shared`  
**Working branch:** `feature/evaluation`

This document records what has been implemented and evaluated in the shared Integrated Gradients (IG) and Grad-CAM research project. It distinguishes completed classifier testing, validation-only explanation experiments, frozen evaluation decisions, and pending held-out XAI experiments.

The current research question is: how do two attribution methods compare in their agreement with reference nodule masks, faithfulness to the shared classifier, stability under small input perturbations, and computational runtime?

## 1. Current status at a glance

| Component | Status | Evidence |
|---|---|---|
| Dataset integrity and patient-level splitting | Completed | [Data audit](data_audit.md), [split summary](../data_manifests/split_summary.csv) |
| Shared ResNet18 classifier | Trained, frozen, and tested | [Training history](../outputs/metrics/training_history.csv), [test predictions](../outputs/predictions/predictions.csv) |
| Integrated Gradients implementation | Implemented | [IG core](../src/explainers/integrated_gradients.py), [method settings](../configs/integrated_gradients.yaml) |
| Grad-CAM implementation and layer selection | Implemented and frozen | [Grad-CAM core](../src/explainers/gradcam.py), [findings](../research_notes/gradcam_findings.md) |
| Shared localization threshold | Selected using validation data; frozen | [Selection results](../outputs/metrics/validation_shared_top_fraction_summary.csv) |
| Faithfulness | Validation pilot completed; final protocol frozen | [Random-control summary](../outputs/metrics/validation_faithfulness_random_summary.csv) |
| Robustness | Validation pilot completed; final protocol frozen | [Robustness summary](../outputs/metrics/validation_robustness_summary.csv) |
| Runtime | Protocol frozen; final benchmark pending | [Shared configuration](../configs/evaluation.yaml) |
| Final combined XAI evaluation | Runner implemented; validation smoke test passed; full test run pending | [Combined runner](../scripts/run_final_evaluation.py); local terminal output reported a successful one-image validation run |
| Final qualitative comparisons and uncertainty analysis | Pending | To be based on the frozen test evaluation |

The shared [evaluation configuration](../configs/evaluation.yaml) is the authoritative source for the current joint experimental policy. Earlier single-method notes contain provisional statements about thresholding and target class; those have since been superseded by the shared configuration.

## 2. Dataset and data quality

### Purpose

The classifier learns whether a CT image contains a lung nodule. The associated explanation masks provide spatial reference regions for comparing attribution maps, independently of the classifier's accuracy.

### Dataset audit

The project uses the Nodule-XAI image dataset derived from LIDC-IDRI. The repository audit recorded:

| Item | Count |
|---|---:|
| Total images | 5,250 |
| Positive images | 2,625 |
| Negative images | 2,625 |
| Unique patients overall | 875 |
| Patients represented in both classes | 619 |
| Explanation records | 2,625 |
| Empty masks | 8 |
| Unexpected mask dimensions | 0 |
| Positive images missing a mask record | 0 |
| Corrupted images | 0 |

The eight empty reference masks were retained as records but excluded from localization evaluation. This leaves 2,617 eligible positive images across the three splits. The original files have varied stored PNG dimensions; preprocessing standardizes the classifier input to 224 × 224.

### Patient-level split

Patient identifiers, rather than individual images, were used as the splitting unit to avoid evaluating the model on other images from patients it had already seen during training.

| Split | Patients | Images | Positive | Negative | Localization eligible |
|---|---:|---:|---:|---:|---:|
| Train | 612 | 3,582 | 1,770 | 1,812 | 1,764 |
| Validation | 131 | 888 | 443 | 445 | 443 |
| Test | 132 | 780 | 412 | 368 | 410 |
| Total | 875 | 5,250 | 2,625 | 2,625 | 2,617 |

The three committed manifests were independently checked for patient IDs. Train/validation, train/test, and validation/test intersections each contained zero shared patients.

**Evidence:** [Data audit](data_audit.md), [train manifest](../data_manifests/train_manifest.csv), [validation manifest](../data_manifests/val_manifest.csv), [test manifest](../data_manifests/test_manifest.csv), [split summary](../data_manifests/split_summary.csv).

## 3. Shared classifier

### Input preprocessing

The shared data loader converts each image to grayscale, repeats it into three channels, resizes it to 224 × 224, converts pixel values to a tensor, and applies ImageNet normalization.

The three channels are repeated grayscale values before normalization; they are not three independently acquired CT modalities.

- ImageNet mean: `[0.485, 0.456, 0.406]`
- ImageNet standard deviation: `[0.229, 0.224, 0.225]`

Both explanation methods use identical preprocessing and the same frozen model in evaluation mode.

### Training configuration

| Setting | Value |
|---|---|
| Architecture | ResNet18 |
| Initialization | ImageNet pretrained |
| Output classes | 0: no nodule; 1: nodule present |
| Batch size | 16 |
| Maximum epochs | 15 |
| Loss | Cross entropy |
| Optimizer | AdamW |
| Initial learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Learning-rate scheduler | ReduceLROnPlateau, validation metric maximization; factor 0.5, patience 2 |
| Augmentation | None, according to the saved config |
| Seed | 42 |
| Checkpoint selection | Highest validation AUROC |
| Training hardware | Tesla T4 (saved configuration) |

The final classification layer was replaced with a two-output linear layer. The saved training history records a peak validation AUROC of 0.996048 at epoch 13, with validation accuracy of 0.981982 and F1 of 0.981941 at that epoch.

The same frozen checkpoint is used for both XAI methods:

```text
outputs/checkpoints/best_model_checkpoint.pt
SHA-256: ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528
```

The original model training should not be repeated for the shared explanation comparison.

### Completed classifier test evaluation

The saved predictions cover 780 test images. The confusion matrix and metrics below were recomputed from those predictions, matching the rounded README results.

| Actual / predicted | Predicted negative | Predicted positive |
|---|---:|---:|
| Negative | 358 | 10 |
| Positive | 5 | 407 |

| Metric | Test value |
|---|---:|
| Accuracy | 0.9808 |
| Precision | 0.9760 |
| Sensitivity | 0.9879 |
| Specificity | 0.9728 |
| F1 | 0.9819 |
| AUROC | 0.9966 |

These are classifier performance results, not explanation performance results.

**Evidence:** [Data loader](../src/data/dataset.py), [model configuration](../configs/model_resnet18.yaml), [classifier construction](../src/models/resnet_classifier.py), [training history](../outputs/metrics/training_history.csv), [test predictions](../outputs/predictions/predictions.csv).

## 4. Explanation methods

Both methods explain the pre-softmax score for **class 1 (nodule present)** and supply standardized 224 × 224 attribution maps for evaluation. The weights and predictions of the classifier are not altered to generate explanations.

### Integrated Gradients (IG)

**Purpose:** Attribute the target class score to input features by integrating gradients along a path from a reference image to the actual image.

The implemented approach:

1. Construct a true-black image in original pixel space and normalize it using the same preprocessing parameters.
2. Interpolate from the baseline to the actual normalized image.
3. Evaluate target-logit gradients at 100 evenly spaced nonzero interpolation points using the right Riemann rule.
4. Multiply the average gradient by the difference between input and baseline.
5. Sum the resulting attribution across the three input channels.
6. Retain positive attribution values.
7. Divide by the maximum positive attribution, if nonzero, to form the standardized 2D map.

The IG true-black baseline is an attribution-method setting. It is separate from the normalized-zero **replacement** used in the faithfulness experiment.

**Implementation:** [IG core](../src/explainers/integrated_gradients.py), [IG configuration](../configs/integrated_gradients.yaml), [single-image runner](../scripts/run_integrated_gradients.py).

### Grad-CAM

**Purpose:** Use class-specific gradients and convolutional activations to identify spatial regions that support the target score.

The implemented approach:

1. Capture feature maps from `model.layer4`.
2. Backpropagate the target-class logit to the feature maps.
3. Average the corresponding gradients over spatial dimensions to obtain one weight per channel.
4. Compute a weighted sum of the feature maps and apply ReLU.
5. Min-max normalize the native spatial CAM.
6. Resize the resulting 7 × 7 map to 224 × 224 using bilinear interpolation, with `align_corners=False`.

The final residual stage was selected after a comparison of three candidate layers on five validation images. The comparison did not establish superior localization performance for one layer. `model.layer4` was selected for its architectural placement before global average pooling and for a clear, reproducible definition of the target layer.

**Implementation and evidence:** [Grad-CAM core](../src/explainers/gradcam.py), [Grad-CAM configuration](../configs/gradcam.yaml), [layer comparison script](../scripts/compare_gradcam_layers_validation.py), [Grad-CAM findings](../research_notes/gradcam_findings.md), [single-image runner](../scripts/run_gradcam.py).

### Method differences relevant to interpretation

IG operates at input-pixel resolution. Grad-CAM starts with a 7 × 7 feature map and is interpolated to the evaluation resolution. Therefore a common 224 × 224 map shape does not imply identical native spatial detail. The different map granularity is a plausible contributor to observed stability differences, but the present experiments do not isolate its causal effect.

## 5. Shared localization protocol

### Purpose

Measure agreement between the locations highlighted by an attribution method and the provided reference nodule mask.

- **Pointing Game:** whether the highest-scoring attribution pixel lies within the reference mask.
- **Intersection over Union (IoU):** intersection size divided by union size for the predicted binary mask and reference mask.
- **Dice coefficient:** twice their intersection size divided by their combined sizes.

Both IoU and Dice require converting continuous attribution maps into binary masks. To avoid optimizing a separate threshold for each method, the same top-pixel-fraction rule was selected on 20 validation patients.

### Completed validation-only threshold experiment

| Top fraction (%) | Shared mean Dice | Shared mean IoU |
|---:|---:|---:|
| 0.5 | 0.2332 | 0.1410 |
| 1.0 | 0.3291 | 0.2111 |
| 1.5 | 0.3718 | 0.2436 |
| 2.0 | 0.3870 | 0.2544 |
| **2.5** | **0.3896** | **0.2554** |
| 3.0 | 0.3871 | 0.2529 |
| 4.0 | 0.3775 | 0.2449 |

The selected rule of retaining the top 2.5% of attribution pixels maximized the shared mean Dice among the evaluated candidates. At that selected fraction:

| Method | Mean Dice | Mean IoU |
|---|---:|---:|
| Integrated Gradients | 0.3187 | 0.1932 |
| Grad-CAM | 0.4606 | 0.3176 |

Grad-CAM showed higher mean reference-mask overlap on the validation subset. These values informed threshold selection and are not held-out localization results.

### Frozen final localization experiment

- 410 positive test images having valid, nonempty reference masks.
- Same 224 × 224 evaluation grid, target class, masks, and metrics for both methods.
- Shared top fraction: 0.025.
- All eligible positive images are included, even if the classifier predicted a negative class.
- Held-out results, including Pointing Game, remain pending.

**Evidence:** [Shared percentile selection](../scripts/select_shared_percentile.py), [method-level validation summary](../outputs/metrics/validation_top_fraction_method_summary.csv), [shared validation summary](../outputs/metrics/validation_shared_top_fraction_summary.csv), [localization metrics](../src/evaluation/localization.py), [evaluation configuration](../configs/evaluation.yaml).

## 6. Shared faithfulness protocol

### Purpose

Evaluate whether removing the pixels ranked as important by an explanation affects the classifier's target-class probability. The confidence drop is:

```text
original target-class probability - perturbed target-class probability
```

A positive drop indicates that the masking intervention reduced the model's confidence. A random masking control helps distinguish targeted removal effects from changes caused by masking pixels generically.

### Completed validation experiment

Twenty positive validation images from distinct patients were evaluated. The committed curves contain 720 rows (20 images × 2 methods × 3 replacements × 6 fractions, including the unmasked case).

Candidate replacement strategies:

- True-black image: normalized representation of original pixel intensity zero.
- Normalized zero: model-input tensor values set to zero, corresponding to the normalization means in original channel space.
- Blurred image: strongly smoothed version of the input.

Removal fractions: 1%, 2.5%, 5%, 10%, and 20% of the image pixels. The random control used the same removal fraction, ten repetitions, and seed 42. Both explanation methods were compared with the same random control within each image/replacement/fraction.

### Validation results

The following means are aggregated over the validation images and all five nonzero removal fractions.

| Replacement | IG mean drop | Grad-CAM mean drop | Random mean drop | IG advantage over random | Grad-CAM advantage over random |
|---|---:|---:|---:|---:|---:|
| True black | 0.8721 | 0.5808 | 0.1638 | 0.7083 | 0.4170 |
| Normalized zero | 0.3366 | 0.1376 | 0.1131 | 0.2235 | 0.0245 |
| Blurred image | 0.0535 | 0.0011 | 0.0124 | 0.0411 | -0.0113 |

The normalized-zero results demonstrate that both methods exceeded the random control on average in the validation study, with a greater mean advantage for IG. The much stronger drops under true-black replacement and weaker drops under blur demonstrate sensitivity to the intervention itself.

For normalized-zero replacement, mean fractions of non-increasing consecutive confidence steps were 0.81 for IG and 0.76 for Grad-CAM. Deletion curves need not be perfectly monotonic.

### Frozen final faithfulness experiment

- 132 correctly predicted positive test images, one deterministic image per patient, recorded in the shared subset manifest.
- Explain class 1 for both methods.
- Remove the top 1%, 2.5%, 5%, 10%, and 20% using normalized-zero replacement.
- Ten matched random repetitions per removal fraction, seed 42.
- Record target probabilities, confidence drops, deletion curves, and comparison against the random control.
- Full held-out experiment pending.

The sample rule conditions the experiment on correctly classified positives. Its results will not establish faithfulness for incorrectly classified positives or negative images. Normalized-zero masking can still generate out-of-distribution inputs; deletion scores should not be interpreted as direct proof of clinical reasoning.

**Evidence:** [Faithfulness core](../src/evaluation/faithfulness.py), [protocol selection](../scripts/select_faithfulness_protocol.py), [random control](../scripts/validate_faithfulness_random_control.py), [validation curves](../outputs/metrics/validation_faithfulness_curves.csv), [per-fraction summary](../outputs/metrics/validation_faithfulness_summary.csv), [random comparison](../outputs/metrics/validation_faithfulness_random_summary.csv), [monotonicity summary](../outputs/metrics/validation_faithfulness_monotonicity.csv), [shared test subset](../data_manifests/faithfulness_subset.csv).

## 7. Shared robustness protocol

### Purpose

Measure whether standardized attribution maps stay similar when the same image undergoes a small intensity perturbation, and whether the classifier itself remains consistent.

A method may produce an attribution map that changes substantially despite the target prediction remaining stable. Robustness is therefore complementary to localization and faithfulness.

### Completed validation experiment

The pilot used 20 correctly predicted positive validation images from separate patients. Perturbations were applied in the unnormalized 0-to-1 grayscale intensity space, then clipped and normalized again before model inference:

- Additive brightness offset -0.05.
- Additive brightness offset +0.05.
- Gaussian noise with mean 0 and standard deviation 0.01, one seeded realization per image.

A brightness offset of 0.05 means 5% of the full intensity range, rather than a relative 5% increase in each pixel. The same perturbed image is used for both explanation methods.

Two complementary explanation stability metrics were used:

- **Pearson correlation:** similarity of the aligned, flattened attribution values. Higher correlation indicates stronger linear association, but does not itself establish identical magnitudes.
- **Top-fraction IoU:** spatial overlap of the top 2.5% attribution pixels before and after perturbation.

Classifier behavior was assessed using absolute target-class probability change and whether the predicted class stayed the same. Constant/degenerate maps are flagged and excluded from similarity aggregation.

### Validation results

| Perturbation | IG mean Pearson | Grad-CAM mean Pearson | IG mean top-fraction IoU | Grad-CAM mean top-fraction IoU |
|---|---:|---:|---:|---:|
| Brightness -0.05 | 0.9624 | 0.9977 | 0.7211 | 0.8859 |
| Brightness +0.05 | 0.9649 | 0.9992 | 0.7601 | 0.9368 |
| Gaussian noise (SD 0.01) | 0.4162 | 0.9963 | 0.1927 | 0.8351 |

All 20 predictions remained unchanged under each perturbation. Mean absolute target-probability change was 0.00656 for the negative brightness offset, 0.00531 for the positive brightness offset, and 0.00816 for Gaussian noise. There were no degenerate maps in these validation comparisons.

Grad-CAM demonstrated greater observed stability under the three selected perturbations. The difference was particularly large under Gaussian noise. Because native map resolution differs between methods, this evidence should not be interpreted as proof of a general causal robustness advantage.

### Frozen final robustness experiment

Use the same 132-patient subset as faithfulness, the three validated perturbations, top fraction 0.025, and seed 42. Report all pairs and separately the pairs with unchanged classifier predictions. The final held-out robustness experiment remains pending.

One noise realization per image is sufficient for reproducing this particular pilot protocol, but does not characterize the full distribution of possible noise effects.

**Evidence:** [Robustness core](../src/evaluation/robustness.py), [validation script](../scripts/validate_robustness_protocol.py), [per-image results](../outputs/metrics/validation_robustness_results.csv), [validation summary](../outputs/metrics/validation_robustness_summary.csv), [unit tests](../tests/test_robustness.py).

## 8. Runtime protocol (frozen, not yet benchmarked)

### Purpose

Compare computation time under equivalent conditions. The final shared benchmark will use the same 132-patient subset and a single Kaggle Tesla T4 GPU.

- Batch size: one.
- Five warm-up runs per method using a validation image.
- Three measured repetitions per image and method.
- CUDA synchronization before and after each measured explanation.
- Include explanation calculation and transfer of the resulting map to CPU.
- Exclude model loading, image loading, and file saving.
- Save individual timing measurements and report mean, median, and standard deviation.

No final runtime comparison has been completed. Local development timings from different laptops are unsuitable for the headline cross-method runtime comparison.

**Evidence:** [Frozen runtime configuration](../configs/evaluation.yaml).

## 9. Interpretation and limitations

The validation evidence suggests three different empirical patterns:

| Question | Validation observation |
|---|---|
| Which method showed stronger mask overlap at the selected threshold? | Grad-CAM (mean Dice and IoU) |
| Which method caused greater mean confidence drops relative to random masking? | IG |
| Which method remained more similar under small intensity changes? | Grad-CAM |
| Which method is faster under the frozen common hardware protocol? | Not yet measured |

The project does not support a universal winner at this stage. A method may score well on one evaluation dimension while behaving differently on another.

Important limitations:

1. Validation results are preliminary, and some were used to select evaluation choices. The full held-out XAI experiments have not been reported.
2. The patient-level subset limits within-patient duplication in faithfulness and robustness, but both methods are paired on the same cases. Localization has multiple images per patient. Any uncertainty analysis should account for patient grouping.
3. Pixel replacement changes the input and may introduce artifacts. Sensitivity to the replacement strategy was observed directly.
4. Grad-CAM and IG have different native spatial granularity, complicating map-stability comparisons.
5. The dataset is a particular curated CT-image collection. External validation and evidence of clinical utility have not been established.
6. A reference-mask match is a localization measure; it does not establish that the model relied exclusively on the nodule.
7. Confidence-drop, agreement, and stability findings should not be treated as proof that an explanation is causally correct or safe for clinical decision-making.
8. The aggregate CSV values alone do not establish statistical significance. Patient-level paired confidence intervals and, where appropriate, prespecified statistical tests remain to be performed.

## 10. Reproducibility and remaining work

### Existing evidence to preserve

- Dataset checks, patient manifests and split summary.
- Frozen classifier, checkpoint checksum, training history, and saved test predictions.
- Method settings, reusable attribution code, and verified validation examples.
- Shared localization, faithfulness, robustness, and runtime configuration.
- Validation metrics and underlying per-image CSVs.
- Unit tests for the shared evaluation metrics.

The raw dataset and model checkpoint should be obtained through the approved shared storage, rather than committed to Git. See the [repository handoff guide](gradcam_teammate_workflow.md).

### Planned final evaluation

1. Completed: apply and smoke-test the combined evaluation runner on validation data. The reported local run used CPU, one warm-up per method, and validation image `LIDC-IDRI-0010-0.png`. It ended with `[PASS] validation_smoke complete`. This checks integration only; the held-out test run remains pending.
2. Prepare the frozen dataset, processed masks, checkpoint and source on Kaggle; verify hashes, manifests and environment.
3. Execute the full held-out protocol without changing settings in response to test outcomes.
4. Preserve per-image and per-repeat outputs and run metadata; summarize paired method comparisons.
5. Report uncertainty and representative qualitative failure cases, with findings and limitations separated from interpretation.

This research snapshot records existing work. It is not a claim that the final XAI evaluation has been completed.
