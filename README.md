# Nodule-XAI | Evaluating explanation reliability in lung nodule classification

A shared research project comparing **Integrated Gradients (IG)** and **Grad-CAM** on a frozen ResNet18 classifier using CT images and reference nodule masks from Nodule-XAI (derived from LIDC-IDRI).

The objective is to investigate whether attribution methods agree with reference localization, reflect the classifier's behavior, and remain consistent under small changes to an input image. The evaluation also measures computational runtime under a common hardware protocol.

**Research status:** Classifier testing and validation-only XAI experiments are complete. Shared evaluation settings are frozen and the combined runner has passed a local validation smoke test. Full held-out XAI evaluation is still pending.

For a detailed account of the research methodology, evidence, implementation decisions, and limitations, see [Research documentation](docs/research_status.md).

## Research contributors

### Shajia Ali Anwar | Integrated Gradients

- Dataset auditing, patient-level splitting, and ResNet18 classifier development.
- Implementation of Integrated Gradients in PyTorch.
- Baseline selection, completeness testing, integration-step convergence, and attribution sign-rule experiments.
- Development of shared XAI evaluation protocols.

### Aaima Rizwan | Grad-CAM

- Implementation of the Grad-CAM explanation pipeline.
- Validation and selection of convolutional target layers.
- Heatmap generation, visualization, and qualitative analysis.

**Joint responsibilities:** Shared evaluation methodology, comparative experiments, and interpretation of findings.

## Dataset and classifier

| Split | Patients | Images |
|---|---:|---:|
| Training | 612 | 3,582 |
| Validation | 131 | 888 |
| Test | 132 | 780 |
| **Total** | **875** | **5,250** |

The dataset contains 2,625 positive and 2,625 negative images. Patient-level splitting prevents patients from appearing across splits. Eight empty explanation masks are excluded from localization evaluation. Images are converted to three-channel grayscale, resized to 224 × 224, and normalized using ImageNet parameters.

A pretrained ResNet18 was fine-tuned for binary nodule classification and selected using validation AUROC. Both explanation methods use the same frozen checkpoint.

**Completed classifier test results (780 images)**

| Accuracy | Precision | Sensitivity | Specificity | F1 | AUROC |
|---:|---:|---:|---:|---:|---:|
| 98.08% | 97.60% | 98.79% | 97.28% | 0.9819 | 0.9966 |

See the [data audit](docs/data_audit.md), [training history](outputs/metrics/training_history.csv), and [saved test predictions](outputs/predictions/predictions.csv).

## Explanation methods

| Method | Fixed implementation |
|---|---|
| Integrated Gradients | 100 right-Riemann integration steps; true-black baseline; channel-summed positive attributions |
| Grad-CAM | Final residual stage (`model.layer4`); ReLU; normalized 7 × 7 feature-map attribution resized to 224 × 224 |

Both methods explain class 1 (nodule present). See the [IG configuration](configs/integrated_gradients.yaml) and [Grad-CAM configuration](configs/gradcam.yaml).

## Key Integrated Gradients experiments

### Baseline sensitivity

An experiment on ten positive validation images from ten distinct patients compared two reference baselines while holding the classifier, target class, and 100 integration steps fixed.

| Metric | True-black baseline | Normalized-zero baseline |
|---|---:|---:|
| Pointing Game accuracy | **0.90 (9/10)** | 0.10 (1/10) |
| Mean attribution mass within reference mask | **0.2554** | 0.0601 |
| Median attribution mass within reference mask | **0.2012** | 0.0472 |

The baseline change altered the localization of the explanation considerably, without changing the classifier or its prediction on the original image. True black was selected as the frozen IG baseline because of its stronger observed localization, while retaining low completeness error.

The separate completeness comparison at 100 steps gave mean relative errors of 0.0142 for true black, 0.0070 for normalized zero, and 0.0682 for the blurred baseline. This made clear that numerical completeness and reference-mask agreement measure different properties.

### Numerical completeness and integration convergence

Completeness checks whether the sum of raw signed attributions approximates the difference between the target score for the original input and the reference baseline.

In a separate numerical-convergence experiment on ten validation images:

| Integration steps | Mean relative completeness error | Median relative completeness error |
|---:|---:|---:|
| 20 | 0.1588 | 0.0674 |
| 50 | 0.0205 | 0.0204 |
| **100** | **0.0109** | **0.0061** |

Increasing the number of integration steps from 20 to 100 reduced mean relative completeness error by approximately **93.1%**, supporting the choice of 100 steps for the frozen implementation.

These experiments were conducted on validation data following the corrected right-Riemann implementation. The baseline-localization sample was small, and these findings are not held-out performance estimates.

[Detailed IG method notes](research_notes/ig_method_notes.md) | [Baseline localization experiment](tests/test_ig_baseline_localization.py) | [Integration-step experiment](tests/test_ig_step_convergence_multi.py) | [Completeness test](tests/test_ig_completeness.py)

## Representative attribution visualization

![Four aligned panels showing the original CT slice, reference nodule mask, Integrated Gradients overlay, and Grad-CAM overlay](docs/figures/attribution_comparison.png)

*Illustrative validation case: *Illustrative validation case: LIDC-IDRI-0010-0.png. All panels correspond to the same preprocessed image on a 224 × 224 grid. The reference mask is shown in green; both methods explain class 1 and use individually normalized attribution maps with a common display scale. Overlay opacity is proportional to the square root of normalized attribution for both methods to improve visibility. These overlays illustrate spatial agreement and differences, rather than establishing overall localization accuracy.**

**Figure data attribution:** Nodule-XAI, from [Saliency-Bench (Zhang et al., KDD 2025)](https://arxiv.org/abs/2310.08537), derived from [LIDC-IDRI (Armato et al., 2015, The Cancer Imaging Archive)](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX), published under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Image preprocessing, mask overlay, and attribution visualizations were produced in this research project. See the [Saliency-Bench dataset release](https://huggingface.co/datasets/jimmyzhangyf/saliency-bench) for the release and applicable source-dataset terms.

[Reproduce the figure](scripts/create_attribution_comparison.py) using the frozen checkpoint and locally restored validation data.

## Validation findings

The following results come from validation-only experiments. They are preliminary and must not be confused with held-out test-set XAI performance.

| Evaluation | Metric or condition | Integrated Gradients | Grad-CAM |
|---|---|---:|---:|
| Localization | Mean Dice at the chosen 2.5% top-pixel rule | 0.3187 | 0.4606 |
| Localization | Mean IoU at the chosen 2.5% top-pixel rule | 0.1932 | 0.3176 |
| Faithfulness | Mean confidence drop, normalized-zero deletion | 0.3366 | 0.1376 |
| Faithfulness | Mean advantage over matched random masking | 0.2235 | 0.0245 |
| Robustness | Mean Pearson correlation under Gaussian noise (SD 0.01) | 0.4162 | 0.9963 |

The validation evidence motivates investigation of trade-offs across evaluation dimensions: Grad-CAM showed higher reference-mask overlap and attribution stability under the evaluated conditions, while IG showed a larger average targeted-deletion effect compared with matched random masking. These observations are sensitive to methodological choices and have not been established as statistically significant or externally generalizable.

## Frozen final evaluation

| Dimension | Test population | Protocol |
|---|---|---|
| Localization | 410 positive images with valid masks | Pointing Game, IoU, Dice; common 2.5% threshold |
| Faithfulness | 132 correctly predicted positive images, one per test patient | Fixed deletion fractions; normalized-zero replacement; 10 random repeats |
| Robustness | Same 132 images | Gaussian noise and two brightness offsets; map similarity and classifier stability |
| Runtime | Same 132 images | Kaggle Tesla T4, matched warm-up and timing boundaries, 3 repetitions |

All settings are recorded in [the shared configuration](configs/evaluation.yaml). The final test comparison has not yet been run.

## Repository guide

| Resource | Purpose |
|---|---|
| [Research documentation](docs/research_status.md) | Full methodology, actual results, limitations, and current progress |
| [Data audit](docs/data_audit.md) | Dataset integrity checks |
| [Grad-CAM teammate workflow](docs/gradcam_teammate_workflow.md) | Original detailed setup and collaboration handoff |
| [Method implementations](src/explainers) | Integrated Gradients and Grad-CAM |
| [Shared evaluation metrics](src/evaluation) | Localization, faithfulness, robustness, and paired reporting |
| [Configuration files](configs) | Model and explanation settings and frozen protocol |
| [Patient-level manifests](data_manifests) | Fixed train, validation, and test splits |
| [Validation results](outputs/metrics) | Experimental evidence and summaries |
| [Runnable scripts](scripts) | Explanation generation, validation, and combined evaluation |
| [Tests](tests) | Implementation verification |

## Reproducing the project

The shared evaluation implementation and documentation are available on `main`.

```powershell
git clone https://github.com/shajiaalianwar55/xai-nodule-research-shared.git
cd xai-nodule-research-shared
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Restore the original dataset, processed reference masks, and trained checkpoint from approved shared storage. See the [handoff guide](docs/gradcam_teammate_workflow.md) for the expected folder structure and acquisition instructions.

Verify the checkpoint:

```powershell
Get-FileHash -Algorithm SHA256 outputs/checkpoints/best_model_checkpoint.pt
```

Expected SHA-256:

```text
ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528
```

Run the dependency-light reporting tests and one-image validation smoke test:

```powershell
python tests/test_final_reporting.py
python scripts/run_final_evaluation.py --smoke
```

The smoke test writes to a new `outputs/metrics/final_evaluation_smoke` directory. If it already exists, use a new directory with `--output-dir`.

The held-out evaluation requires the original frozen data, masks, model and Kaggle Tesla T4 environment. Do not tune the protocols using test-set outcomes or train a new classifier for this comparison.

## Limitations

Agreement with a reference mask, confidence reduction after pixel deletion, and stability under selected perturbations measure different properties of an explanation. None establishes clinical validity on its own. Masking may introduce artificial input features, Grad-CAM and IG differ in native map resolution, and external validation and patient-level statistical uncertainty analysis remain outstanding.

This project is research code, not a validated clinical decision-support system.
