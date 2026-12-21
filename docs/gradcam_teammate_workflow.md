# Nodule-XAI Grad-CAM Teammate Workflow

This file is the handoff guide for the Grad-CAM researcher. Follow it in order.

## 0. Core rule

Do **not** train another classifier.

The ResNet18 classifier is already trained and frozen. Grad-CAM and Integrated Gradients must both explain the same checkpoint.

Frozen checkpoint:

```text
best_model_checkpoint.pt
```

Approved SHA-256:

```text
ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528
```

Baseline test result already completed:

```text
Test images: 780
Accuracy: 0.9808
Precision: 0.9760
Sensitivity: 0.9879
Specificity: 0.9728
F1: 0.9819
AUROC: 0.9966

TN: 358
FP: 10
FN: 5
TP: 407
```

The localization comparison will use the same **410 positive test images with valid expert masks** for both Grad-CAM and Integrated Gradients.

Do not regenerate the train, validation, or test split.

---

## 1. Clone the GitHub repository

Open PowerShell where you want the project.

```powershell
git clone <REPOSITORY-URL>
cd xai-nodule-research-shared
```

Replace `<REPOSITORY-URL>` with the actual GitHub URL.

Check the files:

```powershell
Get-ChildItem
```

You should see folders such as:

```text
configs
data_manifests
docs
outputs
src
tests
```

---

## 2. Create the Grad-CAM branch

Do not work directly on `main`.

```powershell
git checkout main
git pull origin main
git checkout -b feature/gradcam
```

Check:

```powershell
git branch
```

You should see:

```text
* feature/gradcam
  main
```

All Grad-CAM work should happen on `feature/gradcam`.

---

## 3. Create a Python environment

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Check PyTorch:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

A GPU is not required for local development.

If Grad-CAM needs an extra package, record that dependency in the project requirements instead of installing it silently.

---

## 4. Put Nodule-XAI in the correct location

The dataset must end up here:

```text
xai-nodule-research-shared/
└── data/
    └── raw/
        └── Nodule-XAI/
            └── LIDC-IDRI/
                └── image/
                    ├── pos/
                    └── neg/
```

Therefore these paths should exist:

```text
data/raw/Nodule-XAI/LIDC-IDRI/image/pos
data/raw/Nodule-XAI/LIDC-IDRI/image/neg
```

Use the already committed manifests:

```text
data_manifests/train_manifest.csv
data_manifests/val_manifest.csv
data_manifests/test_manifest.csv
```

Do **not** run the patient split again.

---

## 5. Download the shared checkpoint from Google Drive

The shared Google Drive folder should contain:

```text
xai_shared_checkpoint.zip
```

Extract it.

It should contain files such as:

```text
best_model_checkpoint.pt
checkpoint_hash.txt
model_resnet18.yaml
kaggle_environment.txt
```

Create the checkpoint folder in the repository if needed:

```powershell
New-Item -ItemType Directory -Force outputs\checkpoints
```

Copy:

```text
best_model_checkpoint.pt
```

to:

```text
outputs/checkpoints/best_model_checkpoint.pt
```

The model config and environment files in the ZIP are reference copies for reproducibility.

---

## 6. Verify the checkpoint hash

This is mandatory.

Run:

```powershell
Get-FileHash -Algorithm SHA256 .\outputs\checkpointsest_model_checkpoint.pt
```

The SHA-256 must be exactly:

```text
ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528
```

If it matches, continue.

If it does not match, stop and download the checkpoint again.

The hash proves that both XAI methods use the exact same saved model file.

---

## 7. Verify the shared project still works

Useful checks:

```powershell
python tests	est_dataset.py
python tests	est_model.py
```

Do not retrain ResNet18.

The classifier is already frozen.

---

## 8. What Grad-CAM is supposed to do

Grad-CAM should explain a prediction made by the frozen ResNet18.

The reusable Grad-CAM module should accept:

```text
model
preprocessed image tensor
target class
target convolutional layer
```

and should produce:

```text
raw Grad-CAM activation map
resized 2D map
normalized visualization map
metadata
runtime information
```

The Grad-CAM researcher should understand:

1. CNN feature maps.
2. Gradients of the target class score.
3. Channel weighting.
4. ReLU.
5. Upsampling.
6. Why the chosen convolutional layer is appropriate.

The final target layer must be selected **before final test evaluation**.

If different layers need to be compared, use validation examples.

Do not choose the layer because it looks best on final test images.

---

## 9. Create the Grad-CAM implementation

Create:

```text
src/explainers/gradcam.py
```

If the folder does not exist:

```powershell
New-Item -ItemType Directory -Force src\explainers
```

This file should contain the reusable Grad-CAM implementation.

The final method must not exist only inside a notebook.

---

## 10. Create the Grad-CAM configuration

Create:

```text
configs/gradcam.yaml
```

It should eventually record the frozen Grad-CAM settings, including:

```text
target layer
target-class policy
whether ReLU is applied
upsampling rule
normalization rule
output resolution
```

Do not guess and permanently freeze these values immediately.

Reasonable choices may first be checked on validation examples.

---

## 11. Create a Grad-CAM test

Create:

```text
tests/test_gradcam.py
```

At minimum, test that:

1. The frozen model loads.
2. One image can be passed through Grad-CAM.
3. A Grad-CAM map is produced.
4. The resized map has the expected size.
5. The map contains valid finite numbers.
6. Changing the target class changes the explanation appropriately.

---

## 12. Create a reproducible Grad-CAM runner

Create:

```text
scripts/run_gradcam.py
```

If needed:

```powershell
New-Item -ItemType Directory -Force scripts
```

The aim is to make it possible to generate an explanation from a known image ID without manually editing notebook cells.

The eventual command may look conceptually like:

```text
python scripts/run_gradcam.py --image-id LIDC-IDRI-XXXX-X.png
```

The exact interface can be finalized during implementation.

---

## 13. Create a Grad-CAM findings file

Create:

```text
research_notes/gradcam_findings.md
```

If needed:

```powershell
New-Item -ItemType Directory -Force research_notes
```

Use this template:

```markdown
# Grad-CAM Findings

## Environment
- Researcher:
- Date:
- Git commit:
- Laptop / GPU:
- PyTorch version:

## Frozen classifier
- Model: ResNet18
- Checkpoint SHA-256:
  ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528

## Method choices
- Target layers tested:
- Final target layer:
- Why this layer:
- ReLU:
- Upsampling:
- Target-class policy:

## Validation observations
- What changed when the target layer changed?
- Were maps coarse or focused?
- Did changing the target class change the map?

## Example explanations
- Sample ID:
- Model prediction:
- What Grad-CAM highlighted:
- Did it overlap the expert nodule mask?
- Any obvious failure?

## Failure cases
1.
2.
3.
4.
5.

## Limitations
-

## Notes for final Kaggle evaluation
-
```

This is where the researcher records what Grad-CAM is doing, not only the code.

---

## 14. Save local development outputs

Suggested folders:

```text
outputs/
├── explanations/
│   └── gradcam/
├── figures/
│   └── gradcam/
└── metrics/
```

Useful local outputs include:

```text
raw Grad-CAM map
resized Grad-CAM map
overlay image
sample metadata
local development timing
```

Local timing is only for debugging.

Do **not** use local laptop timings to conclude that Grad-CAM is faster or slower than Integrated Gradients if the two methods were run on different laptops.

The final runtime comparison will happen on the same Kaggle Tesla T4.

---

## 15. Commit the Grad-CAM work

Always check first:

```powershell
git status
```

Stage only appropriate files:

```powershell
git add src/explainers/gradcam.py
git add configs/gradcam.yaml
git add tests/test_gradcam.py
git add scripts/run_gradcam.py
git add research_notes/gradcam_findings.md
```

Commit:

```powershell
git commit -m "Add initial Grad-CAM explainer"
```

Push:

```powershell
git push -u origin feature/gradcam
```

After the first push, future pushes can normally use:

```powershell
git push
```

Make small descriptive commits as the implementation improves.

---

## 16. Never commit these files

Do not commit:

```text
raw Nodule-XAI dataset
best_model_checkpoint.pt
large .pt or .pth files
xai_shared_checkpoint.zip
.venv
large collections of generated heatmaps
```

Before every push:

```powershell
git status
```

Commit code, configs, notes, lightweight CSV summaries, and selected figures.

Keep the large checkpoint and raw data in approved shared storage.

---

## 17. If `main` changes while Grad-CAM is being developed

Update the branch:

```powershell
git checkout main
git pull origin main

git checkout feature/gradcam
git merge main
```

Resolve any conflicts.

Then rerun the Grad-CAM tests.

---

## 18. When the Grad-CAM branch is ready

The branch should satisfy this checklist:

- [ ] Exact frozen checkpoint is used.
- [ ] SHA-256 was verified.
- [ ] `src/explainers/gradcam.py` exists.
- [ ] `configs/gradcam.yaml` exists.
- [ ] `tests/test_gradcam.py` exists.
- [ ] A reproducible runner exists.
- [ ] Raw map can be generated.
- [ ] Resized map can be generated.
- [ ] Overlay can be generated.
- [ ] Target-class behavior was checked.
- [ ] Candidate target layers were checked only on validation examples.
- [ ] Final target layer is documented before final test evaluation.
- [ ] Method notes are updated.
- [ ] Failure cases are being documented.
- [ ] No raw dataset or checkpoint was committed.

---

## 19. Open a Pull Request

Push the latest work:

```powershell
git push
```

On GitHub, open a Pull Request:

```text
feature/gradcam -> main
```

The Integrated Gradients researcher should review:

```text
Grad-CAM code
configuration
sample outputs
method notes
one reproducible example
```

Later, the Grad-CAM researcher should also reproduce/review at least one Integrated Gradients result.

Do not merge until the branch is runnable and reviewed.

---

## 20. Integrated Gradients is developed separately

The other researcher works on:

```text
feature/integrated-gradients
```

Different laptops are fine for:

```text
coding
debugging
unit tests
sample explanations
validation experiments
```

Different laptops are **not** appropriate for the final cross-method runtime comparison.

---

## 21. What must stay identical for the final comparison

Grad-CAM and Integrated Gradients must use the same:

```text
ResNet18 architecture
frozen checkpoint
checkpoint hash
model evaluation mode
dataset manifests
test sample IDs
image preprocessing
normalization
target-class rule
expert-mask alignment
output-map resolution
threshold policy
metric implementation
aggregation/reporting method
```

For the final runtime comparison, both must also use the same hardware and timing protocol.

---

## 22. Final experiment matrix

```text
E01
Shared ResNet18
Classification baseline
Already completed

E02
Grad-CAM
Localization
410 valid-mask positive test images

E03
Integrated Gradients
Localization
Same 410 images

E04
Grad-CAM
Faithfulness
Fixed shared subset

E05
Integrated Gradients
Faithfulness
Same subset

E06
Grad-CAM
Robustness
Fixed shared subset

E07
Integrated Gradients
Robustness
Same subset

E08
Both methods
Runtime
Same subset and same hardware

E09
Both methods
Qualitative comparison
Same representative cases
```

The faithfulness subset, robustness subset, thresholds, target-class policy, and other shared evaluation settings must be agreed and frozen jointly before final evaluation.

Neither researcher should independently create an easier final subset for their method.

---

## 23. Merge both XAI branches before final Kaggle evaluation

After review:

```text
feature/gradcam
                 -> main
        /
feature/integrated-gradients
```

Once both are merged, create the shared evaluation branch:

```powershell
git checkout main
git pull origin main
git checkout -b feature/evaluation
```

Shared evaluation code should live under:

```text
src/evaluation/
```

Likely modules:

```text
localization.py
faithfulness.py
robustness.py
runtime.py
```

A reproducible final runner can live at:

```text
scripts/run_final_xai_evaluation.py
```

The evaluation code should accept either explainer through a consistent interface rather than containing separate incompatible pipelines.

---

## 24. Prepare the merged project for Kaggle

The final reported XAI comparison will be run on Kaggle.

Why?

Because both methods can then use the same hardware.

Current shared final environment:

```text
GPU: Tesla T4
```

The Kaggle project needs:

1. Merged repository source.
2. Nodule-XAI dataset.
3. Frozen checkpoint.
4. Frozen manifests.
5. `gradcam.yaml`.
6. `integrated_gradients.yaml`.
7. Shared evaluation code.

Do not package `.venv` or giant local output folders.

---

## 25. Recreate the expected project layout on Kaggle

The working layout should be:

```text
/kaggle/working/xai-nodule-research-shared/
├── configs/
├── data_manifests/
├── src/
├── tests/
├── outputs/
└── data/
    └── raw/
        └── Nodule-XAI/
            └── LIDC-IDRI/
```

Place the checkpoint at:

```text
/kaggle/working/xai-nodule-research-shared/outputs/checkpoints/best_model_checkpoint.pt
```

Before any final evaluation, calculate its SHA-256 again.

It must still be:

```text
ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528
```

If it does not match, stop.

---

## 26. Kaggle smoke test before the full comparison

Before running hundreds of images:

1. Load one known sample.
2. Load the frozen ResNet18.
3. Generate one Grad-CAM map.
4. Generate one Integrated Gradients map.
5. Confirm both use the same target-class policy.
6. Confirm both maps are converted to the same evaluation resolution.
7. Confirm both outputs contain valid numeric values.
8. Confirm the sample ID matches the frozen manifest.

Only then run the final experiments.

---

## 27. Final localization comparison

For E02 and E03:

```text
Grad-CAM: 410 valid-mask positive test images
IG:       the same 410 images
```

Both use:

```text
the same expert masks
the same sample IDs
the same output resolution
the same threshold rule
the same IoU implementation
the same Dice implementation
the same Pointing Game implementation
```

The threshold policy must be frozen before this run.

---

## 28. Final faithfulness and robustness comparison

The team first freezes fixed subsets.

Then both methods run on exactly those same sample IDs.

Faithfulness uses the same masking/evaluation procedure.

Robustness uses the same perturbations and random seeds.

Do not allow the two methods to use different final subsets.

---

## 29. Final runtime comparison

This is where the different-laptop issue is solved.

Run both Grad-CAM and Integrated Gradients on the same Kaggle:

```text
Tesla T4
```

Use:

```text
same sample subset
same warm-up policy
same timing boundaries
same synchronization policy if required
same aggregation
```

Then the runtime numbers can be compared fairly.

Local laptop runtime can stay in development notes but should not be the headline efficiency result.

---

## 30. Final combined outputs

The shared Kaggle run should create lightweight results such as:

```text
outputs/metrics/
    localization_results.csv
    faithfulness_results.csv
    robustness_results.csv
    runtime_results.csv

outputs/figures/
    localization_comparison.png
    runtime_comparison.png
    selected_case_comparisons/
```

Comparison figures should use the same CT image when showing:

```text
original image
expert mask
Grad-CAM
Integrated Gradients
```

Useful representative cases:

```text
correct prediction with good localization
correct prediction with poor localization
incorrect prediction
clear Grad-CAM failure
clear Integrated Gradients failure
```

---

## 31. Final statistical reporting

Because both methods are tested on the same images, use paired comparisons where appropriate.

For each metric, report:

```text
sample count
mean
median
standard deviation
confidence interval or bootstrap interval if feasible
```

The goal is not to claim that one method is universally or clinically superior.

The goal is to identify localization, faithfulness, robustness, runtime, and interpretability trade-offs.

---

## 32. Bring final Kaggle results back to GitHub

Download from Kaggle:

```text
lightweight metric CSV files
selected figures
experiment log
final configuration files if updated
```

Place them in the repository.

On `feature/evaluation`:

```powershell
git status
git add outputs\metrics
git add outputsigures
git add docs
git commit -m "Add final shared XAI evaluation results"
git push -u origin feature/evaluation
```

Open a Pull Request:

```text
feature/evaluation -> main
```

Both researchers review the final tables and figures before merging.

Do not commit every large explanation map.

---

## 33. Ownership summary

### Grad-CAM researcher

Responsible for:

```text
Grad-CAM theory
src/explainers/gradcam.py
configs/gradcam.yaml
tests/test_gradcam.py
target-layer justification
raw maps
resized maps
overlays
Grad-CAM failure cases
research_notes/gradcam_findings.md
```

### Integrated Gradients researcher

Responsible for:

```text
IG theory
src/explainers/integrated_gradients.py
configs/integrated_gradients.yaml
IG tests
baseline choice
integration-step choice
attribution maps
overlays
IG failure cases
IG method notes
```

### Shared responsibility

```text
same frozen checkpoint
same test subsets
same evaluation implementation
localization comparison
faithfulness comparison
robustness comparison
final Kaggle runtime comparison
statistical analysis
comparison figures
final conclusions
```

---

## 34. Very short checklist

If you only need the sequence:

```text
1. Clone repo.
2. Create feature/gradcam.
3. Create .venv and install requirements.
4. Put Nodule-XAI under data/raw/Nodule-XAI.
5. Download checkpoint ZIP from Google Drive.
6. Put checkpoint in outputs/checkpoints.
7. Verify SHA-256.
8. Never retrain ResNet18.
9. Build src/explainers/gradcam.py.
10. Build configs/gradcam.yaml.
11. Build tests/test_gradcam.py.
12. Build scripts/run_gradcam.py.
13. Test Grad-CAM on validation examples.
14. Freeze target layer before final test evaluation.
15. Record findings in research_notes/gradcam_findings.md.
16. Push code/config/notes to feature/gradcam.
17. Open PR into main.
18. Review and merge Grad-CAM and IG.
19. Create shared feature/evaluation branch.
20. Run both methods on the same Kaggle Tesla T4.
21. Use the same checkpoint, samples, metrics, and target policy.
22. Bring final CSVs and selected figures back to GitHub.
```

---

## Frozen checkpoint reference

```text
SHA-256:
ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528
```

Any final Grad-CAM or Integrated Gradients result using a different checkpoint should not be mixed into the main comparison.
