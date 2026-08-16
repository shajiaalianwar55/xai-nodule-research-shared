
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(PROJECT_ROOT)
)

from src.data.dataset import NoduleDataset
from src.models.resnet_classifier import (
    create_resnet18_classifier,
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

TEST_MANIFEST = (
    PROJECT_ROOT
    / "data_manifests"
    / "test_manifest.csv"
)

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "checkpoints"
    / "best_model_checkpoint.pt"
)

PREDICTIONS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "predictions"
)

METRICS_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "metrics"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "figures"
)


# --------------------------------------------------
# DEVICE
# --------------------------------------------------

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


print("\n=== HELD-OUT TEST EVALUATION ===\n")

print(f"Device: {device}")


# --------------------------------------------------
# DATASET
# --------------------------------------------------

test_dataset = NoduleDataset(
    manifest_path=TEST_MANIFEST,
    project_root=PROJECT_ROOT,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=0,
)

print(
    f"Test images: {len(test_dataset)}"
)


# --------------------------------------------------
# MODEL
# --------------------------------------------------

model = create_resnet18_classifier(
    num_classes=2,
    pretrained=False,
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(device)
model.eval()


print(
    f"Loaded checkpoint from epoch: "
    f"{checkpoint['epoch']}"
)

print(
    f"Checkpoint validation AUROC: "
    f"{checkpoint['val_auroc']:.4f}"
)


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

true_labels = []
predicted_labels = []
positive_probabilities = []

image_ids = []
patient_ids = []


with torch.no_grad():

    for batch in test_loader:

        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        outputs = model(images)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        positive_probs = (
            probabilities[:, 1]
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        true_labels.extend(
            labels.cpu().numpy()
        )

        predicted_labels.extend(
            predictions.cpu().numpy()
        )

        positive_probabilities.extend(
            positive_probs.cpu().numpy()
        )

        image_ids.extend(
            batch["image_id"]
        )

        patient_ids.extend(
            batch["patient_id"]
        )


# --------------------------------------------------
# METRICS
# --------------------------------------------------

accuracy = accuracy_score(
    true_labels,
    predicted_labels,
)

precision = precision_score(
    true_labels,
    predicted_labels,
)

sensitivity = recall_score(
    true_labels,
    predicted_labels,
)

f1 = f1_score(
    true_labels,
    predicted_labels,
)

auroc = roc_auc_score(
    true_labels,
    positive_probabilities,
)


tn, fp, fn, tp = confusion_matrix(
    true_labels,
    predicted_labels,
).ravel()


specificity = (
    tn / (tn + fp)
)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

print("\n=== TEST RESULTS ===\n")

print(
    f"Accuracy:    {accuracy:.4f}"
)

print(
    f"Precision:   {precision:.4f}"
)

print(
    f"Sensitivity: {sensitivity:.4f}"
)

print(
    f"Specificity: {specificity:.4f}"
)

print(
    f"F1:          {f1:.4f}"
)

print(
    f"AUROC:       {auroc:.4f}"
)


print("\nConfusion matrix:")

print(
    f"TN: {tn}"
)

print(
    f"FP: {fp}"
)

print(
    f"FN: {fn}"
)

print(
    f"TP: {tp}"
)


# --------------------------------------------------
# SAVE PREDICTIONS
# --------------------------------------------------

PREDICTIONS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

predictions_df = pd.DataFrame({
    "image_id": image_ids,
    "patient_id": patient_ids,
    "true_label": true_labels,
    "predicted_label": predicted_labels,
    "positive_probability":
        positive_probabilities,
})

predictions_df["correct"] = (
    predictions_df["true_label"]
    == predictions_df["predicted_label"]
)


predictions_df.to_csv(
    PREDICTIONS_DIR
    / "predictions.csv",
    index=False,
)


# --------------------------------------------------
# SAVE METRICS
# --------------------------------------------------

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

metrics_df = pd.DataFrame([
    {
        "accuracy": accuracy,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "auroc": auroc,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
])

metrics_df.to_csv(
    METRICS_DIR
    / "test_classification_metrics.csv",
    index=False,
)


# --------------------------------------------------
# CONFUSION MATRIX FIGURE
# --------------------------------------------------

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

cm = confusion_matrix(
    true_labels,
    predicted_labels,
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "No nodule",
        "Nodule",
    ],
)

display.plot()

plt.title(
    "ResNet18 Test Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    FIGURES_DIR
    / "test_confusion_matrix.png",
    dpi=150,
)

plt.close()


print(
    "\n[PASS] Held-out test evaluation complete."
)

print(
    "\nPredictions saved to:"
)

print(
    PREDICTIONS_DIR
    / "predictions.csv"
)
