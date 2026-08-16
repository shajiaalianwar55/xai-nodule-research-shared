from pathlib import Path
import argparse
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
)

from torch.utils.data import DataLoader

import sys


# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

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
# RANDOM SEED
# --------------------------------------------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------
# TRAIN ONE EPOCH
# --------------------------------------------------

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
):

    model.train()

    running_loss = 0.0

    for batch in loader:

        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        # Clear old gradients
        optimizer.zero_grad()

        # Make predictions
        outputs = model(images)

        # Calculate error
        loss = criterion(
            outputs,
            labels
        )

        # Calculate gradients
        loss.backward()

        # Update model weights
        optimizer.step()

        running_loss += (
            loss.item()
            * images.size(0)
        )

    epoch_loss = (
        running_loss
        / len(loader.dataset)
    )

    return epoch_loss


# --------------------------------------------------
# VALIDATE
# --------------------------------------------------

def validate(
    model,
    loader,
    criterion,
    device,
):

    model.eval()

    running_loss = 0.0

    all_labels = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            outputs = model(images)

            loss = criterion(
                outputs,
                labels
            )

            running_loss += (
                loss.item()
                * images.size(0)
            )

            # Turn raw model outputs into probabilities
            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            positive_probability = (
                probabilities[:, 1]
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                positive_probability.cpu().numpy()
            )


    val_loss = (
        running_loss
        / len(loader.dataset)
    )

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    f1 = f1_score(
        all_labels,
        all_predictions
    )

    auroc = roc_auc_score(
        all_labels,
        all_probabilities
    )


    return {
        "loss": val_loss,
        "accuracy": accuracy,
        "f1": f1,
        "auroc": auroc,
    }


# --------------------------------------------------
# MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/model_resnet18.yaml"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epochs from YAML config."
    )

    args = parser.parse_args()


    # --------------------------------------------------
    # LOAD CONFIG
    # --------------------------------------------------

    config_path = (
        PROJECT_ROOT
        / args.config
    )

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)


    seed = config["experiment"]["seed"]

    set_seed(seed)


    # --------------------------------------------------
    # DEVICE
    # --------------------------------------------------

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")


    print("\n=== RESNET18 TRAINING ===\n")

    print(f"Device: {device}")
    print(f"Seed: {seed}")


    # --------------------------------------------------
    # DATASETS
    # --------------------------------------------------

    train_manifest = (
        PROJECT_ROOT
        / config["dataset"]["train_manifest"]
    )

    val_manifest = (
        PROJECT_ROOT
        / config["dataset"]["val_manifest"]
    )


    train_dataset = NoduleDataset(
        manifest_path=train_manifest,
        project_root=PROJECT_ROOT,
    )

    val_dataset = NoduleDataset(
        manifest_path=val_manifest,
        project_root=PROJECT_ROOT,
    )


    print(
        f"Training images: {len(train_dataset)}"
    )

    print(
        f"Validation images: {len(val_dataset)}"
    )


    # --------------------------------------------------
    # DATA LOADERS
    # --------------------------------------------------

    batch_size = (
        config["training"]["batch_size"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )


    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------

    model = create_resnet18_classifier(
        num_classes=2,
        pretrained=True,
    )

    model = model.to(device)


    # --------------------------------------------------
    # LOSS
    # --------------------------------------------------

    criterion = nn.CrossEntropyLoss()


    # --------------------------------------------------
    # OPTIMIZER
    # --------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(
            config["training"]["learning_rate"]
        ),
        weight_decay=float(
            config["training"]["weight_decay"]
        ),
    )


    # --------------------------------------------------
    # SCHEDULER
    # --------------------------------------------------

    scheduler_config = (
        config["training"]["scheduler"]
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=scheduler_config["mode"],
            factor=float(
                scheduler_config["factor"]
            ),
            patience=int(
                scheduler_config["patience"]
            ),
        )
    )


    # --------------------------------------------------
    # EPOCHS
    # --------------------------------------------------

    if args.epochs is not None:
        epochs = args.epochs
    else:
        epochs = int(
            config["training"]["epochs"]
        )


    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")


    # --------------------------------------------------
    # OUTPUT DIRECTORIES
    # --------------------------------------------------

    checkpoint_dir = (
        PROJECT_ROOT
        / "outputs"
        / "checkpoints"
    )

    metrics_dir = (
        PROJECT_ROOT
        / "outputs"
        / "metrics"
    )

    figures_dir = (
        PROJECT_ROOT
        / "outputs"
        / "figures"
    )


    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    metrics_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    # --------------------------------------------------
    # TRAINING
    # --------------------------------------------------

    history = []

    best_val_auroc = -1.0


    for epoch in range(
        1,
        epochs + 1
    ):

        print(
            f"\nEpoch {epoch}/{epochs}"
        )

        print("------------------------")


        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
        )


        val_metrics = validate(
            model,
            val_loader,
            criterion,
            device,
        )


        current_lr = (
            optimizer.param_groups[0]["lr"]
        )


        print(
            f"Train loss: "
            f"{train_loss:.4f}"
        )

        print(
            f"Validation loss: "
            f"{val_metrics['loss']:.4f}"
        )

        print(
            f"Validation accuracy: "
            f"{val_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation F1: "
            f"{val_metrics['f1']:.4f}"
        )

        print(
            f"Validation AUROC: "
            f"{val_metrics['auroc']:.4f}"
        )

        print(
            f"Learning rate: "
            f"{current_lr:.6f}"
        )


        # ----------------------------------------------
        # RECORD HISTORY
        # ----------------------------------------------

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_f1": val_metrics["f1"],
            "val_auroc": val_metrics["auroc"],
            "learning_rate": current_lr,
        })


        history_df = pd.DataFrame(
            history
        )

        history_df.to_csv(
            metrics_dir
            / "training_history.csv",
            index=False
        )


        # ----------------------------------------------
        # SAVE BEST MODEL
        # ----------------------------------------------

        if (
            val_metrics["auroc"]
            > best_val_auroc
        ):

            best_val_auroc = (
                val_metrics["auroc"]
            )

            checkpoint = {
                "epoch": epoch,
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "val_auroc":
                    best_val_auroc,
                "seed":
                    seed,
            }

            torch.save(
                checkpoint,
                checkpoint_dir
                / "best_model_checkpoint.pt"
            )

            print(
                "[SAVED] New best model "
                f"(AUROC {best_val_auroc:.4f})"
            )


        # ----------------------------------------------
        # UPDATE LEARNING RATE
        # ----------------------------------------------

        scheduler.step(
            val_metrics["auroc"]
        )


    # --------------------------------------------------
    # CREATE LOSS PLOT
    # --------------------------------------------------

    history_df = pd.DataFrame(
        history
    )

    plt.figure(figsize=(8, 5))

    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Training loss",
    )

    plt.plot(
        history_df["epoch"],
        history_df["val_loss"],
        label="Validation loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title(
        "ResNet18 Training and Validation Loss"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        figures_dir
        / "training_validation_loss.png",
        dpi=150,
    )

    plt.close()


    print(
        "\n=== TRAINING COMPLETE ==="
    )

    print(
        f"Best validation AUROC: "
        f"{best_val_auroc:.4f}"
    )

    print(
        "\nBest checkpoint:"
    )

    print(
        checkpoint_dir
        / "best_model_checkpoint.pt"
    )


if __name__ == "__main__":
    main()