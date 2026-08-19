\# ResNet18 Model Card



\## Purpose

This ResNet18 model is the shared classifier used for the Nodule-XAI explainability study.



Its task is binary classification:



\- 0 = No nodule

\- 1 = Nodule present



The model is not intended for clinical deployment. It is used as a fixed predictive baseline so that Grad-CAM and Integrated Gradients can be compared on the same model.



\## Dataset

Dataset: Nodule-XAI



Total images: 5,250



\- Positive: 2,625

\- Negative: 2,625



Patient-level split:



\- Train: 3,582 images

\- Validation: 888 images

\- Test: 780 images



The split was performed at patient level to avoid patient leakage.



\## Model

Architecture: ResNet18



Initialization: ImageNet pretrained weights



Input size: 224 x 224



Input channels: grayscale images converted to 3 channels



Output classes: 2



\## Training

Optimizer: AdamW



Learning rate: 0.0001



Weight decay: 0.0001



Batch size: 16



Epochs: 15



Checkpoint selection metric: Validation AUROC



Best checkpoint selected at epoch 13.



Best validation AUROC: 0.9960



\## Held-out Test Performance



Accuracy: 0.9808



Precision: 0.9760



Sensitivity: 0.9879



Specificity: 0.9728



F1: 0.9819



AUROC: 0.9966



Confusion matrix:



\- TN: 358

\- FP: 10

\- FN: 5

\- TP: 407



\## Frozen Checkpoint



Checkpoint:



best\_model\_checkpoint.pt



SHA-256:



ebdab4ef18e27316bb8b893c7374532ed209273fc81eb37b2bbe6e8c00a78528



Both Grad-CAM and Integrated Gradients must use this exact checkpoint.



\## Limitations



\- The model predicts nodule presence, not cancer diagnosis.

\- The dataset is limited to Nodule-XAI.

\- The model has not been clinically validated.

\- Eight positive samples contain empty localization masks. These remain usable for classification but are excluded from localization evaluation.

\- Final XAI conclusions apply to this model, dataset, and experimental setup only.

