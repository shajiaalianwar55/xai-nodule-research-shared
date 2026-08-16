from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# --------------------------------------------------
# IMAGE SETTINGS
# --------------------------------------------------

IMAGE_SIZE = 224

# Standard normalization used with ImageNet-pretrained
# torchvision models such as ResNet18.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# --------------------------------------------------
# SHARED PREPROCESSING
# --------------------------------------------------

def get_base_transform():
    """
    Preprocessing shared by validation, testing,
    XAI, and currently the training baseline.

    CT images are:
    1. converted to grayscale,
    2. repeated into 3 channels,
    3. resized to 224 x 224,
    4. converted to a PyTorch tensor,
    5. normalized for pretrained ResNet18.
    """

    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),

        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=transforms.InterpolationMode.BILINEAR
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD
        ),
    ])


# --------------------------------------------------
# DATASET CLASS
# --------------------------------------------------

class NoduleDataset(Dataset):

    def __init__(
        self,
        manifest_path,
        project_root,
        transform=None,
    ):
        """
        Parameters
        ----------
        manifest_path:
            CSV manifest such as train_manifest.csv.

        project_root:
            Root xai-nodule-research directory.

        transform:
            Image preprocessing pipeline.
        """

        self.manifest_path = Path(manifest_path)
        self.project_root = Path(project_root)

        self.df = pd.read_csv(
            self.manifest_path
        )

        if transform is None:
            transform = get_base_transform()

        self.transform = transform


    def __len__(self):
        return len(self.df)


    def __getitem__(self, index):

        row = self.df.iloc[index]

        # ------------------------------------------
        # LOAD IMAGE
        # ------------------------------------------

        image_path = (
            self.project_root
            / row["image_path"]
        )

        with Image.open(image_path) as image:

            image = image.convert("L")

            image = self.transform(image)


        # ------------------------------------------
        # LABEL
        #
        # 0 = no nodule
        # 1 = nodule present
        # ------------------------------------------

        label = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )


        # ------------------------------------------
        # RETURN SAMPLE
        # ------------------------------------------

        return {
            "image": image,
            "label": label,
            "image_id": row["image_id"],
            "patient_id": row["patient_id"],
        }