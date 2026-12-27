"""
csv_dataset.py

Custom PyTorch dataset for image classification datasets where:

- Images are stored in a flat directory
- Labels are stored in a CSV file

Expected CSV format:

filename,label
Image_1.jpg,MONARCH
Image_2.jpg,ADONIS
"""

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class CSVImageDataset(Dataset):
    """
    Image classification dataset using image paths and labels
    stored in a pandas DataFrame.
    """

    def __init__(
        self,
        dataframe,
        image_dir,
        class_to_idx,
        transform=None,
    ):
        self.dataframe = dataframe.reset_index(
            drop=True
        ).copy()

        self.image_dir = Path(image_dir)

        self.class_to_idx = class_to_idx

        self.transform = transform

        required_columns = {
            "filename",
            "label",
        }

        missing_columns = (
            required_columns
            - set(self.dataframe.columns)
        )

        if missing_columns:

            raise ValueError(
                "CSV is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        if not self.image_dir.is_dir():

            raise FileNotFoundError(
                "Image directory does not exist:\n"
                f"{self.image_dir}"
            )

        unknown_labels = (
            set(self.dataframe["label"])
            - set(self.class_to_idx)
        )

        if unknown_labels:

            raise ValueError(
                "Found labels that are not present "
                "in class_to_idx:\n"
                f"{sorted(unknown_labels)}"
            )

    def __len__(self):

        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        filename = str(
            row["filename"]
        )

        label_name = str(
            row["label"]
        )

        image_path = (
            self.image_dir / filename
        )

        if not image_path.is_file():

            raise FileNotFoundError(
                "Image listed in CSV was not found:\n"
                f"{image_path}"
            )

        with Image.open(image_path) as image:

            image = image.convert("RGB")

        if self.transform is not None:

            image = self.transform(image)

        label = self.class_to_idx[
            label_name
        ]

        return image, label