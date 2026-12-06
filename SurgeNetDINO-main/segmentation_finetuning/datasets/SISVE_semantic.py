import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F

from datasets.lightning_data_module import LightningDataModule
from datasets.transforms import Transforms
from datasets.surgical_degradation import SurgicalDegradation


NUM_CLASSES = 32


class SISVEDataset(Dataset):
    def __init__(self, root, split, transforms=None, degradation=None):
        self.root = Path(root)
        self.transforms = transforms
        self.degradation = degradation

        csv_path = self.root / "data/sisve/splits" / f"{split}.csv"

        with csv_path.open(newline="") as file:
            self.samples = list(csv.DictReader(file))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        image_path = self.root / sample["image"]
        mask_path = self.root / sample["mask"]

        with Image.open(image_path) as file:
            rgb = file.convert("RGB")
            if self.degradation is not None:
                rgb = self.degradation(rgb)
                if not isinstance(rgb, Image.Image):
                    rgb = Image.fromarray(rgb)
            image = tv_tensors.Image(rgb)

        with Image.open(mask_path) as file:
            mask = tv_tensors.Mask(file, dtype=torch.long)

        if image.shape[-2:] != mask.shape[-2:]:
            mask = F.resize(
                mask,
                list(image.shape[-2:]),
                interpolation=F.InterpolationMode.NEAREST,
            )

        masks = []
        labels = []

        for class_id in torch.unique(mask).tolist():
            class_id = int(class_id)

            if not 0 <= class_id < NUM_CLASSES:
                raise ValueError(f"Unexpected class ID: {class_id}")

            masks.append(mask[0] == class_id)
            labels.append(class_id)

        target = {
            "masks": tv_tensors.Mask(torch.stack(masks)),
            "labels": torch.tensor(labels, dtype=torch.long),
            "is_crowd": torch.zeros(len(labels), dtype=torch.bool),
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


class SISVESemantic(LightningDataModule):
    def __init__(
        self,
        path,
        num_workers=4,
        batch_size=8,
        img_size=(336, 336),
        num_classes=NUM_CLASSES,
        color_jitter_enabled=True,
        scale_range=(0.5, 2.0),
        check_empty_targets=True,
        robust_training: bool = False,
        clean_prob: float = 0.4,
        smoke_prob: float = 0.3,
        blood_prob: float = 0.3,
    ):
        super().__init__(
            path=path,
            batch_size=batch_size,
            num_workers=num_workers,
            num_classes=num_classes,
            img_size=img_size,
            check_empty_targets=check_empty_targets,
        )

        self.save_hyperparameters(ignore=["_class_path"])

        self.degradation = (
            SurgicalDegradation(path, clean_prob, smoke_prob, blood_prob)
            if robust_training else None
        )

        self.transforms = Transforms(
            img_size=img_size,
            color_jitter_enabled=color_jitter_enabled,
            scale_range=scale_range,
        )

    def setup(self, stage=None):
        self.train_dataset = SISVEDataset(
            self.path, "train", transforms=self.transforms,
            degradation=self.degradation
        )
        self.val_dataset = SISVEDataset(
            self.path, "val"
        )
        self.test_dataset = SISVEDataset(
            self.path, "test"
        )

        return self

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            drop_last=True,
            collate_fn=self.train_collate,
            **self.dataloader_kwargs,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            collate_fn=self.eval_collate,
            **self.dataloader_kwargs,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            collate_fn=self.eval_collate,
            **self.dataloader_kwargs,
        )