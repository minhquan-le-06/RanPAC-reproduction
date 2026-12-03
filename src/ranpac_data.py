"""Dataset loading and shared ViT feature shards for Colab."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ranpac_core import CLASSES_PER_TASK


MODEL_ID = "vit_base_patch16_224.augreg_in21k"
CHECKPOINT_URL = (
    "https://storage.googleapis.com/vit_models/augreg/"
    "B_16-i21k-300ep-lr_0.001-aug_medium1-wd_0.1-do_0.0-sd_0.0.npz"
)
FEATURE_DIM = 768
HF_CIFAR100 = "uoft-cs/cifar100"


class HFCIFAR100(Dataset):
    """CIFAR-100 from the Hugging Face Hub (`uoft-cs/cifar100`).

    Same interface as `torchvision.datasets.CIFAR100`: items are `(image, fine_label)`,
    with `.targets` and `.classes` for the 100 fine classes, plus `.coarse_targets`
    and `.coarse_classes` for the 20 superclasses.
    """

    def __init__(self, root, train=True, transform=None):
        from datasets import load_dataset

        self.data = load_dataset(HF_CIFAR100, split="train" if train else "test", cache_dir=root)
        self.targets = list(self.data["fine_label"])
        self.coarse_targets = list(self.data["coarse_label"])
        # The Hub copy names class 26 "cra"; use the original CIFAR-100 name "crab".
        self.classes = ["crab" if name == "cra" else name
                        for name in self.data.features["fine_label"].names]
        self.coarse_classes = self.data.features["coarse_label"].names
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        image = self.data[int(index)]["img"].convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        yield Path(temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def feature_config(class_order, device):
    return {
        "dataset": "CIFAR-100",
        "data_source": f"hf:{HF_CIFAR100}",
        "class_order": class_order,
        "classes_per_task": CLASSES_PER_TASK,
        "model_id": MODEL_ID,
        "checkpoint": CHECKPOINT_URL,
        "transforms": "PIL Resize(224, BICUBIC) -> CenterCrop(224) -> ToTensor()",
        "input_normalization": False,
        "feature_dim": FEATURE_DIM,
        "feature_dtype": "float32",
        "feature_device_type": device.type,
        "fused_attention": False,
        "feature_libraries": {p: version(p) for p in ("torch", "torchvision", "timm", "Pillow")},
    }


class TaskImages(Dataset):
    def __init__(self, dataset, class_order, task, classes_per_task=CLASSES_PER_TASK):
        num_classes = len(class_order)
        old_to_new = np.empty(num_classes, dtype=np.int64)
        old_to_new[class_order] = np.arange(num_classes)
        labels = old_to_new[np.asarray(dataset.targets)]
        stop = task * classes_per_task
        self.indices = np.flatnonzero((labels >= stop - classes_per_task) & (labels < stop))
        self.labels = labels[self.indices]
        self.dataset = dataset

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, _ = self.dataset[int(self.indices[index])]
        return image, int(self.labels[index])


class FeatureCache:
    def __init__(self, root, data_root, config, device, batch_size, workers, *, image_folder=None):
        key = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
        self.root = Path(root) / key
        self.data_root = data_root
        self.config = config
        self.device = device
        self.batch_size = batch_size
        self.workers = workers
        self.image_folder = image_folder
        self.datasets = {}
        self.model = None

    def load(self, split, task):
        path = self.root / f"{split}-task-{task:02}.pt"
        if path.exists():
            features, labels = torch.load(path, map_location="cpu", weights_only=True)
            return features, labels, 0.0

        started = perf_counter()
        features, labels = self.extract(split, task)
        with atomic_output(path) as temp:
            torch.save((features, labels), temp)
        return features, labels, perf_counter() - started

    def extract(self, split, task):
        import timm
        from torchvision import transforms

        if split not in self.datasets:
            transform = transforms.Compose([
                transforms.Resize(256 if self.image_folder else 224,
                                  interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
            ])
            if self.image_folder is None:
                self.datasets[split] = HFCIFAR100(
                    self.data_root, train=split == "train", transform=transform,
                )
            else:
                self.datasets[split] = self.image_folder(split, transform)

        if self.model is None:
            if self.image_folder is not None:
                raise ValueError("Set the adapted backbone before extracting ImageNet-R features.")
            timm.layers.set_fused_attn(False)
            # Use the same AugReg NPZ as timm 0.6.12, even if HF Hub is installed.
            self.model = timm.create_model(
                MODEL_ID, pretrained=True, num_classes=0,
                pretrained_cfg_overlay={"hf_hub_id": None, "url": CHECKPOINT_URL},
            ).eval().requires_grad_(False).to(self.device)

        dataset = TaskImages(self.datasets[split], self.config["class_order"], task,
                             self.config["classes_per_task"])
        if self.image_folder is None and len(dataset) != (5000 if split == "train" else 1000):
            raise ValueError(f"Unexpected CIFAR-100 shard size for {split} task {task}")
        if not len(dataset):
            raise ValueError(f"No samples in {split} task {task}")
        loader = DataLoader(
            dataset, batch_size=self.batch_size, num_workers=self.workers,
            pin_memory=self.device.type == "cuda", shuffle=False,
        )
        batches = []
        with torch.inference_mode():
            for images, _ in loader:
                embedding = self.model(images.to(self.device, non_blocking=True))
                batches.append(embedding.float().cpu())
        features = torch.cat(batches)
        if features.shape != (len(dataset), FEATURE_DIM) or not torch.isfinite(features).all():
            raise ValueError("Invalid ViT embeddings. Check the backbone and preprocessing.")
        return features, torch.from_numpy(dataset.labels)
