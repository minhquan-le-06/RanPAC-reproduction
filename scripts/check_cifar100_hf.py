"""Check that HF `uoft-cs/cifar100` is identical to the original CIFAR-100 files.

Compares every image (pixels), fine label, class name and the sample order between the
Hugging Face copy and the original Toronto release (downloaded via torchvision), for both
splits. Exit code 0 means identical, so results produced with either source are the same.

    python scripts/check_cifar100_hf.py [--root DIR]
"""

import argparse
import sys

import numpy as np
from datasets import load_dataset
from torchvision.datasets import CIFAR100

HF_CIFAR100 = "uoft-cs/cifar100"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./ranpac-data", help="download/cache directory")
    root = parser.parse_args().root

    ok = True
    for split, train in (("train", True), ("test", False)):
        hf = load_dataset(HF_CIFAR100, split=split, cache_dir=root)
        tv = CIFAR100(root, train=train, download=True)
        hf_images = np.stack([np.asarray(img.convert("RGB")) for img in hf["img"]])
        same_pixels = hf_images.shape == tv.data.shape and np.array_equal(hf_images, tv.data)
        same_labels = list(hf["fine_label"]) == list(tv.targets)
        hf_names = ["crab" if n == "cra" else n for n in hf.features["fine_label"].names]  # Hub typo
        same_classes = hf_names == list(tv.classes)
        n_coarse = len(set(hf["coarse_label"]))
        print(f"{split}: {len(hf)} images | pixels identical: {same_pixels} | "
              f"fine labels identical: {same_labels} | class names identical: {same_classes} | "
              f"coarse classes: {n_coarse}")
        ok &= same_pixels and same_labels and same_classes and n_coarse == 20
    print("IDENTICAL" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
