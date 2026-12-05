#!/usr/bin/env python3
"""Download and verify the standard CIFAR-10 train/test split through torchvision."""
import argparse
from torchvision.datasets import CIFAR10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/cifar10")
    args = parser.parse_args()
    train = CIFAR10(root=args.data_dir, train=True, download=True)
    test = CIFAR10(root=args.data_dir, train=False, download=True)
    if len(train) != 50000 or len(test) != 10000:
        raise RuntimeError("Unexpected CIFAR-10 split size")
    print(f"Verified CIFAR-10: {len(train)} train and {len(test)} test images under {args.data_dir}")


if __name__ == "__main__":
    main()
