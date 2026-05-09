"""
=============================================================
  Brain Tumor Detection — Data Loader & Augmentation
  Project: IIT JSR Research Internship
=============================================================
  Dataset : Brain Tumor MRI Dataset (Kaggle)
  Link    : https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
  Classes : glioma | meningioma | notumor | pituitary
=============================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

# ── Constants ─────────────────────────────────────────────
IMG_SIZE   = 224          # ResNet50 input size
BATCH_SIZE = 32
NUM_WORKERS = 4
CLASSES    = ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_NAMES = {0: 'Glioma', 1: 'Meningioma', 2: 'No Tumor', 3: 'Pituitary'}


# ══════════════════════════════════════════════════════════
#  1. TRANSFORMS
# ══════════════════════════════════════════════════════════
def get_transforms(mode: str):
    """
    mode = 'train' → augmentation + normalize
    mode = 'val'   → resize + normalize only
    """
    mean = [0.485, 0.456, 0.406]   # ImageNet mean
    std  = [0.229, 0.224, 0.225]   # ImageNet std

    if mode == 'train':
        return transforms.Compose([
            transforms.Resize((IMG_SIZE + 20, IMG_SIZE + 20)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2,
                                   contrast=0.2,
                                   saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ══════════════════════════════════════════════════════════
#  2. LOAD DATASETS
# ══════════════════════════════════════════════════════════
def load_datasets(data_dir: str = 'data'):
    """
    Expects:
      data/train/{glioma, meningioma, notumor, pituitary}/
      data/test/ {glioma, meningioma, notumor, pituitary}/
    Returns train_ds, val_ds, test_ds
    """
    train_full = datasets.ImageFolder(
        root=os.path.join(data_dir, 'train'),
        transform=get_transforms('train')
    )

    # Split train → 85% train / 15% val
    total   = len(train_full)
    val_n   = int(0.15 * total)
    train_n = total - val_n
    train_ds, val_ds_raw = torch.utils.data.random_split(
        train_full, [train_n, val_n],
        generator=torch.Generator().manual_seed(42)
    )

    # Apply val transforms to val split
    val_ds_raw.dataset.transform = get_transforms('val')

    test_ds = datasets.ImageFolder(
        root=os.path.join(data_dir, 'test'),
        transform=get_transforms('val')
    )

    print(f"✅ Train: {len(train_ds)} | Val: {len(val_ds_raw)} | Test: {len(test_ds)}")
    print(f"   Classes: {train_full.classes}")
    return train_ds, val_ds_raw, test_ds, train_full.classes


# ══════════════════════════════════════════════════════════
#  3. WEIGHTED SAMPLER (handle class imbalance)
# ══════════════════════════════════════════════════════════
def get_weighted_sampler(dataset):
    """
    Over-sample minority classes so BERT sees balanced batches.
    """
    labels = [dataset.dataset.targets[i]
               for i in dataset.indices]
    class_counts = np.bincount(labels)
    weights      = 1.0 / class_counts
    sample_wts   = [weights[l] for l in labels]
    return WeightedRandomSampler(sample_wts, len(sample_wts))


# ══════════════════════════════════════════════════════════
#  4. DATA LOADERS
# ══════════════════════════════════════════════════════════
def get_loaders(data_dir: str = 'data'):
    train_ds, val_ds, test_ds, classes = load_datasets(data_dir)

    sampler = get_weighted_sampler(train_ds)

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE,
                           sampler=sampler,
                           num_workers=NUM_WORKERS,
                           pin_memory=True)
    val_dl   = DataLoader(val_ds, batch_size=BATCH_SIZE,
                           shuffle=False,
                           num_workers=NUM_WORKERS,
                           pin_memory=True)
    test_dl  = DataLoader(test_ds, batch_size=BATCH_SIZE,
                           shuffle=False,
                           num_workers=NUM_WORKERS,
                           pin_memory=True)

    return train_dl, val_dl, test_dl, classes


# ══════════════════════════════════════════════════════════
#  5. EDA — CLASS DISTRIBUTION
# ══════════════════════════════════════════════════════════
def plot_class_distribution(data_dir: str = 'data',
                              save_path: str = 'outputs/class_dist.png'):
    counts = {}
    for split in ['train', 'test']:
        for cls in CLASSES:
            path = os.path.join(data_dir, split, cls)
            n = len(os.listdir(path)) if os.path.exists(path) else 0
            counts[f"{split}/{cls}"] = n

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Brain Tumor MRI — Class Distribution', fontsize=15, fontweight='bold')

    for i, split in enumerate(['train', 'test']):
        cls_counts = {c: counts[f"{split}/{c}"] for c in CLASSES}
        ax = axes[i]
        bars = ax.bar(cls_counts.keys(), cls_counts.values(),
                      color=['#e74c3c', '#3498db', '#2ecc71', '#f39c12'])
        ax.set_title(f'{split.capitalize()} Set', fontsize=13)
        ax.set_xlabel('Tumor Class')
        ax.set_ylabel('Number of Images')
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 5,
                    str(int(bar.get_height())),
                    ha='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"📊 Class distribution saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════
#  6. VISUALIZE SAMPLE IMAGES
# ══════════════════════════════════════════════════════════
def show_sample_images(data_dir: str = 'data',
                        save_path: str = 'outputs/sample_images.png'):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle('Sample MRI Images — All Classes', fontsize=15, fontweight='bold')

    for col, cls in enumerate(CLASSES):
        for row, split in enumerate(['train', 'test']):
            folder = os.path.join(data_dir, split, cls)
            if os.path.exists(folder):
                imgs = os.listdir(folder)
                if imgs:
                    img = Image.open(os.path.join(folder, imgs[0])).convert('RGB')
                    ax  = axes[row][col]
                    ax.imshow(img)
                    ax.set_title(f"{cls.capitalize()}\n({split})", fontsize=10)
                    ax.axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"📷 Sample images saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    plot_class_distribution()
    show_sample_images()
    train_dl, val_dl, test_dl, classes = get_loaders()
    print("✅ Data loaders ready!")
