"""
=============================================================
  Brain Tumor Detection — Custom CNN (From Scratch)
=============================================================
  Architecture:
    Conv Block x4 → Global Avg Pool → FC → Dropout → Softmax
  Input  : 224×224 RGB MRI image
  Output : 4-class probability (glioma/meningioma/notumor/pituitary)
=============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, f1_score, roc_auc_score)
from sklearn.preprocessing import label_binarize
import time, os

from data_loader import get_loaders, CLASS_NAMES

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥  Device: {DEVICE}")


# ══════════════════════════════════════════════════════════
#  1. CNN ARCHITECTURE
# ══════════════════════════════════════════════════════════
class ConvBlock(nn.Module):
    """Conv → BN → ReLU → MaxPool"""
    def __init__(self, in_ch, out_ch, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class BrainTumorCNN(nn.Module):
    """
    Custom CNN for 4-class Brain Tumor Classification.
    Input: (B, 3, 224, 224)
    """
    def __init__(self, num_classes: int = 4, dropout: float = 0.5):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3,   32),          # → (B, 32,  112, 112)
            ConvBlock(32,  64),          # → (B, 64,   56,  56)
            ConvBlock(64,  128),         # → (B, 128,  28,  28)
            ConvBlock(128, 256),         # → (B, 256,  14,  14)
            ConvBlock(256, 512, pool=False),  # → (B, 512, 14, 14)
            nn.AdaptiveAvgPool2d((1, 1))      # → (B, 512,  1,  1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# ══════════════════════════════════════════════════════════
#  2. TRAIN ONE EPOCH
# ══════════════════════════════════════════════════════════
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_correct, total = 0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        preds = outputs.argmax(dim=1)
        total_loss    += loss.item() * images.size(0)
        total_correct += (preds == labels).sum().item()
        total         += images.size(0)

    return total_loss / total, total_correct / total


# ══════════════════════════════════════════════════════════
#  3. EVALUATE
# ══════════════════════════════════════════════════════════
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total_correct, total = 0, 0, 0
    all_preds, all_probs, all_labels = [], [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            probs   = F.softmax(outputs, dim=1)
            preds   = outputs.argmax(dim=1)

            total_loss    += loss.item() * images.size(0)
            total_correct += (preds == labels).sum().item()
            total         += images.size(0)
            all_preds  += preds.cpu().numpy().tolist()
            all_probs  += probs.cpu().numpy().tolist()
            all_labels += labels.cpu().numpy().tolist()

    return (total_loss / total,
            total_correct / total,
            np.array(all_preds),
            np.array(all_probs),
            np.array(all_labels))


# ══════════════════════════════════════════════════════════
#  4. FULL TRAINING LOOP
# ══════════════════════════════════════════════════════════
def train_cnn(train_dl, val_dl, num_epochs=30, lr=1e-3):
    model = BrainTumorCNN(num_classes=4).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=num_epochs)

    history = {'train_loss': [], 'val_loss': [],
               'train_acc':  [], 'val_acc':  []}
    best_acc, best_state = 0, None

    print("\n🚀 Training Custom CNN...")
    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_dl, criterion, optimizer, DEVICE)
        vl_loss, vl_acc, _, _, _ = evaluate(model, val_dl, criterion, DEVICE)
        scheduler.step()

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)

        if vl_acc > best_acc:
            best_acc   = vl_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{num_epochs}  "
                  f"TrLoss:{tr_loss:.4f} TrAcc:{tr_acc:.4f}  "
                  f"VlLoss:{vl_loss:.4f} VlAcc:{vl_acc:.4f}  "
                  f"({time.time()-t0:.1f}s)")

    model.load_state_dict(best_state)
    print(f"\n✅ Best Val Acc: {best_acc:.4f}")
    return model, history


# ══════════════════════════════════════════════════════════
#  5. PLOT TRAINING CURVES
# ══════════════════════════════════════════════════════════
def plot_training(history, title='Custom CNN',
                  save_path='outputs/cnn_training.png'):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'{title} — Training History',
                 fontsize=14, fontweight='bold')

    for ax, metric in zip(axes, ['loss', 'acc']):
        ax.plot(history[f'train_{metric}'], label='Train', marker='.')
        ax.plot(history[f'val_{metric}'],   label='Val',   marker='.')
        ax.set_title(metric.capitalize())
        ax.set_xlabel('Epoch')
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"📊 Training curves saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════
#  6. FINAL TEST EVALUATION
# ══════════════════════════════════════════════════════════
def final_test(model, test_dl, model_name='Custom CNN',
               save_prefix='cnn'):
    criterion = nn.CrossEntropyLoss()
    _, acc, y_pred, y_prob, y_true = evaluate(model, test_dl, criterion, DEVICE)
    f1  = f1_score(y_true, y_pred, average='weighted')

    # ROC-AUC (one-vs-rest)
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    auc   = roc_auc_score(y_bin, y_prob, multi_class='ovr', average='weighted')

    print(f"\n{'='*55}")
    print(f"  📊 {model_name} — TEST RESULTS")
    print(f"{'='*55}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred,
          target_names=list(CLASS_NAMES.values())))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES.values(),
                yticklabels=CLASS_NAMES.values())
    plt.title(f'{model_name} — Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'outputs/{save_prefix}_confusion.png', dpi=150)
    plt.show()

    return {"model": model_name, "accuracy": acc,
            "f1": f1, "roc_auc": auc,
            "y_pred": y_pred, "y_prob": y_prob}


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    train_dl, val_dl, test_dl, _ = get_loaders()

    model, history = train_cnn(train_dl, val_dl, num_epochs=30)
    plot_training(history)
    results = final_test(model, test_dl)

    # Save model
    torch.save(model.state_dict(), 'models/cnn_scratch.pth')
    print("💾 CNN model saved → models/cnn_scratch.pth")
