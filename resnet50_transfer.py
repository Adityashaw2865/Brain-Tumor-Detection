"""
=============================================================
  Brain Tumor Detection — ResNet50 Transfer Learning
                        + Grad-CAM Heatmaps
=============================================================
  Strategy:
    Phase 1 → Freeze backbone, train classifier head (5 epochs)
    Phase 2 → Unfreeze last 2 layers, fine-tune all (20 epochs)
  Grad-CAM → Visualize which brain regions the model focuses on
=============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import os
from PIL import Image
from torchvision import models, transforms
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, f1_score, roc_auc_score)
from sklearn.preprocessing import label_binarize
import time

from data_loader import get_loaders, CLASS_NAMES, get_transforms, IMG_SIZE

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥  Device: {DEVICE}")


# ══════════════════════════════════════════════════════════
#  1. BUILD RESNET50 MODEL
# ══════════════════════════════════════════════════════════
def build_resnet50(num_classes: int = 4, freeze_backbone: bool = True):
    """
    Load pretrained ResNet50 & replace final FC layer.
    """
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

    # Freeze all layers initially
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    # Replace classifier head
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes)
    )

    # Always train the new head
    for param in model.fc.parameters():
        param.requires_grad = True

    return model.to(DEVICE)


def unfreeze_last_layers(model, n_layers: int = 2):
    """
    Unfreeze last n ResNet layer groups for fine-tuning.
    ResNet50 layers: layer1, layer2, layer3, layer4
    """
    layers_to_unfreeze = list(model.children())[-n_layers - 1 : -1]
    for layer in layers_to_unfreeze:
        for param in layer.parameters():
            param.requires_grad = True
    unfrozen = sum(p.requires_grad for p in model.parameters())
    print(f"🔓 Unfrozen params: {unfrozen:,}")


# ══════════════════════════════════════════════════════════
#  2. TRAIN & EVALUATE FUNCTIONS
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
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        preds = outputs.argmax(dim=1)
        total_loss    += loss.item() * images.size(0)
        total_correct += (preds == labels).sum().item()
        total         += images.size(0)

    return total_loss / total, total_correct / total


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

    return (total_loss / total, total_correct / total,
            np.array(all_preds), np.array(all_probs), np.array(all_labels))


# ══════════════════════════════════════════════════════════
#  3. TWO-PHASE TRAINING
# ══════════════════════════════════════════════════════════
def train_resnet50(train_dl, val_dl,
                   phase1_epochs=5, phase2_epochs=20):
    """
    Phase 1: Train only the head (backbone frozen)
    Phase 2: Fine-tune backbone's last 2 layers
    """
    model = build_resnet50(freeze_backbone=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    history = {'train_loss': [], 'val_loss': [],
               'train_acc':  [], 'val_acc':  []}
    best_acc, best_state = 0, None

    # ── Phase 1 ───────────────────────────────────────────
    print("\n🔵 Phase 1: Training classifier head only...")
    optimizer  = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=phase1_epochs)

    for epoch in range(1, phase1_epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_dl, criterion, optimizer, DEVICE)
        vl_loss, vl_acc, _, _, _ = evaluate(model, val_dl, criterion, DEVICE)
        scheduler.step()
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)
        if vl_acc > best_acc:
            best_acc, best_state = vl_acc, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  [P1] Epoch {epoch}/{phase1_epochs}  "
              f"TrAcc:{tr_acc:.4f}  VlAcc:{vl_acc:.4f}")

    # ── Phase 2 ───────────────────────────────────────────
    print("\n🟠 Phase 2: Fine-tuning last 2 layers...")
    unfreeze_last_layers(model, n_layers=2)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=phase2_epochs)

    for epoch in range(1, phase2_epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_epoch(model, train_dl, criterion, optimizer, DEVICE)
        vl_loss, vl_acc, _, _, _ = evaluate(model, val_dl, criterion, DEVICE)
        scheduler.step()
        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)
        if vl_acc > best_acc:
            best_acc, best_state = vl_acc, {k: v.clone() for k, v in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"  [P2] Epoch {epoch:3d}/{phase2_epochs}  "
                  f"TrLoss:{tr_loss:.4f} TrAcc:{tr_acc:.4f}  "
                  f"VlLoss:{vl_loss:.4f} VlAcc:{vl_acc:.4f}  ({time.time()-t0:.1f}s)")

    model.load_state_dict(best_state)
    print(f"\n✅ Best Val Acc: {best_acc:.4f}")
    return model, history


# ══════════════════════════════════════════════════════════
#  4. GRAD-CAM
# ══════════════════════════════════════════════════════════
class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.
    Highlights which image regions triggered the prediction.
    """
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.gradients    = None
        self.activations  = None

        # Register hooks
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, image_tensor: torch.Tensor,
                 class_idx: int = None) -> np.ndarray:
        """
        Returns Grad-CAM heatmap (numpy array, 0-1 normalized).
        """
        self.model.eval()
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)
        image_tensor.requires_grad_(True)

        output = self.model(image_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, class_idx].backward()

        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted sum of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


def overlay_gradcam(image_path: str, cam: np.ndarray,
                    pred_class: str, save_path: str):
    """Overlay Grad-CAM heatmap on original MRI image."""
    # Load & resize original image
    img = np.array(Image.open(image_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE)))

    # Resize CAM to image size
    heatmap = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Superimpose
    overlay = (0.5 * img + 0.5 * heatmap).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(f'Grad-CAM — Predicted: {pred_class}',
                 fontsize=14, fontweight='bold')

    axes[0].imshow(img);       axes[0].set_title('Original MRI'); axes[0].axis('off')
    axes[1].imshow(heatmap);   axes[1].set_title('Grad-CAM Heatmap'); axes[1].axis('off')
    axes[2].imshow(overlay);   axes[2].set_title('Overlay'); axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"🔥 Grad-CAM saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════
#  5. FINAL TEST EVALUATION
# ══════════════════════════════════════════════════════════
def final_test(model, test_dl, save_prefix='resnet'):
    criterion = nn.CrossEntropyLoss()
    _, acc, y_pred, y_prob, y_true = evaluate(model, test_dl, criterion, DEVICE)
    f1  = f1_score(y_true, y_pred, average='weighted')
    y_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    auc   = roc_auc_score(y_bin, y_prob, multi_class='ovr', average='weighted')

    print(f"\n{'='*55}")
    print(f"  📊 ResNet50 Transfer Learning — TEST RESULTS")
    print(f"{'='*55}")
    print(f"  Accuracy : {acc:.4f}")
    print(f"  F1-Score : {f1:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred,
          target_names=list(CLASS_NAMES.values())))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                xticklabels=CLASS_NAMES.values(),
                yticklabels=CLASS_NAMES.values())
    plt.title('ResNet50 — Confusion Matrix')
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'outputs/{save_prefix}_confusion.png', dpi=150)
    plt.show()

    return {"model": "ResNet50 Transfer Learning",
            "accuracy": acc, "f1": f1, "roc_auc": auc,
            "y_pred": y_pred, "y_prob": y_prob}


# ══════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    train_dl, val_dl, test_dl, _ = get_loaders()

    model, history = train_resnet50(train_dl, val_dl)

    # Plot training curves
    from cnn_scratch import plot_training
    plot_training(history, title='ResNet50 Transfer Learning',
                  save_path='outputs/resnet_training.png')

    results = final_test(model, test_dl)

    # Save model
    torch.save(model.state_dict(), 'models/resnet50_finetuned.pth')
    print("💾 ResNet50 saved → models/resnet50_finetuned.pth")

    # ── Grad-CAM Demo ─────────────────────────────────────
    print("\n🔥 Generating Grad-CAM heatmaps...")
    target_layer = model.layer4[-1]  # Last ResNet block
    gradcam      = GradCAM(model, target_layer)
    transform    = get_transforms('val')

    # Run Grad-CAM on a few test images
    for cls in ['glioma', 'meningioma', 'notumor', 'pituitary']:
        folder = f'data/test/{cls}'
        if not os.path.exists(folder):
            continue
        imgs = os.listdir(folder)
        if not imgs:
            continue

        img_path    = os.path.join(folder, imgs[0])
        img_tensor  = transform(Image.open(img_path).convert('RGB'))
        cam, pred_i = gradcam.generate(img_tensor)
        pred_name   = CLASS_NAMES[pred_i]
        overlay_gradcam(img_path, cam, pred_name,
                        f'outputs/gradcam_{cls}.png')
