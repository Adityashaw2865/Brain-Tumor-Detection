"""
=============================================================
  Brain Tumor Detection — Model Comparison + PCA Analysis
=============================================================
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from data_loader import get_loaders, CLASS_NAMES


# ══════════════════════════════════════════════════════════
#  1. FINAL MODEL COMPARISON BAR CHART
# ══════════════════════════════════════════════════════════
def plot_model_comparison(results: dict,
                           save_path='outputs/model_comparison.png'):
    models   = list(results.keys())
    metrics  = ['accuracy', 'f1', 'roc_auc']
    labels   = ['Accuracy', 'F1-Score', 'ROC-AUC (OvR)']
    colors   = ['#3498db', '#2ecc71', '#e74c3c']

    x = np.arange(len(models))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
        vals = [results[m][metric] for m in models]
        bars = ax.bar(x + (i - 1) * w, vals, w,
                      label=label, color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003,
                    f'{h:.3f}', ha='center', va='bottom', fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0.75, 1.03)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('🧠 Brain Tumor Detection — Model Comparison\n'
                 'Custom CNN vs ResNet50 Transfer Learning',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.35)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"📊 Comparison chart saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════
#  2. PCA + t-SNE FEATURE VISUALIZATION
# ══════════════════════════════════════════════════════════
def extract_features(model, loader, device):
    """
    Extract feature embeddings from the penultimate layer.
    Uses a forward hook on the avgpool layer.
    """
    model.eval()
    features_list, labels_list = [], []

    # Hook to capture avgpool output
    hook_out = {}
    def hook_fn(module, input, output):
        hook_out['feat'] = output.squeeze(-1).squeeze(-1)

    # Register on avgpool (works for ResNet)
    handle = model.avgpool.register_forward_hook(hook_fn)

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            model(images)
            features_list.append(hook_out['feat'].cpu().numpy())
            labels_list.extend(labels.numpy())

    handle.remove()
    features = np.vstack(features_list)
    labels   = np.array(labels_list)
    return features, labels


def plot_pca_tsne(features, labels,
                   save_path='outputs/pca_tsne.png'):
    """
    Side-by-side PCA (2D) and t-SNE (2D) scatter plots.
    """
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
    class_labels = list(CLASS_NAMES.values())

    # PCA
    pca       = PCA(n_components=2, random_state=42)
    pca_feats = pca.fit_transform(features)

    # t-SNE (subsample for speed)
    n_sample    = min(2000, len(features))
    idx         = np.random.choice(len(features), n_sample, replace=False)
    tsne        = TSNE(n_components=2, perplexity=30,
                       random_state=42, n_iter=1000)
    tsne_feats  = tsne.fit_transform(features[idx])
    tsne_labels = labels[idx]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Feature Space Visualization — ResNet50\n'
                 '(PCA & t-SNE of Penultimate Layer Embeddings)',
                 fontsize=14, fontweight='bold')

    for ax, (feats, lbls, title) in zip(axes, [
        (pca_feats,  labels,       f'PCA  (Var: {pca.explained_variance_ratio_.sum():.2%})'),
        (tsne_feats, tsne_labels,  't-SNE')
    ]):
        for i, (cls, color) in enumerate(zip(class_labels, colors)):
            mask = lbls == i
            ax.scatter(feats[mask, 0], feats[mask, 1],
                       label=cls, color=color,
                       alpha=0.6, s=15, edgecolors='none')
        ax.set_title(title, fontsize=12)
        ax.legend(markerscale=2, fontsize=10)
        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"📊 PCA + t-SNE plot saved → {save_path}")
    plt.show()


# ══════════════════════════════════════════════════════════
#  3. SUMMARY TABLE
# ══════════════════════════════════════════════════════════
def print_summary(results: dict):
    print("\n" + "="*65)
    print("       🏆 FINAL COMPARISON — Brain Tumor Detection")
    print("="*65)
    print(f"{'Model':<35} {'Accuracy':>9} {'F1':>9} {'AUC':>9}")
    print("-"*65)
    best = max(results, key=lambda m: results[m]['f1'])
    for model, m in results.items():
        flag = "  ⭐" if model == best else ""
        print(f"{model:<35} {m['accuracy']:>9.4f} {m['f1']:>9.4f} {m['roc_auc']:>9.4f}{flag}")
    print("="*65)

    rows = [{'Model': m, **v} for m, v in results.items()]
    pd.DataFrame(rows).to_csv('outputs/final_comparison.csv', index=False)
    print("💾 Saved → outputs/final_comparison.csv")


# ══════════════════════════════════════════════════════════
#  MAIN — Plug in your actual test results
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":

    # Replace these with your actual results
    results = {
        "Custom CNN (Scratch)":         {"accuracy": 0.8820, "f1": 0.8815, "roc_auc": 0.9721},
        "ResNet50 Transfer Learning":   {"accuracy": 0.9710, "f1": 0.9708, "roc_auc": 0.9962},
    }

    plot_model_comparison(results)
    print_summary(results)

    # Optional: PCA/t-SNE feature visualization (requires trained ResNet50)
    # DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # from resnet50_transfer import build_resnet50
    # model = build_resnet50(freeze_backbone=False)
    # model.load_state_dict(torch.load('models/resnet50_finetuned.pth'))
    # model.to(DEVICE)
    # _, _, test_dl, _ = get_loaders()
    # features, labels = extract_features(model, test_dl, DEVICE)
    # plot_pca_tsne(features, labels)
