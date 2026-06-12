# 🧠 Brain Tumor Detection — CNN + ResNet50 Transfer Learning

> **Research Internship Project — IIT Jharkhand (JSR)**  
> Comparative study of Custom CNN vs ResNet50 Transfer Learning  
> with Grad-CAM explainability for Brain Tumor MRI classification

---

## 📌 Problem Statement
Brain tumor diagnosis from MRI scans is critical but time-consuming. This project builds a **4-class classifier** to detect tumor types using Deep Learning, comparing a custom CNN architecture against ResNet50 Transfer Learning, with **Grad-CAM heatmaps** for model interpretability.

---

## 📊 Dataset
- **Brain Tumor MRI Dataset** — 7,023 MRI images
- Source: [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- Classes: **Glioma | Meningioma | No Tumor | Pituitary**

---

## 🏗️ Project Structure

```
brain_tumor_detection/
│
├── data/
│   ├── train/{glioma, meningioma, notumor, pituitary}/
│   └── test/ {glioma, meningioma, notumor, pituitary}/
│
├── models/
│   ├── cnn_scratch.pth
│   └── resnet50_finetuned.pth
│
├── outputs/
│   ├── class_dist.png
│   ├── sample_images.png
│   ├── cnn_training.png       ← CNN training curves
│   ├── resnet_training.png    ← ResNet training curves
│   ├── cnn_confusion.png
│   ├── resnet_confusion.png
│   ├── gradcam_glioma.png     ← Grad-CAM heatmaps
│   ├── gradcam_meningioma.png
│   ├── gradcam_notumor.png
│   ├── gradcam_pituitary.png
│   ├── pca_tsne.png           ← Feature space visualization
│   ├── model_comparison.png
│   └── final_comparison.csv
│
├── data_loader.py       → Dataset, augmentation, EDA
├── cnn_scratch.py       → Custom CNN (4 ConvBlocks + GAP)
├── resnet50_transfer.py → ResNet50 fine-tuning + Grad-CAM
├── compare_models.py    → Comparison charts + PCA/t-SNE
├── app.py               → Streamlit web app
├── requirements.txt
└── README.md
```

---

## 🧠 Model Architectures

### Custom CNN
```
Input (224×224×3)
  → ConvBlock(32)  → MaxPool  [112×112]
  → ConvBlock(64)  → MaxPool  [56×56]
  → ConvBlock(128) → MaxPool  [28×28]
  → ConvBlock(256) → MaxPool  [14×14]
  → ConvBlock(512) → GAP      [1×1]
  → FC(256) → Dropout(0.5) → FC(4) → Softmax
```

### ResNet50 Transfer Learning
```
Phase 1: Pretrained ResNet50 (frozen) + New FC Head → 5 epochs
Phase 2: Unfreeze last 2 layers + Fine-tune all    → 20 epochs
```

---

## 📈 Expected Results

| Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|
| Custom CNN | ~88% | ~88% | ~97% |
| **ResNet50 TL** | **~97%** | **~97%** | **~99.6%** |

---

## 🔥 Grad-CAM
Grad-CAM highlights which regions of the MRI the model focuses on for its prediction — making the model **explainable and trustworthy** for medical AI.

---

## ⚙️ How to Run

```bash
# 1. Install
pip install -r requirements.txt

# 2. Download dataset from Kaggle → extract to data/

# 3. Run EDA
python data_loader.py

# 4. Train Custom CNN
python cnn_scratch.py

# 5. Train ResNet50
python resnet50_transfer.py

# 6. Compare
python compare_models.py

# 7. Web App
streamlit run app.py
```

---

## 🛠️ Tech Stack
`Python` `PyTorch` `TorchVision` `ResNet50` `Grad-CAM`  
`Scikit-learn` `OpenCV` `Matplotlib` `Seaborn` `Streamlit`

---

## 👨‍💻 Author
**aAditya Kumar Shaw** | B.Tech — JGEC | Research Intern — IIT JSR
