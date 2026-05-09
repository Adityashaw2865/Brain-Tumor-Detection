"""
=============================================================
  Brain Tumor Detection — Streamlit Web App
  Run: streamlit run app.py
=============================================================
"""

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import models, transforms
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import cv2

from data_loader import CLASS_NAMES, IMG_SIZE, get_transforms
from cnn_scratch import BrainTumorCNN
from resnet50_transfer import build_resnet50, GradCAM

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ── Page config ───────────────────────────────────────────
st.set_page_config(page_title="Brain Tumor Detector",
                   page_icon="🧠", layout="wide")

st.markdown("""
<style>
  .title { font-size:2.2rem; font-weight:700; color:#1a1a2e; }
  .sub   { color:#666; margin-bottom:1.5rem; }
  .glioma     { border-left:5px solid #e74c3c; background:#ffe0e0; padding:1rem; border-radius:8px; }
  .meningioma { border-left:5px solid #3498db; background:#e0eeff; padding:1rem; border-radius:8px; }
  .notumor    { border-left:5px solid #2ecc71; background:#e0ffe8; padding:1rem; border-radius:8px; }
  .pituitary  { border-left:5px solid #f39c12; background:#fff5e0; padding:1rem; border-radius:8px; }
</style>
""", unsafe_allow_html=True)

CLASS_CSS = {0:'glioma', 1:'meningioma', 2:'notumor', 3:'pituitary'}
CLASS_INFO = {
    0: "⚠️ Glioma — A tumor in the brain/spinal cord. Requires immediate medical attention.",
    1: "⚠️ Meningioma — A tumor forming in the meninges. Usually slow-growing.",
    2: "✅ No Tumor Detected — MRI appears normal.",
    3: "⚠️ Pituitary Tumor — A growth on the pituitary gland. Usually benign."
}


# ══════════════════════════════════════════════════════════
#  LOAD MODELS
# ══════════════════════════════════════════════════════════
@st.cache_resource
def load_cnn():
    model = BrainTumorCNN(num_classes=4)
    model.load_state_dict(torch.load('models/cnn_scratch.pth',
                          map_location=DEVICE))
    return model.to(DEVICE).eval()

@st.cache_resource
def load_resnet():
    model = build_resnet50(freeze_backbone=False)
    model.load_state_dict(torch.load('models/resnet50_finetuned.pth',
                          map_location=DEVICE))
    return model.to(DEVICE).eval()


# ══════════════════════════════════════════════════════════
#  PREDICTION
# ══════════════════════════════════════════════════════════
def predict(model, image: Image.Image):
    transform   = get_transforms('val')
    img_tensor  = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs   = F.softmax(outputs, dim=1)[0].cpu().numpy()
        pred    = probs.argmax()

    return pred, probs


# ══════════════════════════════════════════════════════════
#  GRAD-CAM
# ══════════════════════════════════════════════════════════
def get_gradcam(model, image: Image.Image):
    target_layer = model.layer4[-1]
    gradcam      = GradCAM(model, target_layer)
    transform    = get_transforms('val')
    img_tensor   = transform(image)
    cam, pred_i  = gradcam.generate(img_tensor)

    img_np  = np.array(image.resize((IMG_SIZE, IMG_SIZE)))
    heatmap = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = (0.5 * img_np + 0.5 * heatmap).astype(np.uint8)
    return overlay, pred_i


# ══════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════
st.markdown('<p class="title">🧠 Brain Tumor Detection</p>', unsafe_allow_html=True)
st.markdown('<p class="sub">CNN from Scratch vs ResNet50 Transfer Learning + Grad-CAM | IIT JSR Research</p>',
            unsafe_allow_html=True)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Upload MRI Image")
    uploaded = st.file_uploader("Upload a Brain MRI (JPG/PNG)",
                                 type=['jpg', 'jpeg', 'png'])
    model_choice = st.radio("Select Model:",
                             ["🔥 ResNet50 (Accurate)", "⚡ Custom CNN (Fast)"],
                             horizontal=True)
    show_gradcam = st.checkbox("🔥 Show Grad-CAM Heatmap", value=True)

with col2:
    if uploaded:
        image = Image.open(uploaded).convert('RGB')
        st.image(image, caption="Uploaded MRI", use_column_width=True)

if uploaded and st.button("🔍 Detect Tumor", use_container_width=True):
    with st.spinner("Analyzing MRI scan..."):
        if "ResNet50" in model_choice:
            model = load_resnet()
        else:
            model = load_cnn()

        pred, probs = predict(model, image)

    cls_name = CLASS_NAMES[pred]
    css_cls  = CLASS_CSS[pred]
    info     = CLASS_INFO[pred]

    st.markdown(f"""
    <div class="{css_cls}">
      <h3>Prediction: <strong>{cls_name}</strong></h3>
      <p>{info}</p>
      <p>Confidence: <strong>{probs[pred]*100:.1f}%</strong></p>
    </div>
    """, unsafe_allow_html=True)

    # Probability bar chart
    st.subheader("Class Probabilities")
    fig, ax = plt.subplots(figsize=(8, 3))
    colors  = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
    bars    = ax.barh(list(CLASS_NAMES.values()), probs, color=colors)
    ax.set_xlim(0, 1)
    for bar, prob in zip(bars, probs):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{prob*100:.1f}%', va='center', fontsize=10)
    ax.set_xlabel('Probability')
    ax.set_title('Prediction Confidence per Class')
    plt.tight_layout()
    st.pyplot(fig)

    # Grad-CAM
    if show_gradcam and "ResNet50" in model_choice:
        st.subheader("🔥 Grad-CAM — Where the Model Looks")
        overlay, _ = get_gradcam(model, image)
        col_a, col_b = st.columns(2)
        col_a.image(image,   caption="Original MRI",     use_column_width=True)
        col_b.image(overlay, caption="Grad-CAM Overlay", use_column_width=True)

st.divider()
st.caption("⚠️ For educational research only. Not a medical diagnostic tool. | IIT JSR Internship")
