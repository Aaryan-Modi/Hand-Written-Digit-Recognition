import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import numpy as np
from PIL import Image, ImageOps
from joblib import load
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Digit Recognizer", page_icon="✏️", layout="centered")

st.markdown("""
<style>
.block-container { padding-top: 2rem; max-width: 780px; }
.title { font-size: 1.6rem; font-weight: 500; margin-bottom: 0.2rem; }
.subtitle { color: gray; font-size: 0.9rem; margin-bottom: 1.5rem; }
.pred-box {
    background: #f8f9fa;
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
    margin-bottom: 12px;
}
.pred-number { font-size: 5rem; font-weight: 500; line-height: 1; }
.pred-label { font-size: 0.75rem; color: gray; margin-top: 6px; }
.info-box {
    background: #f8f9fa;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    font-size: 0.85rem;
    margin-bottom: 12px;
}
.info-box b { display: block; margin-bottom: 8px; color: #444; }
.info-row { display: flex; justify-content: space-between; padding: 3px 0; color: #555; }
.tip { display: flex; align-items: center; gap: 8px; padding: 3px 0; color: #555; }
.stButton > button {
    width: 100%;
    border-radius: 8px;
    padding: 0.5rem;
    font-size: 0.9rem;
}
</style>
""", unsafe_allow_html=True)

model = load('digit_model_svm.joblib')

st.markdown('<div class="title">Digit recognizer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Draw any digit from 0–9 and let AI predict it</div>', unsafe_allow_html=True)

left, right = st.columns([1.1, 0.9])

with left:
    st.markdown("**Drawing canvas**")
    canvas = st_canvas(
        fill_color="black",
        stroke_width=22,
        stroke_color="black",
        background_color="#ffffff",
        height=320,
        width=360,
        drawing_mode="freedraw",
        key="canvas"
    )
    c1, c2 = st.columns([1, 2])
    with c1:
        clear = st.button("🗑 Clear")
    with c2:
        predict_btn = st.button("🔍 Predict digit")

with right:
    prediction_placeholder = st.empty()
    
    prediction_placeholder.markdown("""
    <div class="pred-box">
        <div class="pred-number">—</div>
        <div class="pred-label">draw a digit and click predict</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>Tips for better accuracy</b>
        <div class="tip">✏️ Draw large and centered</div>
        <div class="tip">〰️ Use thick strokes</div>
        <div class="tip">🔄 Clear and retry if wrong</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <b>Model info</b>
        <div class="info-row"><span>Algorithm</span><span>SVM</span></div>
        <div class="info-row"><span>Training data</span><span>60,000 samples</span></div>
        <div class="info-row"><span>Accuracy</span><span>98.41%</span></div>
    </div>
    """, unsafe_allow_html=True)

if predict_btn and canvas.image_data is not None:
    img = Image.fromarray(canvas.image_data.astype('uint8'), 'RGBA')
    img = img.convert('L')
    img = ImageOps.invert(img)

    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
        img = ImageOps.expand(img, border=40, fill=0)

    img = img.resize((28, 28), Image.LANCZOS)
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = img_array.flatten().reshape(1, -1)

    prediction = model.predict(img_array)
    # debug - see what model actually receives
    debug_img = img.resize((140, 140), Image.NEAREST)
    st.image(debug_img, caption="What model sees (scaled up)", clamp=True)

    with right:
        prediction_placeholder.markdown(f"""
        <div class="pred-box">
            <div class="pred-number">{prediction[0]}</div>
            <div class="pred-label">LGBM model · MNIST trained</div>
        </div>
        """, unsafe_allow_html=True)