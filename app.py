import streamlit as st
from caption_model import ImageCaptioner
from segment_model import ImageSegmenter
from PIL import Image
import numpy as np
import io
import random
from streamlit_image_comparison import image_comparison


st.set_page_config(page_title="AI Vision Studio: Caption & Segment", layout="wide")

st.markdown("""
    <style>

        /* Dark Gradient Background */
        .stApp {
            background: linear-gradient(135deg, #0d0d0d 0%, #101820 35%, #0a0f1f 100%);
            background-attachment: fixed;
            color: #ffffff !important;
            font-family: "Poppins", sans-serif;
        }

        /* Glass Cards */
        .glass-card {
            background: rgba(255, 255, 255, 0.07);
            padding: 25px;
            border-radius: 18px;
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.45);
            backdrop-filter: blur(8px);
            margin-bottom: 25px;
        }

        /* Title */
        .title {
            font-size: 45px;
            font-weight: 900;
            text-align: center;
            background: linear-gradient(90deg, #4dc9ff, #00b0ff, #0088ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            filter: drop-shadow(0px 0px 6px #009dff);
        }

        /* Caption Box */
        .caption-box {
            background: rgba(255,255,255,0.12);
            padding: 18px;
            border-radius: 14px;
            margin-top: 15px;
            font-size: 1.1rem;
            border-left: 6px solid #00b0ff;
            box-shadow: 0px 4px 22px rgba(0,0,0,0.35);
        }

        /* Buttons */
        .stButton>button {
            border-radius: 10px;
            padding: 12px 25px;
            background: linear-gradient(90deg, #007bff, #0055ff);
            color: white;
            border: none;
            font-size: 17px;
            font-weight: 800;
            box-shadow: 0px 4px 20px rgba(0, 119, 255, 0.5);
            transition: 0.25s;
        }

        .stButton>button:hover {
            transform: scale(1.07);
            box-shadow: 0px 6px 28px rgba(0, 140, 255, 0.8);
        }

        /* Sidebar */
        [data-testid="stSidebar"] {
            background: #0e1117 !important;
        }
        .sidebar-title {
            font-size: 26px;
            font-weight: 800;
            color: #4dc9ff;
            text-shadow: 0px 0px 8px #008cff;
        }
        .sidebar-text {
            font-size: 15px;
            font-weight: 600;
            color: #cbd5e1;
        }

        .footer {
            text-align: center;
            margin-top: 40px;
            color: #4dc9ff;
        }

    </style>
""", unsafe_allow_html=True)


st.markdown("<h1 class='title'>🧠 AI Vision Studio</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; font-size:17px; color:#4dc9ff;'>Developed by <b>Sumeet Mane</b></p>", unsafe_allow_html=True)


st.sidebar.markdown("<h2 class='sidebar-title'>📘 About</h2>", unsafe_allow_html=True)

st.sidebar.markdown("""
<div class='sidebar-text'>
<b>AI Vision Studio</b> integrates:

✨ Deep Image Captioning  
✨ Smart Image Segmentation  

---

### Controls
</div>
""", unsafe_allow_html=True)

threshold = st.sidebar.slider("Segmentation Confidence", 0.3, 0.95, 0.7)
num_captions = st.sidebar.slider("Number of Caption Suggestions", 1, 5, 3)

# Load models
if "captioner" not in st.session_state:
    st.session_state.captioner = ImageCaptioner()

if "segmenter" not in st.session_state:
    st.session_state.segmenter = ImageSegmenter(threshold=threshold)


st.markdown("<div class='glass-card'>", unsafe_allow_html=True)

st.header("📤 Upload Image")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    st.markdown("---")
    st.subheader("📝 Step 1: Image Captioning")

    with st.spinner("Generating captions..."):
        captions = []
        for _ in range(num_captions):
            cap = st.session_state.captioner.generate_caption(uploaded_file)
            captions.append(cap)

        captions = list(set(captions))

    best_caption = random.choice(captions)

    st.markdown(f"<div class='caption-box'><b>🗣️ Best Caption:</b> {best_caption}</div>", unsafe_allow_html=True)

    if len(captions) > 1:
        with st.expander("💡 View All Captions"):
            for c in captions:
                st.write("- ", c)

    if st.button("🔄 Regenerate Caption"):
        with st.spinner("Regenerating caption..."):
            new_cap = st.session_state.captioner.generate_caption(uploaded_file)

        st.markdown(f"<div class='caption-box'><b>✨ New Caption:</b> {new_cap}</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🎨 Step 2: Image Segmentation")

    with st.spinner("Segmenting image..."):
        segmented = st.session_state.segmenter.segment_image(uploaded_file)

    segmented_pil = Image.fromarray(np.uint8(segmented))

    image_comparison(
        img1=image,
        img2=segmented_pil,
        label1="Original",
        label2="Segmented",
        width=700
    )

    buf = io.BytesIO()
    segmented_pil.save(buf, format="PNG")

    st.download_button(
        label="⬇️ Download Segmented Image",
        data=buf.getvalue(),
        file_name="segmented_output.png",
        mime="image/png",
    )

st.markdown("</div>", unsafe_allow_html=True)

# FOOTER
st.markdown("<p class='footer'>© 2025 AI Vision Studio | Built by Sumeet Mane</p>", unsafe_allow_html=True)
