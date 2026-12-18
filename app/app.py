import streamlit as st
from ultralytics import YOLO
from PIL import Image
from pathlib import Path
import pandas as pd
import time

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Orchard AI | Apple Detection",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Repo root (one level above app/), so the app works wherever the repo is cloned
PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_CONFIG = {
    "Baseline (640px)": {
        "path": PROJECT_DIR / "models/baseline/yolov8n_baseline/weights/best.pt",
        "imgsz": 640,
        "role": "Original baseline experiment"
    },
    "Augmented (640px)": {
        "path": PROJECT_DIR / "models/augmented/yolov8n_augmented/weights/best.pt",
        "imgsz": 640,
        "role": "Best test-set counting result"
    },
    "Reduced Augmentation (640px)": {
        "path": PROJECT_DIR / "models/reduced_augmentation/yolov8n_reduced_augmentation/weights/best.pt",
        "imgsz": 640,
        "role": "Reduced augmentation experiment"
    },
    "Improved (960px)": {
        "path": PROJECT_DIR / "models/improved/yolov8n_960/weights/best.pt",
        "imgsz": 960,
        "role": "Best test-set detection metrics"
    }
}

DEFAULT_MODEL = "Augmented (640px)"

# ==========================================
# CUSTOM PROFESSIONAL DESIGN
# ==========================================

st.markdown("""
<style>

/* GLOBAL FONT AND BACKGROUND */

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #F4F7F4;
}

/* MAIN CONTENT TEXT */

[data-testid="stMain"] {
    color: #24382D;
}

.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3 {
    color: #153D2B !important;
    font-weight: 800 !important;
    letter-spacing: -0.4px;
}

.stMarkdown h1 {
    font-size: 34px !important;
}

.stMarkdown h2 {
    font-size: 27px !important;
}

.stMarkdown h3 {
    font-size: 21px !important;
    margin-top: 15px !important;
    margin-bottom: 10px !important;
}

.stMarkdown p,
.stMarkdown li {
    color: #405449 !important;
    font-size: 15px !important;
    line-height: 1.75 !important;
}

/* SIDEBAR */

[data-testid="stSidebar"] {
    background-color: #102B21;
}

[data-testid="stSidebar"] * {
    color: #F0F7F1 !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #C0D5C6 !important;
}

/* MAIN TITLE */

.main-title {
    color: #153D2B;
    font-size: 37px;
    font-weight: 800;
    letter-spacing: -1px;
    margin-bottom: 4px;
}

.subtitle {
    color: #64766B;
    font-size: 16px;
    margin-bottom: 25px;
}

/* HERO SECTION */

.hero {
    background: linear-gradient(120deg, #153D2D, #286747);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h2 {
    color: #FFFFFF !important;
    font-size: 29px !important;
    font-weight: 800 !important;
    margin-bottom: 8px;
}

.hero p {
    color: #E0EEE4 !important;
    font-size: 16px !important;
    line-height: 1.7;
}

/* METRIC CARDS */

.metric-card {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #DCE8DE;
    box-shadow: 0 3px 12px rgba(20, 60, 40, 0.04);
    min-height: 125px;
}

.metric-label {
    color: #65796C;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.8px;
}

.metric-value {
    color: #194B34;
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
    margin-bottom: 5px;
}

/* SECTION TITLES */

.section-title {
    color: #194B34;
    font-size: 23px;
    font-weight: 800;
    margin-top: 22px;
    margin-bottom: 15px;
}

/* TECHNOLOGY CARDS */

.tech-card {
    background: #FFFFFF;
    border: 1px solid #DCE8DE;
    border-radius: 15px;
    padding: 22px;
    min-height: 155px;
    box-shadow: 0 3px 12px rgba(20, 60, 40, 0.04);
}

.tech-card h3 {
    color: #194B34 !important;
    font-size: 19px !important;
    font-weight: 800 !important;
    margin-top: 0 !important;
}

.tech-card p {
    color: #566B5D !important;
    font-size: 14px !important;
}

/* BUTTONS */

div.stButton > button {
    background: #216443;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px 20px;
    font-weight: 700;
    min-height: 43px;
}

div.stButton > button:hover {
    background: #174B31;
    color: white;
    border: none;
}

/* FILE UPLOADER */

[data-testid="stFileUploader"] {
    background: white;
    border-radius: 14px;
    padding: 15px;
    border: 1px dashed #91B59B;
}

[data-testid="stFileUploader"] * {
    color: #304C3A;
}

/* METRICS */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DFE9E0;
    padding: 17px;
    border-radius: 13px;
}

[data-testid="stMetricLabel"] {
    color: #64766B !important;
    font-weight: 700 !important;
}

[data-testid="stMetricValue"] {
    color: #194B34 !important;
    font-weight: 800 !important;
}

/* DATAFRAMES */

[data-testid="stDataFrame"] {
    border: 1px solid #DCE8DE;
    border-radius: 12px;
}

/* DIVIDERS */

hr {
    border-color: #DCE6DE !important;
}

/* CAPTIONS */

.stCaption {
    color: #687B6E !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model(model_path):
    return YOLO(str(model_path))


# ==========================================
# DETECTION FUNCTION
# ==========================================

def detect_apples(model, image, confidence, imgsz=640):

    start_time = time.perf_counter()

    # Pass the PIL image itself. A plain numpy array is read as BGR by
    # Ultralytics, so np.array(image) (which is RGB) swaps red and blue
    # and the model misses most apples.
    results = model.predict(
        source=image,
        conf=confidence,
        imgsz=imgsz,
        verbose=False
    )

    elapsed = time.perf_counter() - start_time

    result = results[0]
    count = len(result.boxes)

    annotated = result.plot()[:, :, ::-1]

    return count, annotated, elapsed, result


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 🍎 ORCHARD AI")
    st.caption("INTELLIGENT FRUIT ANALYTICS")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Model Comparison", "About Project"]
    )

    st.divider()

    st.markdown("### ⚙️ Detection Settings")

    selected_model = st.selectbox(
        "Choose Model",
        list(MODEL_CONFIG.keys()),
        index=list(MODEL_CONFIG.keys()).index(DEFAULT_MODEL)
    )

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.30,
        step=0.05
    )

    st.divider()

    st.caption("DEEP LEARNING PROJECT")
    st.caption("YOLOv8n · PyTorch · MinneApple")


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">Apple Intelligence Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered apple detection and counting in orchard environments.</div>',
    unsafe_allow_html=True
)


# ==========================================
# DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h2>Welcome to Orchard AI 🍃</h2>
        <p>
        Analyze orchard images, detect apples, and automatically
        calculate their count using deep learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">AVAILABLE MODELS</div>
            <div class="metric-value">04</div>
            <div class="metric-label">YOLOv8n experiments</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">TEST IMAGES</div>
            <div class="metric-value">331</div>
            <div class="metric-label">MinneApple dataset</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">BEST TEST COUNTING MAE</div>
            <div class="metric-value">5.955</div>
            <div class="metric-label">Augmented model</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Detection Workspace</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload an orchard image",
        type=["jpg", "jpeg", "png"],
        help="Select an orchard image containing apples."
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown("### Image Preview")
        st.image(image, use_container_width=True)

        if st.button("🚀 Detect and Count Apples"):

            model_config = MODEL_CONFIG[selected_model]
            model_path = model_config["path"]

            if not model_path.exists():
                st.error(f"Model file not found: {model_path}")

            else:

                with st.spinner("Analyzing orchard image..."):

                    model = load_model(model_path)

                    count, annotated, elapsed, result = detect_apples(
                        model, image, confidence, model_config["imgsz"]
                    )

                st.success("Detection completed successfully!")

                st.markdown("### Detection Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Apples Detected", count)

                with col2:
                    st.metric("Inference Time", f"{elapsed:.3f} sec")

                with col3:
                    st.metric("Confidence", f"{confidence:.2f}")

                st.caption(f"Model input size: {model_config['imgsz']}px · {model_config['role']}")

                st.markdown("### Annotated Orchard Image")

                st.image(
                    annotated,
                    caption=f"{selected_model} Model Predictions",
                    use_container_width=True
                )

                if count > 0:

                    detection_data = []

                    for i, box in enumerate(result.boxes):

                        detection_data.append({
                            "Apple": i + 1,
                            "Confidence": round(float(box.conf[0]), 3)
                        })

                    st.markdown("### Individual Detection Details")

                    st.dataframe(
                        pd.DataFrame(detection_data),
                        use_container_width=True,
                        hide_index=True
                    )

                else:
                    st.info(
                        "No apples detected. Try lowering the confidence threshold."
                    )

                if "history" not in st.session_state:
                    st.session_state.history = []

                st.session_state.history.insert(0, {
                    "Image": uploaded_file.name,
                    "Model": selected_model,
                    "Count": count,
                    "Confidence": confidence,
                    "Time (sec)": round(elapsed, 3)
                })

    # DETECTION HISTORY

    if "history" in st.session_state and st.session_state.history:

        st.divider()
        st.markdown("### Recent Detection History")

        st.dataframe(
            pd.DataFrame(st.session_state.history),
            use_container_width=True,
            hide_index=True
        )

        if st.button("Clear Detection History"):
            st.session_state.history = []
            st.rerun()


# ==========================================
# MODEL COMPARISON PAGE
# ==========================================

elif page == "Model Comparison":

    st.markdown("""
    <div class="hero">
        <h2>Compare AI Models</h2>
        <p>
        Run all four trained models on the same orchard image
        and compare their apple-count predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    comparison_file = st.file_uploader(
        "Upload an orchard image for comparison",
        type=["jpg", "jpeg", "png"],
        key="comparison_upload"
    )

    if comparison_file is not None:

        comparison_image = Image.open(comparison_file).convert("RGB")

        st.image(
            comparison_image,
            caption="Image selected for model comparison",
            use_container_width=True
        )

        if st.button("🔍 Compare All Four Models"):

            comparison_results = []

            result_columns = st.columns(4)

            for index, (name, config) in enumerate(MODEL_CONFIG.items()):
                model_path = config["path"]

                if not model_path.exists():
                    st.error(f"Missing model: {name} — {model_path}")
                    continue

                with st.spinner(f"Running {name} model..."):

                    model = load_model(model_path)

                    count, annotated, elapsed, result = detect_apples(
                        model, comparison_image, confidence, config["imgsz"]
                    )

                comparison_results.append({
                    "Model": name,
                    "Predicted Apples": count,
                    "Input Size": config["imgsz"],
                    "Inference Time (sec)": round(elapsed, 3)
                })

                with result_columns[index]:

                    st.markdown(f"### {name}")

                    st.metric("Apples Detected", count)

                    st.image(
                        annotated,
                        use_container_width=True
                    )

            if comparison_results:

                st.divider()
                st.markdown("### Comparison Summary")

                comparison_df = pd.DataFrame(comparison_results)

                st.dataframe(
                    comparison_df,
                    use_container_width=True,
                    hide_index=True
                )

                best_model = comparison_df.loc[
                    comparison_df["Predicted Apples"].idxmax(),
                    "Model"
                ]

                st.info(
                    f"{best_model} produced the highest count on this image. "
                    "The highest count does not necessarily mean the highest accuracy."
                )


# ==========================================
# ABOUT PROJECT PAGE
# ==========================================

elif page == "About Project":

    st.markdown("""
    <div class="hero">
        <h2>About Orchard AI</h2>
        <p>
        A deep learning project for automatic apple detection
        and counting in complex orchard environments.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Project Overview")

    st.write("""
    This project uses YOLOv8n to detect and count apples in orchard images.

    The research investigates how different augmentation strategies
    influence detection performance and counting accuracy.
    """)

    st.divider()

    # TECHNOLOGIES

    st.markdown("### Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown("""
        <div class="tech-card">
            <h3>🔥 PyTorch</h3>
            <p>
            Deep learning framework used to train and develop
            the apple detection models.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with tech2:
        st.markdown("""
        <div class="tech-card">
            <h3>🎯 YOLOv8n</h3>
            <p>
            Lightweight object detection architecture used
            to identify and count apples.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with tech3:
        st.markdown("""
        <div class="tech-card">
            <h3>🌐 Streamlit</h3>
            <p>
            Python framework used to build this interactive
            apple detection application.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # EXPERIMENTAL MODELS

    st.markdown("### Experimental Models")

    st.write("The project compares four YOLOv8n configurations:")

    model1, model2, model3, model4 = st.columns(4)

    with model1:
        st.info("**01 — Baseline · 640px**")

    with model2:
        st.info("**02 — Augmented · 640px**")

    with model3:
        st.info("**03 — Reduced Augmentation · 640px**")

    with model4:
        st.info("**04 — Improved · 960px**")

    st.divider()

    # DATASET

    st.markdown("### Dataset Information")

    st.write("The project uses the MinneApple orchard dataset.")

    data1, data2, data3 = st.columns(3)

    with data1:
        st.metric("Total Images", "1,001")

    with data2:
        st.metric("Apple Annotations", "40,464")

    with data3:
        st.metric("Test Images", "331")

    st.caption(
        "The original dataset contains 670 training images before "
        "the train-validation split."
    )

    st.divider()

    # RESULTS

    st.markdown("### Test Set Results")

    st.success("Augmented 640px achieved the best counting MAE; Improved 960px achieved the best detection metrics.")

    result1, result2, result3 = st.columns(3)

    with result1:
        st.metric("MAE", "5.955")

    with result2:
        st.metric("RMSE", "8.000")

    with result3:
        st.metric("Bias", "+0.474")

    st.caption(
        "Counting results: Augmented 640px, confidence 0.30. Detection results: Improved 960px, test split."
    )

    st.markdown("#### Improved 960px detection metrics")
    det1, det2, det3, det4 = st.columns(4)
    det1.metric("Precision", "79.33%")
    det2.metric("Recall", "68.51%")
    det3.metric("mAP50", "77.23%")
    det4.metric("mAP50-95", "45.00%")

    st.markdown("#### Counting results by model")
    st.dataframe(pd.DataFrame([
        {"Model": "Baseline 640px", "MAE": 6.211, "RMSE": 8.123, "Bias": 1.039},
        {"Model": "Augmented 640px", "MAE": 5.955, "RMSE": 8.000, "Bias": 0.474},
        {"Model": "Reduced Augmentation 640px", "MAE": 6.556, "RMSE": 8.742, "Bias": 2.858},
        {"Model": "Improved 960px", "MAE": 6.613, "RMSE": 8.891, "Bias": -1.767}
    ]), use_container_width=True, hide_index=True)

