import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import pandas as pd
from collections import Counter
import tempfile
import os

# ---------------------------------------------------
# CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Object Counter",
    page_icon="📦",
    layout="wide"
)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------

st.title("📦 AI Object Counter")
st.caption("Conta automaticamente gli oggetti nelle immagini")

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.header("⚙️ Configurazione")

confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.4,
    step=0.05
)

show_labels = st.sidebar.checkbox(
    "Mostra etichette",
    value=True
)

show_boxes = st.sidebar.checkbox(
    "Mostra bounding box",
    value=True
)

# ---------------------------------------------------
# IMAGE INPUT
# ---------------------------------------------------

tab1, tab2 = st.tabs(["📷 Camera", "📁 Upload"])

uploaded_file = None

with tab1:
    uploaded_file = st.camera_input("Scatta una foto")

with tab2:
    upload = st.file_uploader(
        "Carica immagine",
        type=["jpg", "jpeg", "png"]
    )

    if upload:
        uploaded_file = upload

# ---------------------------------------------------
# PROCESS IMAGE
# ---------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)

    st.subheader("🖼️ Immagine Originale")
    st.image(image, use_container_width=True)

    # ---------------------------------------------------
    # YOLO INFERENCE
    # ---------------------------------------------------

    with st.spinner("Analisi immagine in corso..."):

        results = model.predict(
            source=img_array,
            conf=confidence,
            verbose=False
        )

    result = results[0]

    # ---------------------------------------------------
    # EXTRACT DETECTIONS
    # ---------------------------------------------------

    class_names = model.names

    detections = []

    if result.boxes is not None:

        boxes = result.boxes

        for box in boxes:

            cls_id = int(box.cls[0])
            conf_score = float(box.conf[0])

            label = class_names[cls_id]

            detections.append({
                "Classe": label,
                "Confidence": round(conf_score, 2)
            })

    # ---------------------------------------------------
    # COUNT OBJECTS
    # ---------------------------------------------------

    total_objects = len(detections)

    class_counter = Counter(
        [d["Classe"] for d in detections]
    )

    # ---------------------------------------------------
    # DISPLAY METRICS
    # ---------------------------------------------------

    st.subheader("📊 Risultati")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Oggetti Totali",
            total_objects
        )

    with col2:
        st.metric(
            "Classi Distinte",
            len(class_counter)
        )

    # ---------------------------------------------------
    # COUNTS TABLE
    # ---------------------------------------------------

    if class_counter:

        count_df = pd.DataFrame({
            "Classe": list(class_counter.keys()),
            "Conteggio": list(class_counter.values())
        })

        st.subheader("📋 Conteggio per Classe")
        st.dataframe(
            count_df,
            use_container_width=True
        )

    # ---------------------------------------------------
    # ANNOTATED IMAGE
    # ---------------------------------------------------

    st.subheader("🎯 Immagine Annotata")

    annotated = result.plot(
        labels=show_labels,
        boxes=show_boxes
    )

    st.image(
        annotated,
        use_container_width=True
    )

    # ---------------------------------------------------
    # DETECTIONS TABLE
    # ---------------------------------------------------

    if detections:

        st.subheader("🔍 Detection Details")

        det_df = pd.DataFrame(detections)

        st.dataframe(
            det_df,
            use_container_width=True
        )

    # ---------------------------------------------------
    # DOWNLOAD IMAGE
    # ---------------------------------------------------

    st.subheader("⬇️ Download")

    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".jpg"
    )

    annotated_pil = Image.fromarray(annotated)
    annotated_pil.save(temp_file.name)

    with open(temp_file.name, "rb") as file:

        st.download_button(
            label="Scarica Immagine Annotata",
            data=file,
            file_name="annotated_image.jpg",
            mime="image/jpeg"
        )

    os.unlink(temp_file.name)

# ---------------------------------------------------
# EMPTY STATE
# ---------------------------------------------------

else:

    st.info(
        "📷 Scatta una foto oppure carica un'immagine per iniziare."
    )
