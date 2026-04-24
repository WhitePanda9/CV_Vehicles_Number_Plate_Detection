import streamlit as st
import cv2
import numpy as np
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing import load_image, to_gray
from src.segmentation import threshold_segmentation, edge_detection, contour_detection
from src.corner_detection import harris_corners
from src.ocr import read_text, inspect_models, repair_models, model_download_info

st.title("🚗 ALPR System")

uploaded_file = st.file_uploader("Upload Image")

option = st.selectbox(
    "Select Method",
    ["Threshold", "Edge", "Contour", "Harris", "OCR"]
)

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    st.image(img_rgb, caption="Original")

    gray = to_gray(img_rgb)

    if option == "Threshold":
        output = threshold_segmentation(gray)
        st.image(output)

    elif option == "Edge":
        output = edge_detection(gray)
        st.image(output)

    elif option == "Contour":
        output, _ = contour_detection(img_rgb, edge_detection(gray))
        st.image(output)

    elif option == "Harris":
        output = harris_corners(gray, img_rgb)
        st.image(output)

    elif option == "OCR":
        model_status = inspect_models()
        if not model_status["ready"]:
            st.warning(
                "OCR models are missing/corrupt. "
                "Repair model files before loading OCR to avoid long startup hangs."
            )
            st.write(f"Model directory: `{model_status['model_dir']}`")
            if model_status["missing"]:
                st.write("Missing:", ", ".join(model_status["missing"]))
            if model_status["corrupt"]:
                st.write("Corrupt:", ", ".join(model_status["corrupt"]))

            if st.button("Repair OCR model cache"):
                repair_result = repair_models()
                if repair_result["removed"]:
                    st.success(f"Removed: {', '.join(repair_result['removed'])}")
                else:
                    st.info("No corrupt temp files found to remove.")
                if repair_result["locked"]:
                    st.warning(
                        "These files are locked by another process: "
                        f"{', '.join(repair_result['locked'])}. "
                        "Stop any running Streamlit app and repair again."
                    )
            st.info(
                "Now rerun OCR. EasyOCR will redownload clean model files "
                "(set EASYOCR_DOWNLOAD_ENABLED=1)."
            )
            st.write("Required model files:")
            for item in model_download_info():
                st.write(f"- {item['filename']}: {item['url']}")
            st.stop()

        try:
            with st.spinner("Loading OCR model (first run may download files)..."):
                text = read_text(img_rgb)
            st.write("Detected:", text)
        except Exception as e:
            st.error(f"OCR initialization failed: {e}")
            if "WinError 10013" in str(e):
                st.warning(
                    "Network access for Python appears blocked (WinError 10013). "
                    "Allow python/streamlit in firewall or manually download model files."
                )
                st.write("Manual download targets:")
                for item in model_download_info():
                    st.write(
                        f"- Save `{item['filename']}` in `{inspect_models()['model_dir']}` from: {item['url']}"
                    )
            st.info(
                "If model download is blocked, set EASYOCR_DOWNLOAD_ENABLED=0 and "
                "place EasyOCR model files under EASYOCR_MODEL_DIR (default: .easyocr_models)."
            )
