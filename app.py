import streamlit as st
import io
import zipfile
import base64
from PIL import Image

import typography_mosaic as tm
import text_utils

st.set_page_config(page_title="Typography Mosaic Generator", layout="wide")

st.title("Typography Mosaic Generator")
st.markdown(
    """
Turn images into typographic art.
Upload documents (`.txt`, `.docx`, `.html`, `.tex`) to extract keywords, and they will form the image density.
"""
)

# A visible block (not code comments) for usage guidance
st.info(
    "**Best results:** use **high-contrast** images, especially portraits with **light backgrounds** where the subject fills most of the frame."
)

# -------------------------
# Session state (persist results after downloads / reruns)
# -------------------------
if "result" not in st.session_state:
    st.session_state["result"] = None
if "last_image_id" not in st.session_state:
    st.session_state["last_image_id"] = None

# =========================
# Sidebar configuration
# =========================
st.sidebar.header("Configuration")

with st.sidebar.expander("Canvas & Resolution", expanded=True):
    canvas_max_side = st.slider("Max Dimension (px)", 800, 4000, 1200, 100)
    output_scale = st.slider("PDF Scale (pts/px)", 0.1, 2.0, 0.5)
    orientation_label = st.selectbox(
        "Orientation Handling",
        ["As Viewed (respect EXIF)", "Raw Pixels (ignore EXIF)"],
        index=0,
        help="If your result looks mirrored/rotated unexpectedly, try 'Raw Pixels'.",
    )
    invert_luminance = st.checkbox(
        "Invert Brightness (fix black/white inversion)",
        value=False,
        help="Turn on if the mosaic looks like a negative (light/dark swapped).",
    )

orientation_mode = "as_viewed" if orientation_label.startswith("As Viewed") else "raw_pixels"

with st.sidebar.expander("Typography Density", expanded=True):
    min_font_size = st.slider("Min Font Size", 3, 20, 5)
    max_font_size = st.slider("Max Font Size", 10, 100, 15)
    target_coverage = st.slider("Max Ink Coverage", 0.1, 1.0, 0.3, help="Higher = darker image")
    tone_gamma = st.slider("Contrast (Gamma)", 0.1, 2.0, 0.5, help="Controls how quickly density drops off")

with st.sidebar.expander("Text Extraction", expanded=True):
    top_k_words = st.number_input("Max words per source", 10, 2000, 200)
    min_word_len = st.number_input("Min word length", 1, 10, 3)

# Always build config from current sidebar values
config = tm.MosaicConfig(
    canvas_max_side=canvas_max_side,
    pdf_points_per_pixel=output_scale,
    orientation_mode=orientation_mode,
    invert_luminance=invert_luminance,
    min_font_size=min_font_size,
    max_font_size=max_font_size,
    target_coverage_gamma=tone_gamma,
    target_coverage_max=target_coverage,
)

# =========================
# Main inputs
# =========================
col_img, col_text = st.columns([1, 2])

uploaded_image = None
raw_image = None

with col_img:
    st.subheader("Image Source")
    uploaded_image = st.file_uploader("Upload Target Image", type=["jpg", "jpeg", "png"])

    if uploaded_image:
        # If the user uploads a NEW image, clear old results.
        current_image_id = (uploaded_image.name, getattr(uploaded_image, "size", None))
        if st.session_state["last_image_id"] != current_image_id:
            st.session_state["last_image_id"] = current_image_id
            st.session_state["result"] = None

        raw_image = Image.open(uploaded_image)
        # Show the same preprocessed image we use for generation (orientation + resize)
        preview_image = tm.preprocess_image(raw_image, config)
        st.image(preview_image, caption="Input (as used for generation)", use_container_width=True)

with col_text:
    st.subheader("Text Sources")
    st.info("Upload documents to extract words. Files are processed locally.")

    t_col1, t_col2 = st.columns(2)
    with t_col1:
        st.markdown("**Channel A (Normal)**")
        files_norm = st.file_uploader(
            "Upload docs", type=["txt", "docx", "html", "tex"], accept_multiple_files=True, key="norm"
        )
    with t_col2:
        st.markdown("**Channel B (Italic)**")
        files_ital = st.file_uploader(
            "Upload docs", type=["txt", "docx", "html", "tex"], accept_multiple_files=True, key="ital"
        )

# =========================
# Generate
# =========================
start_btn = st.button("Generate Mosaic", type="primary", disabled=(raw_image is None))

if start_btn and raw_image is not None:
    status = st.status("Processing...", expanded=True)
    progress_bar = status.empty()

    def update_progress(p: float, msg: str) -> None:
        progress_bar.progress(max(0.0, min(1.0, p)), text=msg)

    # --- Step 1: Text processing ---
    status.write("Extracting keywords...")
    words_norm = (
        text_utils.get_combined_word_list(files_norm, min_word_len, top_k_words) if files_norm else ["typography", "design", "art"]
    )
    words_ital = text_utils.get_combined_word_list(files_ital, min_word_len, top_k_words) if files_ital else []

    combined_list = [tm.TextItem(text=w, is_italic=False) for w in words_norm] + [
        tm.TextItem(text=w, is_italic=True) for w in words_ital
    ]
    if not combined_list:
        combined_list = [tm.TextItem("love", False)]

    # --- Step 2: Generate mosaic placements ---
    status.write("Generating mosaic...")
    result = tm.generate_mosaic(raw_image, config, text_list=combined_list, progress_callback=update_progress)

    placements = result["placements"]
    dims = result["dimensions"]
    input_image = result["input_image"]

    # --- Step 3: Build PDF + layers ZIP (once), then persist in session_state ---
    status.write("Building PDF...")
    pdf_buffer = io.BytesIO()
    tm.save_pdf(placements, dims[0], dims[1], pdf_buffer, config)  # reportlab supports file-like
    pdf_data = pdf_buffer.getvalue()

    status.write("Decomposing layers...")
    layers = tm.decompose_layers(placements)
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w") as zf:
        zf.writestr("full_image.pdf", pdf_data)
        for i, layer in enumerate(layers):
            l_buf = io.BytesIO()
            tm.save_pdf(layer, dims[0], dims[1], l_buf, config)
            zf.writestr(f"layer_{i:02d}.pdf", l_buf.getvalue())

    st.session_state["result"] = {
        "input_image": input_image,
        "pdf_data": pdf_data,
        "layers_zip": zip_buffer.getvalue(),
        "dims": dims,
        "num_layers": len(layers),
    }

    status.update(label="Done", state="complete", expanded=False)

# =========================
# Result display (persist across reruns)
# =========================
if st.session_state["result"] is not None:
    r = st.session_state["result"]
    pdf_data = r["pdf_data"]
    dims = r["dims"]

    st.divider()
    st.subheader("Result Preview")

    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.markdown("**Input**")
        st.image(r["input_image"], use_container_width=True)

    with res_col2:
        st.markdown("**Generated PDF**")
        base64_pdf = base64.b64encode(pdf_data).decode("utf-8")
        ratio_pct = (dims[1] / max(1, dims[0])) * 100.0
        # Responsive embed: height follows width, matching the input image aspect ratio.
        pdf_display = f"""
<div style="position: relative; width: 100%; padding-top: {ratio_pct:.4f}%; overflow: hidden;">
  <iframe
    src="data:application/pdf;base64,{base64_pdf}#toolbar=0&navpanes=0&scrollbar=0&view=FitH"
    style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; border: none;"
    type="application/pdf"
  ></iframe>
</div>
"""
        st.markdown(pdf_display, unsafe_allow_html=True)

    col_dl1, col_dl2 = st.columns(2)
    col_dl1.download_button(
        "Download PDF",
        data=pdf_data,
        file_name="typography.pdf",
        mime="application/pdf",
        key="dl_pdf",
    )
    col_dl2.download_button(
        f"Download Layers ZIP ({r['num_layers']} layers)",
        data=r["layers_zip"],
        file_name="typography_layers.zip",
        mime="application/zip",
        key="dl_zip",
    )
