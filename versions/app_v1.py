import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="Smart Document Scanner",
    page_icon="📄",
    layout="wide"
)

st.title("📄 SMART DOCUMENT SCANNER")
st.write("Ứng dụng quét và cải thiện chất lượng tài liệu")

st.sidebar.header("Chức năng xử lý")

uploaded_file = st.file_uploader(
    "Tải ảnh tài liệu lên",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    image = np.array(image)

    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Ảnh gốc")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Ảnh kết quả")
        st.write("Kết quả xử lý sẽ hiển thị tại đây.")