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
    #Đọc ảnh
    image = Image.open(uploaded_file).convert("RGB")
    image = np.array(image)

    # Chuyển ảnh màu sang ảnh xám
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Làm mượt ảnh bằng Gaussian Blur
    blur = cv2.GaussianBlur(gray,(5, 5), 0)

    # Điều chỉnh ngưỡng Canny trên Sidebar
    low_threshold = st.sidebar.slider("Ngưỡng dưới Canny",0,255,50)

    high_threshold = st.sidebar.slider("Ngưỡng trên Canny",0,255,150)

    # Phát hiện biên bằng Canny
    edges = cv2.Canny(blur,low_threshold,high_threshold)

    
    col1, col2 = st.columns(2)

    # Hiển thị kết quả xử lý ảnh
    st.subheader("Kết quả xử lý ảnh")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Ảnh gốc")
        st.image(image, use_container_width=True)
        
        st.subheader("Ảnh Grayscale")
        st.image(gray, use_container_width=True)

    with col2:
        st.subheader("Ảnh Gaussian Blur")
        st.image(blur, use_container_width=True)

        st.subheader("Ảnh Canny Edge")
        st.image(edges, use_container_width=True)