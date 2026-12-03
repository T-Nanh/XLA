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

    # Phân ngưỡng Otsu để tách vùng giấy
    _, paper_mask = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Làm sạch vùng giấy
    kernel_paper = np.ones((5, 5), np.uint8)

    paper_mask = cv2.morphologyEx(
        paper_mask,
        cv2.MORPH_CLOSE,
        kernel_paper,
        iterations=1
    )

    paper_mask = cv2.morphologyEx(paper_mask, cv2.MORPH_CLOSE,kernel_paper, iterations=1)

    # Làm mượt ảnh bằng Gaussian Blur
    blur = cv2.GaussianBlur(gray,(5, 5), 0)

    # Điều chỉnh ngưỡng Canny trên Sidebar
    low_threshold = st.sidebar.slider("Ngưỡng dưới Canny",0,255,50)

    high_threshold = st.sidebar.slider("Ngưỡng trên Canny",0,255,150)

    # Phát hiện biên bằng Canny
    edges = cv2.Canny(blur,low_threshold,high_threshold)

    # Nối các đường biên bị đứt bằng Morphological Closing
    kernel = np.ones((3, 3), np.uint8)
    closed_edges = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,kernel,iterations=1)

    # Tìm các đường bao trong ảnh Canny# Tìm đường bao từ ảnh phân ngưỡng Otsu
    contours, hierarchy = cv2.findContours(
        paper_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Sắp xếp Contour theo diện tích giảm dần
    contours = sorted(contours, key=cv2.contourArea,reverse=True)

    # Tìm Contour có hình dạng tứ giác
    document_contour = None

    image_area = image.shape[0] * image.shape[1]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image_area * 0.05:
            continue
        perimeter = cv2.arcLength(contour, True)
        for ratio in [0.02, 0.03, 0.04, 0.05]:
            epsilon = ratio * perimeter
            approx = cv2.approxPolyDP(
                contour,
                epsilon,
                True
            )

            # Kiểm tra đa giác có 4 đỉnh
            if len(approx) == 4:
                # Kiểm tra tứ giác lồi
                if cv2.isContourConvex(approx):
                    document_contour = approx
                    break
        if document_contour is not None:
            break
    
    # Tạo bản sao ảnh gốc để vẽ kết quả
    detected_image = image.copy()

    # Nếu tìm thấy tờ giấy
    if document_contour is not None:
        # Vẽ đường bao tờ giấy
        cv2.polylines(detected_image,[document_contour],True,(0, 255, 0),5)

        # Lấy tọa độ 4 góc
        corners = document_contour.reshape(4, 2)

        # Đánh dấu từng góc
        for point in corners:
            x, y = point
            cv2.circle(
                detected_image,(int(x), int(y)),10,(255, 0, 0),-1)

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

        st.subheader("Ảnh sau Morphological Closing")
        st.image(closed_edges, use_container_width=True)

        st.subheader("Ảnh phân ngưỡng Otsu")
        st.image(paper_mask,caption="Phân tách vùng giấy và nền",use_container_width=True)
    
    # ==============================
    # 5. HIỂN THỊ KẾT QUẢ V3
    # ==============================
    st.subheader("Phát hiện 4 góc tài liệu")
    if document_contour is not None:
        st.success("Đã phát hiện được tài liệu!")
        st.image(
            detected_image,
            caption="Đường bao tài liệu và 4 góc phát hiện được",
            use_container_width=True)
    else:
        st.warning("Chưa phát hiện được tài liệu có đường bao 4 góc phù hợp.")