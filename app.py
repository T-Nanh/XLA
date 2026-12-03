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

    # Phân ngưỡng Otsu
    _, paper_mask = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Làm sạch vùng giấy
    kernel_paper = np.ones((5, 5), np.uint8)

    paper_mask = cv2.morphologyEx(
        paper_mask,
        cv2.MORPH_CLOSE,
        kernel_paper,
        iterations=2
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

    
    # Tìm đường bao từ ảnh Otsu
    contours, _ = cv2.findContours(
        paper_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Sắp xếp theo diện tích giảm dần
    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    document_contour = None

    # Tìm vùng giấy lớn nhất
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < image.shape[0] * image.shape[1] * 0.1:
            continue
        # Tạo đường bao lồi
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        # Thử nhiều mức xấp xỉ
        for ratio in [0.01, 0.015, 0.02, 0.03, 0.04]:
            approx = cv2.approxPolyDP(hull,ratio * perimeter,True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                document_contour = approx
                break
        if document_contour is not None:
            break
    # Làm phẳng tài liệu bằng Perspective Transform
    scanned_image = None
    if document_contour is not None:
        points = document_contour.reshape(4, 2).astype("float32")
        # Sắp xếp 4 góc: trên trái, trên phải,
        # # dưới phải, dưới trái
        rect = np.zeros((4, 2), dtype="float32")
        s = points.sum(axis=1)
        diff = np.diff(points, axis=1)
        rect[0] = points[np.argmin(s)]
        rect[2] = points[np.argmax(s)]
        rect[1] = points[np.argmin(diff)]
        rect[3] = points[np.argmax(diff)]
        tl, tr, br, bl = rect
        
        # Tính chiều rộng và chiều cao tài liệu
        width_a = np.linalg.norm(br - bl)
        width_b = np.linalg.norm(tr - tl)
        height_a = np.linalg.norm(tr - br)
        height_b = np.linalg.norm(tl - bl)
        max_width = int(max(width_a, width_b))
        max_height = int(max(height_a, height_b))
        
        # Tọa độ ảnh đầu ra
        destination = np.array([
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1]
        ], dtype="float32")
        # Biến đổi phối cảnh
        matrix = cv2.getPerspectiveTransform(rect, destination)
        scanned_image = cv2.warpPerspective(image,matrix,(max_width, max_height))

    # 8. CẢI THIỆN CHẤT LƯỢNG ẢNH
    # Chuyển ảnh quét sang ảnh xám
    scanned_gray = cv2.cvtColor(scanned_image,cv2.COLOR_RGB2GRAY)
    
    # Cân bằng độ tương phản bằng CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8, 8))
    enhanced_image = clahe.apply(scanned_gray)

    # Nhị phân hóa ảnh bằng Adaptive Threshold
    adaptive = cv2.adaptiveThreshold(
        enhanced_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10
    )

    # Tạo bản sao ảnh gốc để vẽ kết quả
    detected_image = image.copy()
    scanned_image = None

    # Nếu tìm thấy tờ giấy
    if document_contour is not None:
        # Vẽ đường bao tờ giấy
        cv2.polylines(detected_image,[document_contour],True,(0, 255, 0),5)

        # Lấy tọa độ 4 góc
        corners = document_contour.reshape(4, 2)
        
        # ==============================
        # 6. CHỈNH PHỐI CẢNH (PERSPECTIVE TRANSFORM)
        # ==============================

        # Chuyển 4 góc về dạng float32
        pts = corners.astype("float32")

        # Sắp xếp 4 góc theo thứ tự:
        # Trên trái, trên phải, dưới phải, dưới trái
        rect = np.zeros((4, 2), dtype="float32")

        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).reshape(-1)

        rect[0] = pts[np.argmin(s)]
        rect[1] = pts[np.argmin(diff)]
        rect[2] = pts[np.argmax(s)]
        rect[3] = pts[np.argmax(diff)]

        # Tính chiều rộng ảnh mới
        widthA = np.linalg.norm(rect[2] - rect[3])
        widthB = np.linalg.norm(rect[1] - rect[0])
        maxWidth = int(max(widthA, widthB))

        # Tính chiều cao ảnh mới
        heightA = np.linalg.norm(rect[1] - rect[2])
        heightB = np.linalg.norm(rect[0] - rect[3])
        maxHeight = int(max(heightA, heightB))

        # Tọa độ 4 góc của ảnh sau biến đổi
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]
        ], dtype="float32")

        # Tính ma trận biến đổi phối cảnh
        matrix = cv2.getPerspectiveTransform(rect, dst)

        # Tạo ảnh tài liệu phẳng
        scanned_image = cv2.warpPerspective(
            image,
            matrix,
            (maxWidth, maxHeight)
        )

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
        if scanned_image is not None:
            st.subheader("📄 Tài liệu sau khi quét và làm phẳng")
            st.image(
                scanned_image,
                caption="Toàn bộ tài liệu sau Perspective Transform",
                use_container_width=True
            )
            # Nút tải ảnh
            success, encoded_image = cv2.imencode(
                ".jpg",
                cv2.cvtColor(scanned_image, cv2.COLOR_RGB2BGR)
            )
            if success:
                st.download_button(
                    "📥 Tải ảnh tài liệu",
                    data=encoded_image.tobytes(),
                    file_name="scanned_document.jpg",
                    mime="image/jpeg"
                )
        st.image(
            detected_image,
            caption="Đường bao tài liệu và 4 góc phát hiện được",
            use_container_width=True)
    else:
        st.warning("Chưa phát hiện được tài liệu có đường bao 4 góc phù hợp.")

    # 7. HIỂN THỊ ẢNH SAU KHI QUÉT
    st.subheader("Ảnh tài liệu sau khi chỉnh phối cảnh")
    if scanned_image is not None:
        st.success("Đã chỉnh phối cảnh thành công!")
        st.subheader("Ảnh sau khi cải thiện độ tương phản")
        st.image(
            enhanced_image,
            caption="Ảnh Grayscale + CLAHE",
            use_container_width=True
        )
        st.subheader("Ảnh sau nhị phân hóa")
        st.image(adaptive, caption="Adaptive Threshold",use_container_width=True)

        st.image(
            scanned_image,
            caption="Tài liệu sau khi quét phẳng",
            use_container_width=True
        )