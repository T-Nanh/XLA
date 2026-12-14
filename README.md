# Smart Document Scanner — Tesseract 5

## Thành phần
- `app.py`: giao diện Streamlit hiện có, giữ chức năng phát hiện/chỉnh 4 góc, xoay, cải thiện ảnh, nắn phẳng, xuất JPG/PNG/PDF và OCR.
- `corner_warp.py`: phát hiện 4 góc và nắn phối cảnh.
- `enhance.py`: cải thiện chất lượng ảnh.
- `ocr_engine.py`: OCR bằng Tesseract 5 (`vie+eng`), gom kết quả theo dòng và tạo khung chữ.
- `text_export.py`: xuất TXT/DOCX.

## Yêu cầu
- Python 3.12 khuyến nghị.
- Tesseract OCR 5 cài riêng trên Windows.
- Dữ liệu ngôn ngữ `vie` và `eng` phải có trong thư mục `tessdata`.

## Cài đặt trên Windows PowerShell
Từ thư mục dự án:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Nếu Tesseract được cài tại vị trí mặc định:
`C:\Program Files\Tesseract-OCR\tesseract.exe`

Ứng dụng tự tìm đường dẫn này. Nếu cài ở vị trí khác, đặt biến môi trường trước khi chạy:

```powershell
$env:TESSERACT_CMD = "D:\Apps\Tesseract-OCR\tesseract.exe"
```

Kiểm tra Tesseract và ngôn ngữ:

```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --version
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs
```

Danh sách cần có `vie` và `eng`.

## Chạy ứng dụng

```powershell
python -m streamlit run app.py
```

## Ghi chú OCR
- Mặc định dùng `--oem 1 --psm 3`, ngôn ngữ `vie+eng`.
- PSM 3 là lựa chọn tổng quát cho bố cục trang; tài liệu một cột có thể thử PSM 6, bố cục rời rạc có thể thử PSM 11.
- Khung OCR hiện hiển thị các vùng theo dòng do Tesseract trả về. Nội dung nhận diện có thể sửa trong ô văn bản trước khi xuất TXT/DOCX.
- Tesseract không đảm bảo đúng tuyệt đối với công thức, bảng phức tạp, chữ viết tay hoặc trang nhiều cột. Cần dataset có Ground Truth để đo CER/WER và tinh chỉnh sau.
- VietOCR chưa được tích hợp vào ứng dụng chính theo quyết định hiện tại.

## Lưu ý tích hợp
Bộ mã này được dựng từ phiên bản giao diện `app_ocr_progress.py` cùng các module `corner_warp.py`, `enhance.py`, `text_export.py` đã có. Không bao gồm dataset thử nghiệm hoặc dữ liệu mẫu.
