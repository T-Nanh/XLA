# Smart Document Scanner

Quét tài liệu từ ảnh chụp: tìm và chỉnh 4 góc (một hoặc nhiều tờ trong ảnh), nắn phẳng, làm sạch kiểu bản scan,
đọc chữ bằng Tesseract 5, (tùy chọn) nhờ Gemini soát lỗi sau khi đã duyệt. Chạy được cả thư mục ảnh và tự chấm
tỉ lệ tách tờ đúng.

## Thành phần

| Tệp | Vai trò |
|---|---|
| `app.py` | Giao diện Streamlit: chế độ **Một ảnh** (chỉnh 4 góc, xoay, cải thiện ảnh, xuất JPG/PNG/PDF, đọc chữ) và **Hàng loạt** (nhiều ảnh / cả thư mục, Excel + ZIP, tỉ lệ đúng). |
| `tim_goc_giay.py` | Tìm 4 góc tờ giấy (một hoặc nhiều tờ, kể cả tờ bị đè) và nắn phẳng phối cảnh. |
| `cai_thien_anh.py` | Làm sạch ảnh: kiểu scan, khử bóng, khử nhiễu, tăng nét, CLAHE, nhị phân. |
| `nan_dong_chu.py` | Xoay đúng chiều chữ và nắn thẳng dòng chữ (giấy cong, nghiêng). |
| `doc_chu_tesseract.py` | Đọc chữ bằng Tesseract 5 (`vie+eng`), gom theo dòng, tự phóng to ảnh nhỏ, vẽ khung chữ. |
| `doc_chu_gemini.py` | Gọi Gemini: soát lỗi văn bản Tesseract theo ảnh (tùy chọn), đọc chữ để đánh giá. |
| `xuat_van_ban.py` | Xuất văn bản ra TXT / Word. |
| `hang_loat.py` | Xử lý hàng loạt, chấm tỉ lệ đúng theo đáp án, xuất Excel / ZIP / tệp đáp án. Chạy được từ dòng lệnh. |
| `dap_an_goc.json` | Đáp án 4 góc của 3 bộ ảnh mẫu (313 ảnh), dùng để chấm tỉ lệ đúng. Đặt cùng thư mục với `hang_loat.py`. |
| `danh_gia_ocr.py` | Đánh giá chất lượng đọc chữ của cả thư mục (CER/WER), xuất Excel. |
| `doi_chieu.py` | So từng dòng Gemini ↔ Tesseract để đánh dấu chỗ nghi ngờ (dùng trong app và `danh_gia_ocr.py`). |
| `luu_tru.py` | Lưu kết quả vào thư mục cố định, tạo PDF có kiểm tra, ghi nhật ký lỗi. |
| `kiem_thu_anh_sang.py` | Kiểm thử theo điều kiện ánh sáng (ảnh giả lập hoặc ảnh thật), xuất bảng kết quả. |
| `kiem_thu_tong_hop.py` | Kiểm thử hàng trăm ảnh giả lập: trộn 8 nền, 8 cách đặt giấy, 6 nội dung, 6 kiểu ánh sáng và 12 tình huống khó (giấy cong, tay che, vở kẻ, hóa đơn...). |
| `test_app.py` | Kiểm thử tự động (pytest) cho xử lý ảnh, lưu trữ, PDF và giao diện. |
| `.streamlit/config.toml` | Màu giao diện (xanh), ẩn nút Deploy. Phải nằm cạnh `app.py` và chạy lệnh từ thư mục dự án. |

## Yêu cầu
- Python 3.12 khuyến nghị.
- Tesseract OCR 5 cài riêng, có dữ liệu ngôn ngữ `vie` và `eng` trong `tessdata`.
- (Tùy chọn) Gemini API key để dùng VLM.

## Cài đặt (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Tesseract ở vị trí mặc định `C:\Program Files\Tesseract-OCR\tesseract.exe` sẽ tự được tìm thấy.
Nếu cài nơi khác:

```powershell
$env:TESSERACT_CMD = "D:\Apps\Tesseract-OCR\tesseract.exe"
```

Kiểm tra (danh sách phải có `vie` và `eng`):

```powershell
& "C:\Program Files\Tesseract-OCR\tesseract.exe" --list-langs
```

## Gemini VLM (tùy chọn)

```powershell
$env:GEMINI_API_KEY = "khóa-của-bạn"
$env:VLM_MODEL = "gemini-2.5-flash"   # tùy chọn; kiểm tra tên model hiện hành trong tài liệu của Google
```

Lưu ý:
- **Ảnh được gửi lên máy chủ của Google** khi dùng VLM. Không dùng cho tài liệu nhạy cảm.
- Không ghi API key vào mã nguồn hoặc đẩy lên GitHub.
- VLM không trả về khung chữ hay độ tin cậy, và có thể tự sửa/bịa chữ. Hãy đối chiếu bằng CER/WER.

## Đọc chữ: Tesseract, rồi (tùy chọn) Gemini soát lỗi

Bấm sang tab **Quét văn bản** là app đọc ngay bằng **Tesseract** (offline, có khung từng dòng), không có lựa
chọn công cụ nào khác. Bạn duyệt và sửa tay trong ô văn bản như bình thường.

Sau khi duyệt xong, nếu muốn, mở **"✨ Soát lỗi bằng Gemini"** và bấm **Nhờ Gemini soát lỗi**: Gemini nhìn ảnh và soát
từng dòng **trong ô văn bản hiện tại** (đã gồm các chỗ bạn sửa tay), sửa sai dấu/sai ký tự, bỏ dòng rác, thêm dòng bị sót.
App hiện khung đỏ ở các dòng được đề nghị sửa (khi số dòng còn khớp với Tesseract), bảng "Đang có | Gemini sửa thành"
(chữ khác nhau tô đỏ) và bảng chọn: tick **Nhận** cho từng chỗ, sửa tiếp chữ được, rồi **Áp dụng** vào ô văn bản.

Không bấm thì không có ảnh nào gửi lên Google. Gemini vẫn có thể đoán sai, nên phải duyệt trước khi nhận.
Có ở cả chế độ "Toàn bộ ảnh" và "Khoanh một vùng".

## Chạy ứng dụng

```powershell
python -m streamlit run app.py
```

Ảnh nhận được: JPG, PNG, WebP, HEIC (iPhone), BMP, TIFF; tối đa 20 MB mỗi ảnh.

## Nơi lưu tài liệu đã quét

App tự lưu kết quả vào thư mục `tai_lieu_da_quet` cạnh mã nguồn, không cần bấm gì:

```
tai_lieu_da_quet/
  2026-12-22/
    IMG_0123_a1b2c3d4/          mỗi ảnh gốc một thư mục
      scan.jpg  scan.pdf        ảnh có nhiều tờ thì là to_1.jpg, to_1.pdf...
      van_ban.txt               sau khi mở tab Quét văn bản
  hang_loat_20261222_101500/    mỗi lần chạy hàng loạt một thư mục
  nhat_ky_loi.log
```

- Chỉnh góc, xoay hay đổi thiết lập thì bản đã lưu của ảnh đó được ghi đè, nên thư mục luôn chứa bản mới nhất.
- Ảnh có nhiều tờ: tờ nào được mở xem thì được lưu; "Tạo PDF nhiều trang" lưu thêm `tat_ca_tai_lieu.pdf`.
- Đổi chỗ lưu (đặt trước khi chạy app): `$env:THU_MUC_LUU = "D:\TaiLieuQuet"`
- Tắt tự lưu: ⚙️ Cài đặt nâng cao (hoặc ⚙️ Tùy chọn ở chế độ Hàng loạt) → "Tự lưu kết quả vào thư mục cố định".
- App không tự xóa bản cũ. Tài liệu nhạy cảm thì tự xóa sau khi dùng hoặc tắt tự lưu.

## Ra ảnh giống bản scan

Sau khi nắn 4 góc, app làm thêm hai bước (tab **Cải thiện ảnh**):
- **Nắn thẳng dòng chữ** (bật sẵn, `nan_dong_chu.py`): dò các dòng chữ, xoay theo độ nghiêng trung vị của chúng, rồi khớp một
  mặt cong mượt cho cả trang và kéo phẳng để dòng chữ nằm ngang (giấy cong, gợn, tờ bị đè còn nghiêng). Trang có quá ít dòng
  chữ hoặc khớp kém thì giữ nguyên. Dòng chú thích dưới ảnh kết quả cho biết đã xoay/nắn gì.
- Chế độ **Scan (nền trắng, chữ đen)** (mặc định, `anh_kieu_scan` trong `cai_thien_anh.py`): chia ảnh cho nền giấy ước lượng để khử
  bóng và ám màu, kéo nền về trắng, chữ về đen, làm trắng nền bàn còn lọt vào khung ở mép. "Độ đậm chữ" chỉnh độ đậm.
  Vùng tối ở mép mà có chữ được coi là giấy trong bóng đổ và luôn được giữ lại.
- **Độ sáng, Tương phản, Độ nét**: thanh trượt trong cùng tab. Tương phản không dùng cho chế độ Đen trắng (ảnh chỉ có 2 mức).

## Ảnh có nhiều tài liệu

Khi tải ảnh lên, app tự tìm các tờ giấy trong ảnh (`phat_hien_nhieu_tai_lieu` trong `tim_goc_giay.py`).
Nếu có từ 2 tờ trở lên, phía trên vùng làm việc hiện ảnh tổng quan đã đánh số và bộ chọn tài liệu:
- Chọn một tờ thì trình chỉnh 4 góc, xoay, cải thiện ảnh, OCR đều làm trên tờ đó. Mỗi tờ giữ góc và hướng xoay riêng;
  thiết lập cải thiện ảnh dùng chung. "Toàn ảnh (1 tài liệu)" quay về cách xử lý cũ.
- Tab **Quét tài liệu**: "Tạo PDF nhiều trang" xuất mỗi tờ một trang.
- Tab **Quét văn bản**: "Đọc tất cả tài liệu" đọc từng tờ đứng riêng bằng Tesseract, ghép thành một văn bản có
  tiêu đề từng tờ, tải được TXT/Word.
- Tắt bằng "Tự động tìm nhiều tài liệu trong một ảnh" trong Cài đặt nâng cao.

- **Tờ chồng lên nhau** (tờ trên và tờ bị đè) chỉ được nắn phẳng như bản scan, **không đọc chữ**. Chỉ tờ đứng riêng
  mới đọc chữ; "Đọc tất cả" tự bỏ qua tờ chồng nhau.
- Tờ bị đè: khung đầy đủ được dựng lại từ phần nhìn thấy; phần bị che và phần nằm ngoài ảnh được tô trắng
  (tắt bằng "Tô trắng phần tờ bị tờ khác che" trong Cài đặt nâng cao).

Cách tìm:
1. Tờ nằm trên: gom đoạn thẳng dài (LSD) thành đường, ghép bộ 4 đường thành tứ giác, giữ tứ giác mà mép thật
   (gradient đủ mạnh và vuông góc với cạnh, nên vân đá/vân gỗ không được tính) bám phần lớn chu vi, phía trong mỗi
   cạnh là giấy và bên trong gần như toàn giấy; bỏ tứ giác trùng hoặc nằm gọn trong tờ khác.
2. Tờ bị đè: phần giấy còn lại sát cạnh một tờ đã tìm thấy, gần như toàn màu trắng giấy (loại bìa vở, bao bì), được
   dựng khung theo hướng các mép thật còn thấy; phía bị che hoặc bị cắt khỏi ảnh lấy theo điểm xa nhất nhìn thấy.

Giới hạn: nhiều tờ trắng chồng sát nhau (từ 3 tờ, nằm lẫn nhau), mép tờ chỉ là vệt bóng mờ hoặc giấy cong thì thường
không tách được; khi đó app quay về chế độ một tài liệu để chỉnh tay. Phần bị che không thể khôi phục. Muốn đọc chữ
thì chụp các tờ cách nhau một chút, đủ 4 góc trong khung, trên nền tối ít vân.

## Chạy hàng loạt (nhiều ảnh / cả thư mục)

Trên web: chọn **Hàng loạt (nhiều ảnh / thư mục)** ở đầu trang, chọn thư mục (hoặc nhiều ảnh), bấm **Chạy**.
App tách từng tờ, nắn phẳng, xoay đúng chiều chữ, làm sạch theo kiểu đã chọn, rồi hiện bảng
ảnh gốc (có khung đánh số các tờ) | ảnh kết quả. Tải về:

- **Excel**: cột Ảnh gốc, cột Ảnh kết quả (các tờ ghép ngang), số tờ, ghi chú (tờ bị che, tờ chồng nhau,
  ảnh không tự tìm thấy tờ nào cần kiểm tra).
- **ZIP**: mỗi ảnh một thư mục gồm `anh_goc_khung.jpg` và `to_1.jpg`, `to_2.jpg`... đủ độ phân giải, kèm file Excel.

### Tỉ lệ đúng

Sau khi chạy, đầu phần kết quả hiện **tỉ lệ đúng** (số to, thanh màu, chia theo bộ ảnh); Excel có cột Đánh giá,
IoU thấp nhất, Số tờ (app / đáp án), Lý do và trang `TongKet`.

- **Ảnh có trong đáp án** (`dap_an_goc.json`, nhận ra theo nội dung tệp nên đổi tên ảnh vẫn khớp) được chấm tự động:
  ĐÚNG khi mỗi tờ trong đáp án có khung app trùng với IoU ≥ 0,9 và app không tìm thừa tờ (tờ nằm dưới bị che
  không tính là thừa). Trên ảnh gốc, viền xanh lá mảnh là đáp án.
- **Ảnh mới** (chưa có đáp án): app **tự chấm** ĐÚNG/SAI, không cần bấm duyệt. App chấm SAI khi trong khung
  lẫn nhiều thứ không phải giấy trắng, cạnh khung lệch mép giấy, hoặc ngoài khung còn giấy trắng có chữ (sót tờ). Gặp ảnh chấm nhầm thì
  gạt **Chấm nhầm** ở ảnh đó, tỉ lệ được tính lại ngay.
- **Hai tỉ lệ để riêng**: "theo đáp án" là tỉ lệ đúng thật; "app tự chấm" chỉ là ước lượng, không nên dùng làm số liệu
  chính thức. Trang chụp sát phủ kín cả ảnh thường bị tự chấm SAI vì không thấy mép giấy.
- Dòng "khớp đáp án ở x/y ảnh" cho biết phần tự chấm đáng tin tới đâu, đo trên chính các ảnh có đáp án.
- **Tải tệp đáp án (JSON)** = đáp án đang dùng + ảnh bạn gạt từ SAI thành ĐÚNG. Ảnh app tự chấm ĐÚNG không được ghi vào.
  Muốn có đáp án cho ảnh mới thì đánh góc bằng `danh_dau_dap_an.html`.

Từ dòng lệnh (không cần mở web):

```powershell
python hang_loat.py duong\dan\thu_muc_anh ket_qua.xlsx --zip ket_qua.zip --che-do scan
```

Dòng lệnh cũng in tỉ lệ đúng cho các ảnh có trong đáp án (`--dap-an tep.json` để dùng thêm tệp đáp án khác).

`--che-do`: `scan` (mặc định), `mau`, `xam`, `den_trang`, `goc` (chỉ nắn phẳng).

## Đánh giá bằng thư mục ảnh

Đặt ảnh và nhãn cùng tên trong một thư mục, ví dụ `bai1.jpg` và `bai1.json` (hoặc `bai1.txt`).

Định dạng nhãn:
- `.txt`: văn bản đúng của cả trang.
- `.json`: `{"text": "..."}` hoặc dạng FUNSD `{"form": [{"text": "...", "box": [x0, y0, x1, y1]}, ...]}`
  (các mục được sắp theo vị trí từ trên xuống, trái sang phải trước khi nối).

```powershell
# Chỉ Tesseract (gốc và sau enhance)
python danh_gia_ocr.py "D:\SmartDocumentScanner\anh_test" --so-luong 10

# Thêm Gemini (chạy trên ảnh sau xử lý; --vlm-tren goc | sau | ca_hai)
python danh_gia_ocr.py "D:\SmartDocumentScanner\anh_test" --vlm --vlm-tren sau --nghi 1.5
```

Kết quả `.xlsx` gồm 3 sheet: `KetQua_OCR` (từng ảnh), `VanBan_NhanDien` (văn bản của từng engine bên cạnh nhãn), `TongHop` (CER/WER trung bình).

### Tự đánh dấu chỗ nghi ngờ (không cần nhãn)

Chạy cả Gemini và Tesseract trên cùng ảnh rồi so từng dòng. Hai engine sai theo kiểu khác nhau
(Tesseract sai dấu, ký tự rác; Gemini đôi khi tự sửa hoặc bịa chữ), nên chỗ hai bên khác nhau là chỗ cần soát.

```powershell
python danh_gia_ocr.py "D:\SmartDocumentScanner\anh_test" --doi-chieu --vlm-tren goc
```

`--doi-chieu` tự bật Gemini. Mỗi lần chạy Gemini được so với Tesseract chạy trên cùng ảnh đầu vào
(`--vlm-tren ca_hai` cho ra hai cặp: gốc ↔ gốc, sau xử lý ↔ sau xử lý). Kết quả thêm:
- Sheet `DoiChieu`: mỗi dòng một hàng, có bộ lọc theo "Trạng thái". Vàng = lệch vài chữ, cam = khác nhiều,
  đỏ = chỉ Gemini đọc ra, tím = chỉ Tesseract đọc ra. Chữ khác nhau giữa hai bên tô đỏ đậm, gạch chân.
- Cột "Dòng nghi ngờ (Gemini ↔ Tesseract)" trong `KetQua_OCR` và bảng tổng hợp trong `TongHop`.

Chế độ đối chiếu này chỉ có trong `danh_gia_ocr.py` (để đánh giá); ứng dụng web chỉ đọc bằng Tesseract.

Lưu ý: khác nhau chỉ báo **ít nhất một bên sai**, không cho biết bên nào; giống nhau cũng chưa chắc đúng.
Đây là công cụ khoanh vùng cần soát, không thay được CER/WER khi có nhãn. Ngưỡng nằm ở đầu `doi_chieu.py`.

Cách hiểu số liệu:
- **CER/WER là tỷ lệ lỗi** (khoảng cách Levenshtein), càng thấp càng tốt. Văn bản được chuẩn hóa (NFC, chữ thường, bỏ dấu câu) trước khi so.
- **Độ tin cậy của Tesseract không phải độ chính xác.** Ảnh không có nhãn chỉ có độ tin cậy, trạng thái ghi "Chưa có nhãn".
- So cột "gốc" với "sau xử lý" để biết enhance có thật sự cải thiện hay không.

## Ghi chú OCR
- Mặc định `--oem 1 --psm 3`, ngôn ngữ `vie+eng`. Trang một cột có thể thử PSM 6, bố cục rời rạc thử PSM 11.
- Thứ tự dòng giữ đúng thứ tự đọc Tesseract trả về (không sắp lại theo tọa độ) để không trộn các cột.
- Ảnh có cạnh dài dưới 2000 px được phóng to tự động trước khi OCR; khung chữ vẫn trả về theo tọa độ ảnh đầu vào.
- Chữ nhỏ (cao dưới khoảng 15 px) vẫn là giới hạn của ảnh đầu vào: chụp để tờ giấy chiếm đầy khung, đủ sáng, không zoom số.
- Tesseract không đảm bảo đúng với công thức, bảng phức tạp, chữ viết tay hoặc trang nhiều cột.

## Xử lý lỗi thường gặp

Chi tiết mọi lỗi nằm ở mục **🧾 Nhật ký lỗi** cuối trang (tệp `tai_lieu_da_quet/nhat_ky_loi.log`).

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---|---|---|
| "Không đọc được ảnh ..." | Tệp hỏng, tải dở hoặc không phải ảnh | Mở bằng trình xem ảnh, lưu lại dạng JPG rồi tải lên. |
| Ảnh HEIC không mở được | Chưa cài `pillow-heif` | `python -m pip install -r requirements.txt`, rồi mở lại app. |
| "Không phát hiện được mép tài liệu" | Giấy trắng trên nền trắng, thiếu góc, quá mờ | Kéo 4 góc ở tab Chỉnh góc, hoặc chụp lại trên nền tối hơn giấy. |
| Khung chỉ lấy một phần trang | Bóng đổ rất đậm, mép bóng bị nhầm là mép giấy | Kéo lại 4 góc, hoặc chụp lại tránh bóng tay/người. |
| Còn vệt nền bàn ở mép ảnh scan | Khung rộng hơn tờ giấy, nền có vân đậm | Kéo góc sát mép giấy. |
| Chế độ Đen trắng bị lấm tấm | Ảnh quá tối, nhiều nhiễu hạt | Dùng chế độ Scan, hoặc tăng Mức ngưỡng. |
| "Không tạo được PDF" | Ảnh quá lớn, thiếu bộ nhớ | Tải JPG/PNG thay thế; thử lại với ảnh nhỏ hơn. |
| "Không lưu được vào ..." | Ổ đĩa đầy hoặc không có quyền ghi | Giải phóng ổ đĩa, hoặc đặt `THU_MUC_LUU` sang thư mục khác. |
| "Không tìm thấy Tesseract" | Chưa cài hoặc cài ở chỗ khác | Cài Tesseract 5, hoặc đặt `TESSERACT_CMD`. |
| "Thiếu dữ liệu ngôn ngữ" | Thiếu `vie` hoặc `eng` | Chép `vie.traineddata`, `eng.traineddata` vào thư mục `tessdata`. |
| "Chưa gọi được Gemini" | Sai hoặc thiếu khóa, hết lượt, mất mạng | Chạy `python kiem_tra_gemini.py`. Các phần khác vẫn dùng được. |

## Kiểm thử

```powershell
python -m pip install pytest
python -m pytest test_app.py -q                    # kiểm thử tự động
python kiem_thu_anh_sang.py                        # bảng theo ánh sáng, ảnh giả lập
python kiem_thu_tong_hop.py --so 128              # trộn ngẫu nhiên nền x cách đặt x nội dung x ánh sáng
python kiem_thu_tong_hop.py --so 144 --kho        # tình huống khó; thêm --luu-sai thu_muc để xem ảnh sai
python kiem_thu_anh_sang.py --anh-that anh_kiem_thu --dap-an dap_an_doc_lap.json   # ảnh chụp thật
```

Với ảnh thật, tạo trong `anh_kiem_thu` mỗi điều kiện một thư mục con ("Đủ sáng", "Thiếu sáng", "Bóng đổ"...). Góc được
chấm theo tệp đáp án (tạo bằng `danh_dau_dap_an.html`), chữ được chấm nếu cạnh ảnh có tệp `.txt` cùng tên.

Kết quả trên **ảnh giả lập** (một trang chữ in tiếng Việt, chế độ Scan, mỗi điều kiện 1 ảnh; không thay được ảnh thật):

| Điều kiện | Số ảnh | Góc đúng (IoU ≥ 0,9) | IoU trung bình | CER trung bình | Giây/ảnh | Lỗi |
|---|---|---|---|---|---|---|
| Đủ sáng | 1 | 1/1 | 0,995 | 0,0% | 2,3 | 0 |
| Thiếu sáng (còn 35%) | 1 | 1/1 | 0,993 | 0,0% | 1,7 | 0 |
| Rất tối (còn 15%), nhiễu hạt | 1 | 1/1 | 0,992 | 0,5% | 2,0 | 0 |
| Cháy sáng | 1 | 1/1 | 0,996 | 0,1% | 1,8 | 0 |
| Đèn vàng | 1 | 1/1 | 0,991 | 0,0% | 1,8 | 0 |
| Sáng lệch một bên | 1 | 1/1 | 0,995 | 0,0% | 1,9 | 0 |
| Bóng đổ vừa (còn 65%) | 1 | 1/1 | 0,995 | 0,1% | 1,8 | 0 |
| Bóng đổ đậm (còn 50%) | 1 | 1/1 | 0,995 | 0,0% | 1,8 | 0 |
| Mờ nhòe | 1 | 1/1 | 0,995 | 11,2% | 2,3 | 0 |
| Ảnh nhỏ (640 px) | 1 | 1/1 | 0,995 | 1,1% | 1,6 | 0 |
| Giấy trắng trên nền trắng | 1 | 0/1 | 0,518 | 0,8% | 2,1 | 0 |