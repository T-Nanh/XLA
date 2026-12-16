from __future__ import annotations

import io
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from PIL import Image as PILImage

from enhance import CauHinhCaiThien, cai_thien_chat_luong_tai_lieu
from ocr_engine import nhan_dien_van_ban


def chuan_hoa_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def tinh_ty_le_giong(gt: str, pred: str, theo_tu: bool = False) -> float:
    a = chuan_hoa_text(gt).split() if theo_tu else chuan_hoa_text(gt)
    b = chuan_hoa_text(pred).split() if theo_tu else chuan_hoa_text(pred)
    if not a:
        return 100.0 if not b else 0.0
    return round(SequenceMatcher(None, a, b).ratio() * 100.0, 2)


def doc_nhan_json_neu_co(json_path: Path) -> str | None:
    if not json_path.is_file():
        return None
    data = json.loads(json_path.read_text(encoding="utf-8"))
    # Hỗ trợ định dạng FUNSD ("form") hoặc danh sách vùng ("regions" / "annotations")
    if isinstance(data, dict) and "form" in data:
        return " ".join(str(x.get("text", "")).strip() for x in data["form"] if x.get("text"))
    if isinstance(data, dict) and "text" in data:
        return str(data["text"]).strip()
    return None


def doc_anh_unicode(duong_dan: Path) -> np.ndarray | None:
    """Đọc ảnh hỗ trợ cả đường dẫn có dấu tiếng Việt (như 'ẢNH TEST')."""
    if not duong_dan.is_file():
        return None
    mang_byte = np.fromfile(str(duong_dan), dtype=np.uint8)
    return cv2.imdecode(mang_byte, cv2.IMREAD_COLOR)


def tao_thumbnail_bytes(anh_bgr: np.ndarray, max_h: int = 82) -> io.BytesIO:
    rgb = (
        cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2RGB)
        if anh_bgr.ndim == 3
        else cv2.cvtColor(anh_bgr, cv2.COLOR_GRAY2RGB)
    )
    pil_img = PILImage.fromarray(rgb)
    w, h = pil_img.size
    new_w = max(1, int(round(w * (max_h / float(h)))))
    pil_img = pil_img.resize((new_w, max_h), PILImage.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def chay_danh_gia_thu_muc(
    thu_muc_anh: str,
    output_xlsx: str = "ket_qua_danh_gia_thu_muc.xlsx",
    ngon_ngu: str = "vie+eng",   # Đổi thành "eng" nếu toàn bộ ảnh là tiếng Anh
    che_do_enhance: str = "xam", # "mau", "xam", hoặc "den_trang"
    so_luong_toi_da: int | None = None,
) -> None:
    folder = Path(thu_muc_anh)
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {thu_muc_anh}")

    duoi_hop_le = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    ds_anh = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in duoi_hop_le and not p.name.startswith("._")
    )
    if so_luong_toi_da is not None:
        ds_anh = ds_anh[:so_luong_toi_da]

    if not ds_anh:
        print(f"Không tìm thấy file ảnh nào trong: {thu_muc_anh}")
        return

    wb = Workbook()
    ws = wb.active
    ws.title = "KetQua_OCR"

    headers = [
        "STT",
        "Tên file ảnh",
        "Ảnh mẫu",
        "Chế độ xử lý",
        "Số dòng phát hiện",
        "Trạng thái",
        "Độ tin cậy gốc (%)",
        "Độ tin cậy sau xử lý (%)",
        "Chính xác ký tự (%)",
        "Chính xác từ (%)",
    ]
    ws.append(headers)

    header_fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="0F172A")
    thin_border = Border(
        left=Side(style="thin", color="E2E8F0"),
        right=Side(style="thin", color="E2E8F0"),
        top=Side(style="thin", color="E2E8F0"),
        bottom=Side(style="thin", color="E2E8F0"),
    )

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = thin_border
    ws.row_dimensions[1].height = 28

    col_widths = [8, 30, 16, 18, 18, 18, 20, 22, 20, 18]
    for idx, width in enumerate(col_widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = width

    cau_hinh = CauHinhCaiThien(che_do=che_do_enhance)  # type: ignore[arg-type]
    print(f"Đang duyệt {len(ds_anh)} ảnh trong: {folder}")

    for stt, img_path in enumerate(ds_anh, start=1):
        anh_goc = doc_anh_unicode(img_path)
        if anh_goc is None:
            continue

        # 1. OCR trên ảnh gốc
        res_goc = nhan_dien_van_ban(anh_goc, ngon_ngu=ngon_ngu)
        conf_goc = (
            round(sum(x["confidence"] for x in res_goc) / len(res_goc) * 100.0, 1)
            if res_goc
            else 0.0
        )

        # 2. Cải thiện ảnh rồi OCR
        anh_sau = cai_thien_chat_luong_tai_lieu(anh_goc, cau_hinh)
        res_sau = nhan_dien_van_ban(anh_sau, ngon_ngu=ngon_ngu)
        text_sau = " ".join(x["text"] for x in res_sau)
        conf_sau = (
            round(sum(x["confidence"] for x in res_sau) / len(res_sau) * 100.0, 1)
            if res_sau
            else 0.0
        )

        # Kiểm tra xem có file nhãn .json cùng tên không
        gt_text = doc_nhan_json_neu_co(img_path.with_suffix(".json"))
        if gt_text is not None:
            acc_char: float | str = tinh_ty_le_giong(gt_text, text_sau, theo_tu=False)
            acc_word: float | str = tinh_ty_le_giong(gt_text, text_sau, theo_tu=True)
            diem_chinh = float(acc_char)
        else:
            acc_char = "Không có nhãn"
            acc_word = "Không có nhãn"
            diem_chinh = conf_sau

        if len(res_sau) == 0:
            trang_thai = "Không thấy chữ"
        elif diem_chinh >= 80.0:
            trang_thai = "Tốt"
        elif diem_chinh >= 55.0:
            trang_thai = "Khá"
        else:
            trang_thai = "Cần tinh chỉnh"

        row_idx = stt + 1
        ws.append(
            [
                stt,
                img_path.name,
                "",
                f"Enhance ({che_do_enhance})",
                len(res_sau),
                trang_thai,
                conf_goc,
                conf_sau,
                acc_char,
                acc_word,
            ]
        )

        ws.row_dimensions[row_idx].height = 68
        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=row_idx, column=c_idx)
            cell.border = thin_border
            cell.alignment = Alignment(
                horizontal="left" if c_idx in (2, 4, 6) else "center",
                vertical="center",
            )

        ws.add_image(XLImage(tao_thumbnail_bytes(anh_sau, max_h=82)), f"C{row_idx}")
        print(f"[{stt}/{len(ds_anh)}] {img_path.name} -> Tin cậy OCR: {conf_goc}% -> {conf_sau}%")

    wb.save(output_xlsx)
    print(f"\nHoàn tất! Đã xuất kết quả ra: {output_xlsx}")


if __name__ == "__main__":
    # Chỉ cần thay đổi đường dẫn thư mục muốn test tại đây:
    chay_danh_gia_thu_muc(
        thu_muc_anh=r"D:\SmartDocumentScanner\dataset\dataset\training_data\images",
        output_xlsx="ket_qua_test_thu_muc.xlsx",
        ngon_ngu="vie+eng",
        che_do_enhance="xam",
        so_luong_toi_da=None,
    )
