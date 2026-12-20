"""Đánh giá OCR theo thư mục: Tesseract (ảnh gốc / ảnh sau enhance) và Gemini VLM (tùy chọn).

Chỉ ảnh có file nhãn cùng tên (.json hoặc .txt) mới được tính CER/WER.
Ảnh không có nhãn chỉ ghi số dòng và độ tin cậy của Tesseract, trạng thái "Chưa có nhãn".

Ví dụ chạy:
    python danh_gia_ocr.py "D:\\SmartDocumentScanner\\anh_test" --so-luong 10
    python danh_gia_ocr.py "D:\\SmartDocumentScanner\\anh_test" --vlm --vlm-tren sau
    python danh_gia_ocr.py "D:\\SmartDocumentScanner\\anh_test" --doi-chieu --vlm-tren goc

--doi-chieu: chạy cả Gemini và Tesseract rồi so từng dòng, thêm sheet "DoiChieu" tô màu những
dòng hai bên khác nhau (chữ khác nhau tô đỏ). Không cần nhãn.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from PIL import Image as PILImage

import doi_chieu as dc
from cai_thien_anh import CauHinhCaiThien, cai_thien_chat_luong_tai_lieu
from doc_chu_tesseract import nhan_dien_van_ban

KHONG_CO = "—"
CHUA_CO_NHAN = "Chưa có nhãn"
GIOI_HAN_O_EXCEL = 30000


# ---------------------------------------------------------------- chuẩn hóa & chỉ số
def chuan_hoa_text(text: str) -> str:
    """NFC (quan trọng với tiếng Việt), chữ thường, bỏ dấu câu, gom khoảng trắng."""
    text = unicodedata.normalize("NFC", text).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def tinh_cer(gt: str, pred: str) -> float | None:
    """Character Error Rate (%) bằng khoảng cách Levenshtein. Thấp hơn là tốt hơn."""
    import jiwer

    a, b = chuan_hoa_text(gt), chuan_hoa_text(pred)
    if not a:
        return None
    if not b:
        return 100.0
    return round(jiwer.cer(a, b) * 100.0, 2)


def tinh_wer(gt: str, pred: str) -> float | None:
    """Word Error Rate (%) bằng khoảng cách Levenshtein trên từ. Thấp hơn là tốt hơn."""
    import jiwer

    a, b = chuan_hoa_text(gt), chuan_hoa_text(pred)
    if not a:
        return None
    if not b:
        return 100.0
    return round(jiwer.wer(a, b) * 100.0, 2)


# ---------------------------------------------------------------- đọc nhãn & ảnh
def _sap_theo_vi_tri(muc: dict) -> tuple[float, float]:
    box = muc.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 2:
        return float(box[1]), float(box[0])  # (y, x)
    return float("inf"), float("inf")


def doc_nhan(duong_dan_anh: Path) -> str | None:
    """Tìm nhãn cùng tên: .json (FUNSD 'form' hoặc {'text': ...}) rồi tới .txt."""
    json_path = duong_dan_anh.with_suffix(".json")
    if json_path.is_file():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict) and isinstance(data.get("form"), list):
            # FUNSD: sắp theo vị trí (trên xuống dưới, trái sang phải) trước khi nối
            muc = sorted((x for x in data["form"] if isinstance(x, dict) and x.get("text")),
                         key=_sap_theo_vi_tri)
            return " ".join(str(x["text"]).strip() for x in muc) or None
        if isinstance(data, dict) and data.get("text"):
            return str(data["text"]).strip()

    txt_path = duong_dan_anh.with_suffix(".txt")
    if txt_path.is_file():
        try:
            return txt_path.read_text(encoding="utf-8-sig").strip() or None
        except OSError:
            return None
    return None


def doc_anh_unicode(duong_dan: Path) -> np.ndarray | None:
    """Đọc ảnh hỗ trợ cả đường dẫn có dấu tiếng Việt."""
    if not duong_dan.is_file():
        return None
    mang_byte = np.fromfile(str(duong_dan), dtype=np.uint8)
    return cv2.imdecode(mang_byte, cv2.IMREAD_COLOR)


def tao_thumbnail_bytes(anh: np.ndarray, max_h: int = 82) -> io.BytesIO:
    rgb = cv2.cvtColor(anh, cv2.COLOR_BGR2RGB if anh.ndim == 3 else cv2.COLOR_GRAY2RGB)
    pil_img = PILImage.fromarray(rgb)
    w, h = pil_img.size
    new_w = max(1, int(round(w * (max_h / float(h)))))
    pil_img = pil_img.resize((new_w, max_h), PILImage.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf


# ---------------------------------------------------------------- OCR một ảnh
def _ocr_tesseract(anh: np.ndarray, ngon_ngu: str, psm: int) -> tuple[str, int, float | None]:
    ket_qua = nhan_dien_van_ban(anh, ngon_ngu=ngon_ngu, psm=psm)
    van_ban = "\n".join(x["text"] for x in ket_qua)
    do_tin_cay = (
        round(sum(x["confidence"] for x in ket_qua) / len(ket_qua) * 100.0, 1) if ket_qua else None
    )
    return van_ban, len(ket_qua), do_tin_cay


def _cat_text(text: str) -> str:
    return text if len(text) <= GIOI_HAN_O_EXCEL else text[:GIOI_HAN_O_EXCEL] + "…"


def _rich_text(tu: list[tuple[str, bool]], text_du_phong: str) -> CellRichText | str:
    """Ghép từ thành ô Excel, từ khác nhau tô đỏ đậm gạch chân."""
    if not tu:
        return text_du_phong
    if not any(k for _, k in tu):
        return " ".join(w for w, _ in tu)
    font_do = InlineFont(color="FF" + dc.MAU_CHU_KHAC, b=True, u="single")
    khoi: list = []
    nhom: list[str] = []
    nhom_khac: bool | None = None
    for w, khac in tu:
        if nhom and khac != nhom_khac:
            chuoi = " ".join(nhom)
            khoi.append(TextBlock(font_do, chuoi) if nhom_khac else chuoi)
            khoi.append(" ")  # dấu cách để riêng cho khỏi bị gạch chân
            nhom = []
        nhom.append(w)
        nhom_khac = khac
    if nhom:
        chuoi = " ".join(nhom)
        khoi.append(TextBlock(font_do, chuoi) if nhom_khac else chuoi)
    return CellRichText(khoi)


def _ghi_doi_chieu(ws, stt: int, ten_file: str, cap: str, ds: list[dc.DongDoiChieu], border: Border) -> None:
    for d in ds:
        if d.muc == dc.TRONG:
            continue
        ws.append([stt, ten_file, cap, d.stt, d.nhan,
                   None if d.do_giong is None else round(d.do_giong * 100, 1), "", ""])
        r = ws.max_row
        ws.cell(row=r, column=7).value = _rich_text(d.tu_gemini, d.gemini)
        ws.cell(row=r, column=8).value = _rich_text(d.tu_tess, d.tesseract)
        to_mau = PatternFill(start_color=dc.MAU_NEN[d.muc], end_color=dc.MAU_NEN[d.muc], fill_type="solid")
        for c in range(1, 9):
            cell = ws.cell(row=r, column=c)
            cell.border = border
            cell.alignment = Alignment(vertical="top", wrap_text=c in (7, 8))
            if d.muc != dc.KHOP:
                cell.fill = to_mau


def _xep_loai(cer: float | None, co_chu: bool) -> str:
    if not co_chu:
        return "Không thấy chữ"
    if cer is None:
        return CHUA_CO_NHAN
    if cer <= 15.0:
        return "Tốt"
    if cer <= 35.0:
        return "Khá"
    return "Cần tinh chỉnh"


# ---------------------------------------------------------------- chạy cả thư mục
def chay_danh_gia_thu_muc(
    thu_muc_anh: str,
    output_xlsx: str = "ket_qua_danh_gia_thu_muc.xlsx",
    ngon_ngu: str = "vie+eng",
    che_do_enhance: str = "xam",
    so_luong_toi_da: int | None = None,
    psm: int = 3,
    dung_vlm: bool = False,
    vlm_tren: str = "sau",          # "goc" | "sau" | "ca_hai"
    nghi_giua_cac_lan_goi: float = 1.0,
    doi_chieu: bool = False,
) -> None:
    folder = Path(thu_muc_anh)
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục: {thu_muc_anh}")
    if vlm_tren not in {"goc", "sau", "ca_hai"}:
        raise ValueError("vlm_tren phải là 'goc', 'sau' hoặc 'ca_hai'.")

    if doi_chieu and not dung_vlm:
        print("--doi-chieu cần Gemini: tự bật Gemini.")
        dung_vlm = True

    phan_tich_vlm = None
    if dung_vlm:
        from doc_chu_gemini import PROMPT_VAN_BAN, phan_tich_tai_lieu_vlm
        phan_tich_vlm = phan_tich_tai_lieu_vlm
        prompt_vlm = PROMPT_VAN_BAN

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

    ten_vlm: list[str] = []
    if dung_vlm:
        if vlm_tren in ("goc", "ca_hai"):
            ten_vlm.append("Gemini gốc")
        if vlm_tren in ("sau", "ca_hai"):
            ten_vlm.append("Gemini sau xử lý")
    # cặp đối chiếu: Gemini và Tesseract chạy trên cùng một ảnh đầu vào
    cap_doi_chieu = [(g, g.replace("Gemini", "Tesseract")) for g in ten_vlm] if doi_chieu else []

    # ---- cấu trúc cột
    headers = ["STT", "Tên file ảnh", "Ảnh sau xử lý", "Số dòng (Tesseract)", "Trạng thái",
               "Tin cậy Tesseract gốc (%)", "Tin cậy Tesseract sau xử lý (%)",
               "CER Tesseract gốc (%)", "WER Tesseract gốc (%)",
               "CER Tesseract sau xử lý (%)", "WER Tesseract sau xử lý (%)"]
    if dung_vlm:
        if vlm_tren in ("goc", "ca_hai"):
            headers += ["CER Gemini gốc (%)", "WER Gemini gốc (%)"]
        if vlm_tren in ("sau", "ca_hai"):
            headers += ["CER Gemini sau xử lý (%)", "WER Gemini sau xử lý (%)"]
    if doi_chieu:
        headers.append("Dòng nghi ngờ (Gemini ↔ Tesseract)")
    headers.append("Ghi chú / lỗi")

    wb = Workbook()
    ws = wb.active
    ws.title = "KetQua_OCR"
    ws_text = wb.create_sheet("VanBan_NhanDien")
    ws_dc = wb.create_sheet("DoiChieu") if doi_chieu else None
    ws_tong = wb.create_sheet("TongHop")
    ws.append(headers)

    ten_engine_text = ["STT", "Tên file ảnh", "Nhãn (ground truth)", "Tesseract gốc", "Tesseract sau xử lý"]
    if dung_vlm:
        if vlm_tren in ("goc", "ca_hai"):
            ten_engine_text.append("Gemini gốc")
        if vlm_tren in ("sau", "ca_hai"):
            ten_engine_text.append("Gemini sau xử lý")
    ws_text.append(ten_engine_text)

    fill = PatternFill(start_color="F1F5F9", end_color="F1F5F9", fill_type="solid")
    font_head = Font(name="Calibri", size=11, bold=True, color="0F172A")
    vien = Side(style="thin", color="E2E8F0")
    border = Border(left=vien, right=vien, top=vien, bottom=vien)
    if ws_dc is not None:
        ws_dc.append(["STT ảnh", "Tên file ảnh", "Cặp so sánh", "Dòng #", "Trạng thái",
                      "Độ giống (%)", "Gemini", "Tesseract"])
        for i, width in enumerate([8, 24, 26, 8, 20, 11, 70, 70], start=1):
            ws_dc.column_dimensions[ws_dc.cell(row=1, column=i).column_letter].width = width
        ws_dc.freeze_panes = "A2"
    for w in (ws, ws_text, ws_dc):
        if w is None:
            continue
        for c in range(1, w.max_column + 1):
            cell = w.cell(row=1, column=c)
            cell.fill, cell.font, cell.border = fill, font_head, border
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        w.row_dimensions[1].height = 42
    do_rong = [7, 30, 16, 14, 16] + [16] * (len(headers) - 6) + [40]
    for i, width in enumerate(do_rong, start=1):
        ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
    for i, width in enumerate([7, 28, 50, 50, 50, 50, 50][: len(ten_engine_text)], start=1):
        ws_text.column_dimensions[ws_text.cell(row=1, column=i).column_letter].width = width

    cau_hinh = CauHinhCaiThien(che_do=che_do_enhance)  # type: ignore[arg-type]
    print(f"Đang duyệt {len(ds_anh)} ảnh trong: {folder}")

    # gom điểm để tính trung bình: khóa = tên engine, giá trị = list (cer, wer)
    diem: dict[str, list[tuple[float, float]]] = {}
    so_anh_co_nhan = 0
    so_loi = 0
    tong_dc: dict[str, dict[str, int]] = {}   # cặp -> thống kê cộng dồn

    for stt, img_path in enumerate(ds_anh, start=1):
        ghi_chu: list[str] = []
        anh_goc = doc_anh_unicode(img_path)
        if anh_goc is None:
            print(f"[{stt}/{len(ds_anh)}] {img_path.name} -> Không đọc được ảnh, bỏ qua")
            so_loi += 1
            continue

        gt = doc_nhan(img_path)
        if gt:
            so_anh_co_nhan += 1

        ket_qua_engine: dict[str, str] = {}   # tên -> văn bản
        so_dong = 0
        conf_goc = conf_sau = None
        anh_sau = anh_goc

        try:
            van_ban_goc, _, conf_goc = _ocr_tesseract(anh_goc, ngon_ngu, psm)
            ket_qua_engine["Tesseract gốc"] = van_ban_goc
        except Exception as exc:  # noqa: BLE001
            ghi_chu.append(f"Tesseract gốc lỗi: {exc}")
            ket_qua_engine["Tesseract gốc"] = ""

        try:
            anh_sau = cai_thien_chat_luong_tai_lieu(anh_goc, cau_hinh)
        except Exception as exc:  # noqa: BLE001
            ghi_chu.append(f"Enhance lỗi: {exc}")
        try:
            van_ban_sau, so_dong, conf_sau = _ocr_tesseract(anh_sau, ngon_ngu, psm)
            ket_qua_engine["Tesseract sau xử lý"] = van_ban_sau
        except Exception as exc:  # noqa: BLE001
            ghi_chu.append(f"Tesseract sau xử lý lỗi: {exc}")
            ket_qua_engine["Tesseract sau xử lý"] = ""

        if phan_tich_vlm is not None:
            muc_vlm = []
            if vlm_tren in ("goc", "ca_hai"):
                muc_vlm.append(("Gemini gốc", anh_goc))
            if vlm_tren in ("sau", "ca_hai"):
                muc_vlm.append(("Gemini sau xử lý", anh_sau))
            for ten, anh_vao in muc_vlm:
                try:
                    ket_qua_engine[ten] = phan_tich_vlm(anh_vao, yeu_cau=prompt_vlm)
                except Exception as exc:  # noqa: BLE001
                    ket_qua_engine[ten] = ""
                    ghi_chu.append(f"{ten} lỗi: {exc}")
                time.sleep(max(0.0, nghi_giua_cac_lan_goi))

        # ---- đối chiếu Gemini ↔ Tesseract (không cần nhãn)
        tom_tat_dc: list[str] = []
        for ten_g, ten_t in cap_doi_chieu:
            cap = f"{ten_g} ↔ {ten_t}"
            if not ket_qua_engine.get(ten_g) or not ket_qua_engine.get(ten_t):
                tom_tat_dc.append(f"{cap}: thiếu kết quả")
                continue
            ds_dc = dc.doi_chieu_van_ban(ket_qua_engine[ten_g], ket_qua_engine[ten_t])
            _ghi_doi_chieu(ws_dc, stt, img_path.name, cap, ds_dc, border)
            tk = dc.thong_ke(ds_dc)
            cong = tong_dc.setdefault(cap, {})
            for k, v in tk.items():
                cong[k] = cong.get(k, 0) + v
            cong["so_anh"] = cong.get("so_anh", 0) + 1
            nhan_ngan = "gốc" if "gốc" in ten_g else "sau xử lý"
            tom_tat_dc.append(f"{nhan_ngan}: {dc.tom_tat(ds_dc)}" if len(cap_doi_chieu) > 1 else dc.tom_tat(ds_dc))

        # ---- tính CER/WER (chỉ khi có nhãn)
        def cap_diem(ten: str) -> tuple[float | str, float | str]:
            if not gt:
                return CHUA_CO_NHAN, CHUA_CO_NHAN
            if ten not in ket_qua_engine:
                return KHONG_CO, KHONG_CO
            cer, wer = tinh_cer(gt, ket_qua_engine[ten]), tinh_wer(gt, ket_qua_engine[ten])
            if cer is None or wer is None:
                return KHONG_CO, KHONG_CO
            # engine bị lỗi (văn bản rỗng kèm ghi chú lỗi) không được tính vào trung bình
            if not ket_qua_engine[ten] and any(ten in g for g in ghi_chu):
                return KHONG_CO, KHONG_CO
            diem.setdefault(ten, []).append((cer, wer))
            return cer, wer

        cer_g, wer_g = cap_diem("Tesseract gốc")
        cer_s, wer_s = cap_diem("Tesseract sau xử lý")
        hang = [stt, img_path.name, "", so_dong,
                _xep_loai(cer_s if isinstance(cer_s, float) else None, so_dong > 0),
                conf_goc if conf_goc is not None else KHONG_CO,
                conf_sau if conf_sau is not None else KHONG_CO,
                cer_g, wer_g, cer_s, wer_s]
        for ten in ten_vlm:
            c, w = cap_diem(ten)
            hang += [c, w]
        if doi_chieu:
            hang.append("; ".join(tom_tat_dc))
        hang.append("; ".join(ghi_chu))
        if ghi_chu:
            so_loi += 1

        ws.append(hang)
        row_idx = ws.max_row          # luôn đúng hàng vừa ghi, kể cả khi có ảnh bị bỏ qua
        ws.row_dimensions[row_idx].height = 68
        for c_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=row_idx, column=c_idx)
            cell.border = border
            cell.alignment = Alignment(
                horizontal="left" if c_idx in (2, 5, len(headers)) else "center",
                vertical="center",
                wrap_text=(c_idx == len(headers)),
            )
        ws.add_image(XLImage(tao_thumbnail_bytes(anh_sau, max_h=82)), f"C{row_idx}")

        dong_text = [stt, img_path.name, _cat_text(gt or CHUA_CO_NHAN),
                     _cat_text(ket_qua_engine.get("Tesseract gốc", "")),
                     _cat_text(ket_qua_engine.get("Tesseract sau xử lý", ""))]
        if phan_tich_vlm is not None:
            if vlm_tren in ("goc", "ca_hai"):
                dong_text.append(_cat_text(ket_qua_engine.get("Gemini gốc", "")))
            if vlm_tren in ("sau", "ca_hai"):
                dong_text.append(_cat_text(ket_qua_engine.get("Gemini sau xử lý", "")))
        ws_text.append(dong_text)
        for c_idx in range(1, len(dong_text) + 1):
            ws_text.cell(row=ws_text.max_row, column=c_idx).alignment = Alignment(
                vertical="top", wrap_text=True)

        tom_tat = f"CER Tess gốc={cer_g} -> sau={cer_s}" if gt else "chưa có nhãn"
        if tom_tat_dc:
            tom_tat += " | " + "; ".join(tom_tat_dc)
        print(f"[{stt}/{len(ds_anh)}] {img_path.name} -> {tom_tat}")

    # ---- sheet tổng hợp
    ws_tong.append(["Engine", "Số ảnh có nhãn", "CER trung bình (%)", "WER trung bình (%)"])
    for c in range(1, 5):
        cell = ws_tong.cell(row=1, column=c)
        cell.fill, cell.font, cell.border = fill, font_head, border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for ten, ds in diem.items():
        ws_tong.append([ten, len(ds),
                        round(sum(c for c, _ in ds) / len(ds), 2),
                        round(sum(w for _, w in ds) / len(ds), 2)])
    if not diem:
        ws_tong.append(["Không có ảnh nào có nhãn .json/.txt cùng tên", "", "", ""])
    ws_tong.append([])
    ws_tong.append(["Ghi chú", "CER/WER là tỷ lệ lỗi (thấp hơn là tốt hơn), tính bằng khoảng cách Levenshtein "
                    "sau khi chuẩn hóa (NFC, chữ thường, bỏ dấu câu)."])
    ws_tong.append(["", "Độ tin cậy của Tesseract không phải độ chính xác; chỉ CER/WER so với nhãn mới là thước đo."])
    if doi_chieu:
        ws_tong.append([])
        ws_tong.append(["Đối chiếu Gemini ↔ Tesseract", "Số ảnh", "Dòng nghi ngờ", "Tổng dòng",
                        "Khớp", "Lệch vài chữ", "Khác nhiều", "Chỉ Gemini", "Chỉ Tesseract"])
        r_head = ws_tong.max_row
        for c in range(1, 10):
            cell = ws_tong.cell(row=r_head, column=c)
            cell.fill, cell.font, cell.border = fill, font_head, border
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for cap, t in tong_dc.items():
            ws_tong.append([cap, t["so_anh"], t["nghi_ngo"], t["tong"], t[dc.KHOP], t[dc.LECH_NHE],
                            t[dc.KHAC_NHIEU], t[dc.CHI_GEMINI], t[dc.CHI_TESS]])
        ws_tong.append([])
        ws_tong.append(["Màu trong sheet DoiChieu",
                        "Vàng = lệch vài chữ; Cam = khác nhiều; Đỏ = chỉ Gemini đọc ra (Gemini có thể bịa, "
                        "hoặc Tesseract sót); Tím = chỉ Tesseract đọc ra (Gemini có thể bỏ sót); "
                        "chữ đỏ gạch chân = chữ hai bên khác nhau."])
        ws_tong.append(["", "Khác nhau chỉ báo có ÍT NHẤT một bên sai, không cho biết bên nào. "
                        "Giống nhau cũng chưa chắc đúng. Dùng để biết chỗ cần soát, không thay CER/WER."])
        for c in range(5, 10):
            ws_tong.column_dimensions[ws_tong.cell(row=1, column=c).column_letter].width = 14
    for i, width in enumerate([34, 16, 20, 20], start=1):
        ws_tong.column_dimensions[ws_tong.cell(row=1, column=i).column_letter].width = width

    wb.save(output_xlsx)
    print(f"\nHoàn tất: {len(ds_anh)} ảnh, {so_anh_co_nhan} ảnh có nhãn, {so_loi} ảnh có lỗi/bỏ qua.")
    for cap, t in tong_dc.items():
        print(f"  Đối chiếu {cap}: {t['nghi_ngo']}/{t['tong']} dòng nghi ngờ (n={t['so_anh']} ảnh)")
    for ten, ds in diem.items():
        print(f"  {ten}: CER={sum(c for c, _ in ds) / len(ds):.2f}%  WER={sum(w for _, w in ds) / len(ds):.2f}%  (n={len(ds)})")
    print(f"Đã xuất kết quả ra: {output_xlsx}")


def _doc_tham_so() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Đánh giá OCR (Tesseract / Gemini) theo thư mục ảnh.")
    p.add_argument("thu_muc", nargs="?", default=r"D:\SmartDocumentScanner\nhieu_tai_lieu_de_nhau",
                   help="Thư mục chứa ảnh (và nhãn .json/.txt cùng tên).")
    p.add_argument("--output", default="ket_qua_danh_gia_thu_muc.xlsx")
    p.add_argument("--ngon-ngu", default="vie+eng")
    p.add_argument("--che-do", default="xam", choices=["mau", "xam", "den_trang", "scan"])
    p.add_argument("--psm", type=int, default=3)
    p.add_argument("--so-luong", type=int, default=None, help="Chỉ chạy N ảnh đầu tiên.")
    p.add_argument("--vlm", action="store_true", help="Chạy thêm Gemini (cần GEMINI_API_KEY).")
    p.add_argument("--vlm-tren", default="sau", choices=["goc", "sau", "ca_hai"])
    p.add_argument("--doi-chieu", action="store_true",
                   help="Chạy cả Gemini và Tesseract, tô màu những dòng hai bên khác nhau (tự bật --vlm).")
    p.add_argument("--nghi", type=float, default=1.0, help="Giây nghỉ giữa các lần gọi Gemini.")
    return p.parse_args()


if __name__ == "__main__":
    a = _doc_tham_so()
    chay_danh_gia_thu_muc(
        thu_muc_anh=a.thu_muc,
        output_xlsx=a.output,
        ngon_ngu=a.ngon_ngu,
        che_do_enhance=a.che_do,
        so_luong_toi_da=a.so_luong,
        psm=a.psm,
        dung_vlm=a.vlm,
        vlm_tren=a.vlm_tren,
        nghi_giua_cac_lan_goi=a.nghi,
        doi_chieu=a.doi_chieu,
    )