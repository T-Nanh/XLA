from __future__ import annotations

import os
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

MODEL_MAC_DINH = os.getenv("VLM_MODEL", "gemini-3.5-flash")

# Ảnh có cạnh dài hơn mức này được thu nhỏ trước khi gửi (đủ nét cho chữ nhỏ, đỡ chậm/tốn quota).
CANH_DAI_TOI_DA_GUI = 3000

PROMPT_VAN_BAN = (
    "Bạn là công cụ OCR tiếng Việt. Chép lại CHÍNH XÁC toàn bộ chữ trong ảnh, "
    "từ trên xuống dưới, không bỏ sót đoạn văn, tiêu đề, số thứ tự, chú thích "
    "hay chữ nhỏ ở cuối trang. "
    "Giữ đầy đủ dấu tiếng Việt (ă â ê ô ơ ư đ và dấu sắc, huyền, hỏi, ngã, nặng). "
    "Giữ nguyên thứ tự dòng, xuống dòng và cách đánh số như bản gốc. "
    "Trang nhiều cột thì đọc hết cột trái rồi mới sang cột phải. "
    "Không sửa chính tả, không dịch, không giải thích, không dùng Markdown, "
    "không thêm chữ không có trong ảnh. Chỗ không đọc được thì ghi [?]."
)
PROMPT_MARKDOWN = (
    "Trích xuất toàn bộ văn bản trong ảnh, giữ cấu trúc bảng biểu "
    "và tiêu đề bằng Markdown. Chỗ không đọc được thì ghi [?]."
)


def _thu_nho_neu_qua_lon(anh: np.ndarray, canh_dai_toi_da: int = CANH_DAI_TOI_DA_GUI) -> np.ndarray:
    canh_dai = max(anh.shape[:2])
    if canh_dai <= canh_dai_toi_da:
        return anh
    he_so = canh_dai_toi_da / float(canh_dai)
    return cv2.resize(anh, None, fx=he_so, fy=he_so, interpolation=cv2.INTER_AREA)


def _bgr_sang_pil(anh: np.ndarray) -> Image.Image:
    if anh is None or anh.size == 0:
        raise ValueError("Ảnh đầu vào VLM không hợp lệ.")
    if anh.ndim == 2:
        return Image.fromarray(anh).convert("RGB")
    if anh.ndim == 3 and anh.shape[2] == 4:
        anh = cv2.cvtColor(anh, cv2.COLOR_BGRA2BGR)
    return Image.fromarray(cv2.cvtColor(anh, cv2.COLOR_BGR2RGB))


@lru_cache(maxsize=4)
def _lay_client(key: str):
    """Tạo client một lần cho mỗi API key."""
    try:
        from google import genai
    except ImportError as exc:
        raise ImportError(
            "Chưa cài google-genai. Hãy chạy: python -m pip install google-genai"
        ) from exc
    return genai.Client(api_key=key)


def _loi_co_the_thu_lai(exc: Exception) -> bool:
    """Lỗi tạm thời (giới hạn tốc độ, quá tải, mạng) thì đáng thử lại."""
    noi_dung = str(exc).lower()
    dau_hieu = ("429", "500", "502", "503", "504", "resource_exhausted",
                "unavailable", "deadline", "timeout", "timed out", "connection")
    return any(d in noi_dung for d in dau_hieu)


def _bi_cat_do_qua_dai(response) -> bool:
    try:
        ly_do = response.candidates[0].finish_reason
        return "MAX_TOKENS" in str(getattr(ly_do, "name", ly_do))
    except (AttributeError, IndexError, TypeError):
        return False


def _cau_hinh_suy_nghi(types, model_name: str):
    """Chép chữ không cần "suy nghĩ" nhiều: giảm mức suy nghĩ cho nhanh và không ăn vào giới hạn độ dài đầu ra.

    - Gemini 2.5 Flash: thinking_budget=0 (tắt hẳn).
    - Gemini 3.x: dùng thinking_level (thinking_budget không còn được khuyên dùng; không được dùng cả hai).
    - Model khác: để mặc định. Nếu model từ chối cấu hình, phan_tich_tai_lieu_vlm tự gọi lại không kèm cấu hình.
    """
    ten = model_name.lower()
    try:
        if "2.5-flash" in ten:
            return types.ThinkingConfig(thinking_budget=0)
        if ten.startswith("gemini-3") or "/gemini-3" in ten:
            return types.ThinkingConfig(thinking_level="low")
    except Exception:  # noqa: BLE001  # google-genai bản cũ chưa có thinking_level
        return None
    return None


def phan_tich_tai_lieu_vlm(
    anh: np.ndarray,
    yeu_cau: str = PROMPT_VAN_BAN,
    api_key: str | None = None,
    model_name: str = MODEL_MAC_DINH,
    so_lan_thu: int = 3,
) -> str:
    """Gửi ảnh tài liệu sang Gemini và trả về văn bản. Tự thử lại khi gặp lỗi tạm thời."""
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("Chưa có GEMINI_API_KEY. Hãy đặt biến môi trường hoặc truyền api_key.")

    try:
        from google.genai import types
    except ImportError as exc:
        raise ImportError(
            "Chưa cài google-genai. Hãy chạy: python -m pip install google-genai"
        ) from exc

    client = _lay_client(key)
    if anh is None or anh.size == 0:
        raise ValueError("Ảnh đầu vào VLM không hợp lệ.")
    anh_gui = _thu_nho_neu_qua_lon(anh)
    if anh_gui.ndim == 3 and anh_gui.shape[2] == 4:
        anh_gui = cv2.cvtColor(anh_gui, cv2.COLOR_BGRA2BGR)
    # Gửi JPEG (vài trăm KB) thay vì PNG (vài MB) để đỡ bị ngắt kết nối khi tải lên.
    ok, bo_dem = cv2.imencode(".jpg", anh_gui, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Không mã hóa được ảnh để gửi VLM.")
    phan_anh = types.Part.from_bytes(data=bo_dem.tobytes(), mime_type="image/jpeg")
    tham_so = {"temperature": 0.0, "max_output_tokens": 32768}
    cau_hinh_nghi = _cau_hinh_suy_nghi(types, model_name)
    if cau_hinh_nghi is not None:
        tham_so["thinking_config"] = cau_hinh_nghi
    cau_hinh = types.GenerateContentConfig(**tham_so)

    loi_cuoi: Exception | None = None
    for lan in range(max(1, so_lan_thu)):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[phan_anh, yeu_cau],
                config=cau_hinh,
            )
            text = (response.text or "").strip()
            if not text:
                raise RuntimeError(
                    "Gemini không trả về văn bản (có thể bị chặn nội dung hoặc hết quota)."
                )
            if _bi_cat_do_qua_dai(response):
                text += "\n[CẢNH BÁO: văn bản có thể bị cắt do quá dài. Hãy khoanh vùng nhỏ hơn rồi đọc lại.]"
            return text
        except Exception as exc:  # noqa: BLE001
            loi_cuoi = exc
            if "thinking" in str(exc).lower() and "thinking_config" in tham_so:
                # model không nhận kiểu cấu hình "suy nghĩ" này: gọi lại với cấu hình mặc định của model
                tham_so.pop("thinking_config")
                cau_hinh = types.GenerateContentConfig(**tham_so)
                continue
            if lan < so_lan_thu - 1 and _loi_co_the_thu_lai(exc):
                time.sleep(2.0 * (2 ** lan))  # 2s, 4s, ...
                continue
            break

    raise RuntimeError(f"Gọi Gemini thất bại: {loi_cuoi}") from loi_cuoi

PROMPT_SUA_OCR = (
    "Bạn là công cụ soát lỗi OCR tiếng Việt. Ảnh kèm theo là trang tài liệu; bên dưới là văn bản do Tesseract "
    "đọc từ ảnh đó, mỗi dòng có số thứ tự dạng 'số| nội dung'.\n"
    "Nhiệm vụ: nhìn ảnh và SỬA LỖI NHẬN DẠNG trong từng dòng (sai dấu, sai ký tự, dính/tách chữ, ký tự rác, "
    "chữ bị đọc thiếu). Quy tắc:\n"
    "1. Trả về đúng các số thứ tự đã cho, mỗi dòng một số, cùng định dạng 'số| nội dung đã sửa'. Dòng đúng rồi thì "
    "chép lại y nguyên.\n"
    "2. Chỉ sửa cho khớp với chữ in trong ảnh. Không sửa chính tả hay văn phong của bản gốc, không dịch, "
    "không giải thích, không dùng Markdown.\n"
    "3. Dòng chỉ toàn ký tự rác (không ứng với chữ nào trong ảnh) thì trả về 'số| ' (để trống).\n"
    "4. Nếu Tesseract BỎ SÓT hẳn một dòng có trong ảnh, thêm dòng đó ngay sau dòng đứng trước nó với số dạng "
    "'số+| nội dung' (ví dụ dòng sót sau dòng 12 là '12+| ...').\n"
    "5. Chỗ trong ảnh không đọc được thì giữ nguyên chữ Tesseract.\n\n"
    "Văn bản Tesseract:\n"
)


def sua_loi_ocr_bang_vlm(
    anh: np.ndarray,
    cac_dong: list[str],
    api_key: str | None = None,
    model_name: str = MODEL_MAC_DINH,
) -> list[tuple[str, str]]:
    """Nhờ Gemini soát văn bản Tesseract theo ảnh.

    Trả danh sách (mã dòng, văn bản đã sửa) theo thứ tự: mã '7' ứng với dòng thứ 7 (đánh số từ 1) của Tesseract,
    mã '7+' là dòng Tesseract bỏ sót, nằm sau dòng 7. Dòng Gemini không trả về thì giữ nguyên bản Tesseract.
    """
    if not cac_dong:
        return []
    van_ban = "\n".join(f"{i}| {d}" for i, d in enumerate(cac_dong, start=1))
    tra_ve = phan_tich_tai_lieu_vlm(anh, yeu_cau=PROMPT_SUA_OCR + van_ban, api_key=api_key, model_name=model_name)
    return phan_tich_ket_qua_sua(tra_ve, cac_dong)


def phan_tich_ket_qua_sua(tra_ve: str, cac_dong: list[str]) -> list[tuple[str, str]]:
    """Đọc đầu ra dạng 'số| nội dung' / 'số+| nội dung' thành danh sách theo đúng thứ tự dòng Tesseract."""
    import re

    da_sua: dict[int, str] = {}
    them_sau: dict[int, list[str]] = {}
    mau = re.compile(r"^\s*(\d+)(\+?)\s*[|｜]\s?(.*)$")
    for dong in tra_ve.splitlines():
        m = mau.match(dong)
        if not m:
            continue
        so, cong, noi_dung = int(m.group(1)), m.group(2), m.group(3).rstrip()
        if not 0 <= so <= len(cac_dong):
            continue
        if cong:
            them_sau.setdefault(so, []).append(noi_dung)
        elif 1 <= so and so not in da_sua:
            da_sua[so] = noi_dung
    kq: list[tuple[str, str]] = [("0+", d) for d in them_sau.get(0, [])]
    for i, goc in enumerate(cac_dong, start=1):
        kq.append((str(i), da_sua.get(i, goc)))
        kq.extend((f"{i}+", d) for d in them_sau.get(i, []))
    return kq