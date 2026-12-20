from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

# Tesseract đọc tốt khi chữ cao khoảng 20-30 px. Ảnh có cạnh dài nhỏ hơn mức này
# sẽ được phóng to (nội suy cubic) trước khi OCR, rồi quy tọa độ khung về ảnh gốc.
CANH_DAI_MUC_TIEU = 2000
HE_SO_PHONG_TO_TOI_DA = 3.0


def _tim_tesseract() -> str:
    """Tìm Tesseract trên Windows hoặc hệ điều hành hiện tại."""
    candidates = [
        os.getenv("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError(
        "Không tìm thấy Tesseract. Hãy cài Tesseract OCR 5 hoặc đặt biến "
        "môi trường TESSERACT_CMD trỏ tới tesseract.exe."
    )


@lru_cache(maxsize=1)
def _tai_tesseract():
    try:
        import pytesseract
        from pytesseract import Output
    except ImportError as exc:
        raise ImportError(
            "Chưa cài pytesseract. Hãy chạy: python -m pip install pytesseract"
        ) from exc

    pytesseract.pytesseract.tesseract_cmd = _tim_tesseract()

    try:
        langs = set(pytesseract.get_languages(config=""))
    except Exception as exc:
        raise RuntimeError(
            "Không đọc được dữ liệu ngôn ngữ của Tesseract. "
            "Hãy kiểm tra thư mục tessdata."
        ) from exc

    required = {"vie", "eng"}
    missing = required - langs
    if missing:
        raise RuntimeError(
            "Tesseract đang thiếu dữ liệu ngôn ngữ: "
            + ", ".join(sorted(missing))
            + ". Hãy cài vie.traineddata và eng.traineddata."
        )
    return pytesseract, Output


def _chuan_hoa_anh(anh: np.ndarray) -> np.ndarray:
    if anh is None or not isinstance(anh, np.ndarray) or anh.size == 0:
        raise ValueError("Ảnh đầu vào OCR không hợp lệ.")
    if anh.ndim == 2:
        return anh
    if anh.ndim == 3 and anh.shape[2] == 4:
        return cv2.cvtColor(anh, cv2.COLOR_BGRA2BGR)
    if anh.ndim == 3 and anh.shape[2] == 3:
        return anh
    raise ValueError("Định dạng ảnh không được hỗ trợ.")


def _he_so_phong_to(anh: np.ndarray) -> float:
    canh_dai = max(anh.shape[:2])
    if canh_dai >= CANH_DAI_MUC_TIEU:
        return 1.0
    return float(min(HE_SO_PHONG_TO_TOI_DA, CANH_DAI_MUC_TIEU / float(canh_dai)))


def nhan_dien_van_ban(
    anh: np.ndarray,
    ngon_ngu: str = "vie+eng",
    psm: int = 3,
    chi_tiet: bool = False,
    phong_to_tu_dong: bool = True,
) -> list[dict]:
    """
    Nhận diện văn bản bằng Tesseract 5.

    Mỗi phần tử là một dòng/vùng văn bản, gồm box 4 góc (theo tọa độ ảnh đầu vào),
    text và confidence (0-1). Thứ tự kết quả giữ đúng thứ tự đọc do Tesseract
    trả về (block -> paragraph -> line), không sắp xếp lại theo tọa độ để tránh
    trộn dòng giữa các cột.

    PSM 3 phù hợp bố cục trang tổng quát; PSM 6 với trang một cột, PSM 11 với bố cục rời rạc.
    Ảnh nhỏ được phóng to tự động (tắt bằng phong_to_tu_dong=False).
    """
    anh = _chuan_hoa_anh(anh)
    pytesseract, Output = _tai_tesseract()

    he_so = _he_so_phong_to(anh) if phong_to_tu_dong else 1.0
    anh_ocr = anh
    if he_so > 1.0:
        anh_ocr = cv2.resize(anh, None, fx=he_so, fy=he_so, interpolation=cv2.INTER_CUBIC)

    # Tesseract nhận ảnh RGB; OpenCV đang giữ ảnh BGR.
    if anh_ocr.ndim == 2:
        anh_rgb = cv2.cvtColor(anh_ocr, cv2.COLOR_GRAY2RGB)
    else:
        anh_rgb = cv2.cvtColor(anh_ocr, cv2.COLOR_BGR2RGB)

    config = f"--oem 1 --psm {int(psm)}"
    data = pytesseract.image_to_data(
        anh_rgb,
        lang=ngon_ngu,
        config=config,
        output_type=Output.DICT,
    )

    # dict giữ thứ tự chèn nên các dòng nằm đúng thứ tự đọc của Tesseract
    groups: dict[tuple[int, int, int], list[dict]] = {}
    count = len(data.get("text", []))
    for i in range(count):
        word = str(data["text"][i]).strip()
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if not word or conf < 0:
            continue

        key = (
            int(data["block_num"][i]),
            int(data["par_num"][i]),
            int(data["line_num"][i]),
        )
        x = int(data["left"][i])
        y = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])
        if w <= 0 or h <= 0:
            continue

        groups.setdefault(key, []).append(
            {"text": word, "conf": conf, "x": x, "y": y, "w": w, "h": h}
        )

    regions = []
    for words in groups.values():
        words.sort(key=lambda item: item["x"])
        text = " ".join(item["text"] for item in words).strip()
        if not text:
            continue

        x1 = min(item["x"] for item in words) / he_so
        y1 = min(item["y"] for item in words) / he_so
        x2 = max(item["x"] + item["w"] for item in words) / he_so
        y2 = max(item["y"] + item["h"] for item in words) / he_so
        x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
        confidence = sum(item["conf"] for item in words) / len(words)

        regions.append(
            {
                "box": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                "text": text,
                "confidence": round(confidence / 100.0, 4),
            }
        )
    return regions


def ve_khung_ocr(anh: np.ndarray, ket_qua: list[dict]) -> np.ndarray:
    """Vẽ khung bao OCR lên bản sao ảnh; không làm thay đổi ảnh đầu vào."""
    anh = _chuan_hoa_anh(anh)
    if anh.ndim == 2:
        result = cv2.cvtColor(anh, cv2.COLOR_GRAY2BGR)
    else:
        result = anh.copy()

    for index, item in enumerate(ket_qua, start=1):
        polygon = np.asarray(item["box"], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(result, [polygon], True, (40, 120, 245), 2)
        x, y = polygon.reshape(-1, 2)[0]
        cv2.putText(
            result,
            str(index),
            (int(x), max(18, int(y) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 120, 245),
            2,
            cv2.LINE_AA,
        )
    return result