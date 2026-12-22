"""Lưu tài liệu đã quét vào một thư mục cố định, ghi nhật ký lỗi và tạo PDF có kiểm tra.

Thư mục mặc định: `tai_lieu_da_quet/` cạnh mã nguồn. Đổi bằng biến môi trường THU_MUC_LUU.

    tai_lieu_da_quet/
      2026-12-22/
        IMG_0123_a1b2c3d4/      # một ảnh gốc = một thư mục; chỉnh lại thì ghi đè bản cũ
          scan.jpg  scan.pdf  van_ban.txt
      hang_loat_20261222_101500/
        ket_qua.xlsx  001_IMG_0123/to_1.jpg ...
      nhat_ky_loi.log
"""
from __future__ import annotations

import io
import logging
import os
import zipfile
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TEN_NHAT_KY = "nhat_ky_loi.log"


class LoiTaoPDF(RuntimeError):
    """Không tạo được PDF; thông báo đã viết cho người dùng đọc."""


def thu_muc_luu() -> Path:
    return Path(os.getenv("THU_MUC_LUU") or Path(__file__).with_name("tai_lieu_da_quet"))


# ------------------------------------------------------------------ nhật ký lỗi
def _logger() -> logging.Logger:
    log = logging.getLogger("sds")
    duong_dan = str((thu_muc_luu() / TEN_NHAT_KY).resolve())
    if getattr(log, "_duong_dan", None) != duong_dan:
        for h in list(log.handlers):
            log.removeHandler(h)
            h.close()
        Path(duong_dan).parent.mkdir(parents=True, exist_ok=True)
        h = RotatingFileHandler(duong_dan, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
        log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
        log._duong_dan = duong_dan  # type: ignore[attr-defined]
    return log


def ghi_loi(buoc: str, loi: BaseException | str, tep: str = "", canh_bao: bool = False) -> None:
    """Ghi một lỗi (kèm chi tiết kỹ thuật) vào nhật ký. Không bao giờ ném lỗi ra ngoài."""
    try:
        chi_tiet = f"{type(loi).__name__}: {loi}" if isinstance(loi, BaseException) else str(loi)
        dong = f"{buoc} | {tep or '-'} | {chi_tiet}"
        co_vet = isinstance(loi, BaseException) and loi.__traceback__ is not None and not canh_bao
        _logger().log(logging.WARNING if canh_bao else logging.ERROR, dong, exc_info=loi if co_vet else None)
    except Exception:  # noqa: BLE001  # ổ đĩa đầy / không có quyền ghi: app vẫn phải chạy
        pass


def doc_nhat_ky(so_ky_tu: int = 20000) -> str:
    try:
        return (thu_muc_luu() / TEN_NHAT_KY).read_text(encoding="utf-8")[-so_ky_tu:]
    except OSError:
        return ""


# ------------------------------------------------------------------ PDF
def tao_pdf(cac_anh: list[np.ndarray], dpi: int = 150) -> bytes:
    """Mỗi ảnh (BGR hoặc xám) một trang. Lỗi thì ném LoiTaoPDF."""
    if not cac_anh:
        raise LoiTaoPDF("không có trang nào để đưa vào PDF")
    try:
        trang = [
            Image.fromarray(a) if a.ndim == 2 else Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
            for a in cac_anh
        ]
        bo_dem = io.BytesIO()
        trang[0].save(bo_dem, format="PDF", resolution=dpi, save_all=True, append_images=trang[1:])
        du_lieu = bo_dem.getvalue()
    except MemoryError as loi:
        raise LoiTaoPDF("không đủ bộ nhớ, hãy thử ảnh nhỏ hơn hoặc ít trang hơn") from loi
    except Exception as loi:  # noqa: BLE001
        raise LoiTaoPDF(f"{type(loi).__name__}: {loi}") from loi
    if not du_lieu.startswith(b"%PDF") or b"%%EOF" not in du_lieu[-1024:]:
        raise LoiTaoPDF("tệp PDF tạo ra không hoàn chỉnh")
    return du_lieu


# ------------------------------------------------------------------ lưu tệp
def ten_an_toan(ten: str) -> str:
    goc = Path(ten.replace("\\", "/")).stem
    sach = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in goc).strip("._")
    return sach[:60] or "anh"


def thu_muc_cho_anh(ten_anh: str, ma_anh: str, ngay: datetime | None = None) -> Path:
    """Thư mục riêng của một ảnh gốc: theo ngày, tên ảnh và mã nội dung (hai ảnh trùng tên không đè nhau)."""
    return thu_muc_luu() / (ngay or datetime.now()).strftime("%Y-%m-%d") / f"{ten_an_toan(ten_anh)}_{ma_anh[:8]}"


def ghi_tep(duong_dan: Path, du_lieu: bytes) -> Path:
    """Ghi qua tệp tạm rồi đổi tên, để mất điện hay đầy đĩa giữa chừng không làm hỏng bản đã lưu."""
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    tam = duong_dan.with_name(duong_dan.name + ".tam")
    try:
        tam.write_bytes(du_lieu)
        os.replace(tam, duong_dan)
    finally:
        tam.unlink(missing_ok=True)
    return duong_dan


def luu_hang_loat(tep_zip: bytes, luc: datetime | None = None) -> Path:
    """Giải nén kết quả hàng loạt (hang_loat.tao_zip) vào một thư mục mới."""
    goc = thu_muc_luu() / f"hang_loat_{(luc or datetime.now()).strftime('%Y%m%d_%H%M%S')}"
    dich, so = goc, 2
    while dich.exists():
        dich, so = goc.with_name(f"{goc.name}_{so}"), so + 1
    dich.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(tep_zip)) as z:
        z.extractall(dich)
    return dich
