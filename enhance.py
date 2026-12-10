from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import cv2
import numpy as np


CheDoAnh = Literal["mau", "xam", "den_trang"]
PhuongPhapNhiPhan = Literal["adaptive", "otsu"]


@dataclass
class CauHinhCaiThien:
    che_do: CheDoAnh = "xam"
    do_sang: float = 0.0          # Khoảng gợi ý: -100.0 đến +100.0
    do_net: float = 1.0           # Khoảng gợi ý: 0.0 đến 3.0 (0 = tắt unsharp masking)
    muc_nguong: int = 10          # Dùng cho chế độ đen trắng (offset C hoặc điều chỉnh ngưỡng)
    phuong_phap_bin: PhuongPhapNhiPhan = "adaptive"
    kich_thuoc_nen: int = 51      # Kernel lẻ lớn để ước lượng nền
    dung_closing_nen: bool = False
    dien_tich_nho_toi_thieu: int = 25  # Loại thành phần liên thông nhỏ (pixel)

    def sang_dict(self) -> dict:
        return asdict(self)


def _lam_le_kernel(kich_thuoc: int, toi_thieu: int = 3) -> int:
    k = max(toi_thieu, int(kich_thuoc))
    return k if k % 2 == 1 else k + 1


def chuan_hoa_nen_khu_bong(
    anh_bgr: np.ndarray,
    kich_thuoc_nen: int = 51,
    dung_closing: bool = False,
) -> np.ndarray:
    """Bước 1: Chuẩn hóa nền (Gaussian lớn hoặc Closing, rồi chia ảnh cho nền) để khử bóng."""
    if anh_bgr is None or anh_bgr.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")

    k = _lam_le_kernel(kich_thuoc_nen, toi_thieu=15)
    anh_f32 = anh_bgr.astype(np.float32)

    if anh_bgr.ndim == 2:
        if dung_closing:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            nen = cv2.morphologyEx(anh_bgr, cv2.MORPH_CLOSE, kernel).astype(np.float32)
            nen = cv2.GaussianBlur(nen, (k, k), 0)
        else:
            nen = cv2.GaussianBlur(anh_f32, (k, k), 0)

        nen = np.maximum(nen, 1.0)
        ti_le = anh_f32 / nen
        chuan_vi_nen = float(np.percentile(nen, 85))
        ket_qua = np.clip(ti_le * chuan_vi_nen, 0, 255).astype(np.uint8)
        return ket_qua

    # Ảnh màu BGR: chuẩn hóa trên kênh độ sáng (L của LAB) để giữ màu mực tự nhiên
    anh_lab = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    kenh_l = anh_lab[:, :, 0]

    if dung_closing:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        nen_l = cv2.morphologyEx(kenh_l.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(np.float32)
        nen_l = cv2.GaussianBlur(nen_l, (k, k), 0)
    else:
        nen_l = cv2.GaussianBlur(kenh_l, (k, k), 0)

    nen_l = np.maximum(nen_l, 1.0)
    # Đưa vùng nền về mức sáng cao (~235) để nền giấy sáng sạch và giữ sắc độ mực
    muc_nen_dich = 235.0
    kenh_l_moi = np.clip((kenh_l / nen_l) * muc_nen_dich, 0, 255)
    anh_lab[:, :, 0] = kenh_l_moi
    return cv2.cvtColor(anh_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def khu_nhieu_va_tang_net(
    anh: np.ndarray,
    do_net: float = 1.0,
    do_sang: float = 0.0,
) -> np.ndarray:
    """Bước 2: Median Filter 3x3 khử nhiễu, Unsharp Masking tăng nét và chỉnh độ sáng."""
    if anh is None or anh.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")

    da_khu_nhieu = cv2.medianBlur(anh, 3)

    if do_net > 0:
        anh_mo = cv2.GaussianBlur(da_khu_nhieu, (0, 0), sigmaX=1.2)
        # Unsharp masking: I_sharp = I + amount * (I - I_blur)
        anh_net = cv2.addWeighted(
            da_khu_nhieu,
            1.0 + float(do_net),
            anh_mo,
            -float(do_net),
            0.0,
        )
    else:
        anh_net = da_khu_nhieu

    if abs(do_sang) > 1e-6:
        anh_net = np.clip(anh_net.astype(np.float32) + float(do_sang), 0, 255).astype(np.uint8)

    return anh_net


def loai_thanh_phan_nho(
    anh_nhi_phan: np.ndarray,
    dien_tich_toi_thieu: int = 25,
) -> np.ndarray:
    """Loại bỏ các thành phần liên thông nhỏ (đốm nhiễu) trên ảnh nhị phân (chữ đen = 0, nền trắng = 255)."""
    if dien_tich_toi_thieu <= 0:
        return anh_nhi_phan

    # Chuyển về dạng foreground trắng (255) để đếm thành phần liên thông của nét chữ/vệt bẩn
    fg_trang = (anh_nhi_phan == 0).astype(np.uint8)
    so_luong, nhan, thong_ke, _ = cv2.connectedComponentsWithStats(fg_trang, connectivity=8)

    fg_sach = np.zeros_like(fg_trang)
    for idx in range(1, so_luong):
        dien_tich = int(thong_ke[idx, cv2.CC_STAT_AREA])
        if dien_tich >= dien_tich_toi_thieu:
            fg_sach[nhan == idx] = 255

    return np.where(fg_sach > 0, 0, 255).astype(np.uint8)


def cai_thien_chat_luong_tai_lieu(
    anh_bgr: np.ndarray,
    cau_hinh: CauHinhCaiThien | None = None,
) -> np.ndarray:
    """Thực thi đầy đủ pipeline cải thiện chất lượng tài liệu (1 -> 4)."""
    cfg = cau_hinh or CauHinhCaiThien()

    # 1. Chuẩn hóa nền khử bóng
    anh_sach_nen = chuan_hoa_nen_khu_bong(
        anh_bgr,
        kich_thuoc_nen=cfg.kich_thuoc_nen,
        dung_closing=cfg.dung_closing_nen,
    )

    # 2. Median Filter 3x3 + Unsharp Masking + Độ sáng
    anh_xu_ly = khu_nhieu_va_tang_net(
        anh_sach_nen,
        do_net=cfg.do_net,
        do_sang=cfg.do_sang,
    )

    che_do: CheDoAnh = cfg.che_do
    if che_do == "mau":
        # Giữ ảnh màu BGR với nền sáng và giữ màu mực
        return anh_xu_ly if anh_xu_ly.ndim == 3 else cv2.cvtColor(anh_xu_ly, cv2.COLOR_GRAY2BGR)

    anh_xam = (
        cv2.cvtColor(anh_xu_ly, cv2.COLOR_BGR2GRAY)
        if anh_xu_ly.ndim == 3
        else anh_xu_ly.copy()
    )

    if che_do == "xam":
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(anh_xam)

    if che_do == "den_trang":
        if cfg.phuong_phap_bin == "otsu":
            # Điều chỉnh mức ngưỡng Otsu bằng tham số muc_nguong (mặc định 10 -> offset 0)
            nguong_otsu, _ = cv2.threshold(
                anh_xam, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            nguong_ap_dung = float(np.clip(nguong_otsu + (cfg.muc_nguong - 10) * 2.0, 10, 245))
            _, nhi_phan = cv2.threshold(anh_xam, nguong_ap_dung, 255, cv2.THRESH_BINARY)
        else:
            # Adaptive Threshold: muc_nguong đóng vai trò hằng số C (thường 2..25)
            nhi_phan = cv2.adaptiveThreshold(
                anh_xam,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=31,
                C=float(cfg.muc_nguong),
            )

        # Opening / Closing nhẹ trên vùng chữ đen (0) và nền trắng (255)
        hat_nhan_nho = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        nhi_phan = cv2.morphologyEx(nhi_phan, cv2.MORPH_OPEN, hat_nhan_nho, iterations=1)
        nhi_phan = cv2.morphologyEx(nhi_phan, cv2.MORPH_CLOSE, hat_nhan_nho, iterations=1)

        # Loại bỏ thành phần liên thông nhỏ
        nhi_phan = loai_thanh_phan_nho(nhi_phan, dien_tich_toi_thieu=cfg.dien_tich_nho_toi_thieu)
        return nhi_phan

    raise ValueError(f"Chế độ không hỗ trợ: {che_do}")