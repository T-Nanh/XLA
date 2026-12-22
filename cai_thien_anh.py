from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import cv2
import numpy as np


CheDoAnh = Literal["mau", "xam", "den_trang", "scan"]
PhuongPhapNhiPhan = Literal["adaptive", "otsu"]

CANH_DAI_TOI_THIEU_DE_MEDIAN = 1200  # px; ảnh nhỏ hơn thì bỏ qua median filter


@dataclass
class CauHinhCaiThien:
    che_do: CheDoAnh = "xam"
    do_sang: float = 0.0          # Khoảng gợi ý: -100.0 đến +100.0
    tuong_phan: float = 0.0       # Khoảng gợi ý: -100 đến +100 (0 = giữ nguyên; không tác dụng ở chế độ đen trắng)
    do_net: float = 1.0           # Khoảng gợi ý: 0.0 đến 3.0 (0 = tắt unsharp masking)
    muc_nguong: int = 10          # Dùng cho chế độ đen trắng (offset C hoặc điều chỉnh ngưỡng)
    phuong_phap_bin: PhuongPhapNhiPhan = "adaptive"
    kich_thuoc_nen: int | None = None  # None = tự động theo kích thước ảnh (~1/20 cạnh ngắn, tối thiểu 51)
    dung_closing_nen: bool = False
    dien_tich_nho_toi_thieu: int = -1  # Loại đốm đen nhỏ hơn mức này (pixel); -1 = tự động theo cỡ ảnh

    def sang_dict(self) -> dict:
        return asdict(self)


def _lam_le_kernel(kich_thuoc: int, toi_thieu: int = 3) -> int:
    k = max(toi_thieu, int(kich_thuoc))
    return k if k % 2 == 1 else k + 1


def tinh_kich_thuoc_nen_tu_dong(chieu_cao: int, chieu_rong: int) -> int:
    """Kernel ước lượng nền ~ 1/20 cạnh ngắn, tối thiểu 51, luôn lẻ."""
    return _lam_le_kernel(max(51, min(chieu_cao, chieu_rong) // 20))


def chuan_hoa_nen_khu_bong(
    anh_bgr: np.ndarray,
    kich_thuoc_nen: int | None = None,
    dung_closing: bool = False,
) -> np.ndarray:
    """Bước 1: Chuẩn hóa nền (Gaussian lớn hoặc Closing, rồi chia ảnh cho nền) để khử bóng."""
    if anh_bgr is None or anh_bgr.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")

    if kich_thuoc_nen is None:
        kich_thuoc_nen = tinh_kich_thuoc_nen_tu_dong(*anh_bgr.shape[:2])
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
    """Bước 2: Median Filter 3x3 khử nhiễu (chỉ ảnh lớn), Unsharp Masking tăng nét và chỉnh độ sáng."""
    if anh is None or anh.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")

    # Median 3x3 xóa luôn nét chữ mảnh (~1 px) ở ảnh nhỏ, nên chỉ áp dụng cho ảnh đủ lớn.
    if max(anh.shape[:2]) >= CANH_DAI_TOI_THIEU_DE_MEDIAN:
        da_khu_nhieu = cv2.medianBlur(anh, 3)
    else:
        da_khu_nhieu = anh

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
    """Loại các đốm đen nhỏ hơn dien_tich_toi_thieu pixel trên ảnh nhị phân (chữ đen = 0, nền trắng = 255)."""
    if dien_tich_toi_thieu <= 1:
        return anh_nhi_phan
    so, nhan, thong_ke, _ = cv2.connectedComponentsWithStats((anh_nhi_phan == 0).astype(np.uint8), connectivity=8)
    giu = thong_ke[:, cv2.CC_STAT_AREA] >= dien_tich_toi_thieu
    giu[0] = False  # nhãn 0 là nền
    return np.where(giu[nhan], 0, 255).astype(np.uint8)


def nhi_phan_tai_lieu(anh_bgr: np.ndarray, cfg: "CauHinhCaiThien") -> np.ndarray:
    """Ảnh 2 màu đen/trắng.

    Đặt ngưỡng trên ảnh ĐÃ qua bước scan (nền trắng đều, hết bóng/ám màu) thay vì ảnh chụp: cùng một ngưỡng
    đúng cho cả trang, nên dấu thanh và nét mảnh không bị mất ở vùng tối, nền không loang đen ở vùng bóng.
    Không dùng phép mở/đóng (xóa nét mảnh, dính chữ); chỉ bỏ đốm lẻ rất nhỏ, ngưỡng tự tính theo cỡ ảnh.
    muc_nguong (mặc định 10): Adaptive = hằng số C (cao hơn -> ít đen hơn); Otsu = dịch ngưỡng (cao hơn -> đậm hơn).
    """
    anh_scan = anh_kieu_scan(anh_bgr, do_net=0.0, do_sang=cfg.do_sang)
    cao, rong = anh_scan.shape
    if cfg.phuong_phap_bin == "otsu":
        nguong, _ = cv2.threshold(anh_scan, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # nền đã trắng tuyệt đối nên Otsu rơi thấp, bỏ mất mép chữ (xám): nâng thêm 18 để nét đủ dày
        nguong = float(np.clip(nguong + 18.0 + (cfg.muc_nguong - 10) * 4.0, 20, 245))
        _, nhi_phan = cv2.threshold(anh_scan, nguong, 255, cv2.THRESH_BINARY)
    else:
        khoi = _lam_le_kernel(max(15, min(cao, rong) // 40))
        nhi_phan = cv2.adaptiveThreshold(
            anh_scan, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, khoi, float(cfg.muc_nguong)
        )
        # trên nền đã trắng tuyệt đối, điểm sáng gần trắng không thể là chữ (tránh nhiễu nền thành chấm đen)
        nhi_phan[anh_scan >= 235] = 255
    toi_thieu = cfg.dien_tich_nho_toi_thieu
    if toi_thieu < 0:  # tự động: đốm nhỏ hơn ~ (1/600 cạnh ngắn)^2, tối thiểu 2 px -> vẫn giữ dấu chấm, dấu hỏi
        toi_thieu = max(2, int(round((min(cao, rong) / 600.0) ** 2)))
    return loai_thanh_phan_nho(nhi_phan, dien_tich_toi_thieu=toi_thieu)


def _bo_mang_co_chu(mang: np.ndarray, ti_le: np.ndarray, k: int) -> np.ndarray:
    """Bỏ khỏi mặt nạ "nền bàn" những mảng có nét chữ: đó là giấy nằm trong bóng đổ, xóa đi là mất nội dung.

    ti_le = ảnh / nền (đã khử bóng), nên nét mực trong bóng vẫn thấp như ngoài sáng; vân gỗ, vân đá nhạt hơn nhiều.
    Khi không chắc thì giữ: còn sót chút nền bàn đỡ hại hơn mất chữ.
    """
    so, nhan, tk, _ = cv2.connectedComponentsWithStats(mang, connectivity=8)
    if so < 2:
        return mang
    # bỏ dải sát ranh giới mảng: chênh sáng giấy/bàn ở đó sinh vệt tối giả
    trong = cv2.erode(mang, np.ones((int(1.5 * k) | 1,) * 2, np.uint8))
    muc = ((ti_le < 0.62) & (trong > 0)).astype(np.uint8)
    so_m, nhan_m, tk_m, _ = cv2.connectedComponentsWithStats(muc, connectivity=8)
    so_net = np.zeros(so, int)
    for i in range(1, so_m):
        x, y, w, h, dt = tk_m[i]
        co_chu_cai = max(5, 0.2 * k) <= h <= 1.6 * k and 2 <= w <= 4 * k and dt >= 8
        net_lon = max(w, h) > 1.6 * k and min(w, h) > 0.5 * k and dt < 0.35 * w * h  # chữ ký, chữ viết tay to
        if co_chu_cai or net_lon:
            vung = nhan_m[y:y + h, x:x + w] == i
            so_net[nhan[y:y + h, x:x + w][vung][0]] += 4 if net_lon else 1
    giu_lai = so_net >= 4
    giu_lai[0] = False
    return np.where(giu_lai[nhan], 0, mang).astype(np.uint8)


def _diem_trang_tu_dong(ti_le: np.ndarray) -> float:
    """Mức coi là nền trắng. Giấy sạch thì đặt sát nền để giữ nét mờ (chữ nhỏ, chụp xa); giấy nhiễu thì hạ xuống 0.88."""
    giay = ti_le[::3, ::3]
    giay = giay[giay > 0.85]
    if giay.size < 100:
        return 0.88
    giua = float(np.median(giay))
    lech = 1.4826 * float(np.median(np.abs(giay - giua)))
    return float(np.clip(giua - max(0.045, 4.0 * lech), 0.88, 0.93))


def _muc_den_cuc_bo(ti_le: np.ndarray, k: int, diem_trang: float) -> np.ndarray:
    """Mức "đen" của mực tại từng vùng (tỉ lệ so với nền giấy).

    Một mức chung cho cả trang bị kéo theo thứ đậm nhất trong khung (tiêu đề in đậm, nền bàn, vải sọc lọt vào), làm
    chữ nhỏ và nhạt chỉ ra màu xám, đứt nét. Lấy theo từng vùng thì chữ nào cũng được kéo về đen. Vùng không có mực
    (chênh so với nền quá ít) thì dùng mức chung để không khuếch đại nhiễu giấy.
    """
    cao, rong = ti_le.shape
    chung = min(float(np.percentile(ti_le, 0.5)), diem_trang - 0.2)
    he = max(1, k // 6)  # tính trên ảnh thu nhỏ theo giá trị nhỏ nhất: nhanh mà không mất nét mảnh
    lam_mo = cv2.GaussianBlur(ti_le, (3, 3), 0)  # điểm nhiễu lẻ không được tính là mực
    nho = cv2.erode(lam_mo, np.ones((he, he), np.uint8))[he // 2::he, he // 2::he]
    vung = max(3, int(round(2.5 * k / he))) | 1
    muc = cv2.erode(nho, np.ones((vung, vung), np.uint8))
    muc = cv2.GaussianBlur(muc, (0, 0), vung / 3.0)
    muc = cv2.resize(muc, (rong, cao), interpolation=cv2.INTER_LINEAR)
    # nét nhạt nhất còn coi là mực: 0.74 nền giấy; nhạt hơn nữa thì chuyển dần về mức chung
    tin = np.clip((0.80 - muc) / 0.08, 0.0, 1.0)
    # chừa một khoảng để thân nét đạt đen hẳn chứ không chỉ điểm tối nhất
    den = np.clip(muc + 0.25 * (diem_trang - muc), chung, diem_trang - 0.12)
    return (tin * den + (1.0 - tin) * chung).astype(np.float32)


def anh_kieu_scan(anh_bgr: np.ndarray, do_net: float = 1.0, do_sang: float = 0.0, muc_dam: int = 10) -> np.ndarray:
    """Ảnh xám kiểu máy scan: nền trắng tinh, chữ đen rõ, không ám màu/bóng.

    1. Ước lượng nền giấy bằng phép đóng (xóa chữ tối) rồi làm mờ; chia ảnh cho nền -> nền ~1.0, bóng đổ bị khử.
    2. Kéo mức: giá trị >= điểm trắng (0.88..0.93 nền tùy độ nhiễu giấy, chỉnh bằng do_sang) thành trắng; điểm đen lấy theo nét chữ
       đậm nhất Ở TỪNG VÙNG, nên chữ nhỏ, chữ nhạt vẫn thành đen (xem _muc_den_cuc_bo).
    3. Unsharp nhẹ cho nét chữ sắc.
    muc_dam (2..30, mặc định 10): càng cao chữ càng đậm.
    """
    xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY) if anh_bgr.ndim == 3 else anh_bgr.copy()
    cao, rong = xam.shape
    k = _lam_le_kernel(max(15, min(cao, rong) // 40))
    nen = cv2.morphologyEx(xam, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    nen = cv2.GaussianBlur(nen, (0, 0), sigmaX=k / 2.0).astype(np.float32)
    ti_le = xam.astype(np.float32) / np.maximum(nen, 1.0)

    diem_trang = float(np.clip(_diem_trang_tu_dong(ti_le) - float(do_sang) / 500.0, 0.6, 0.97))
    diem_den = _muc_den_cuc_bo(ti_le, k, diem_trang)
    keo = np.clip((ti_le - diem_den) / (diem_trang - diem_den), 0.0, 1.0)
    keo = keo ** (1.0 + (int(muc_dam) - 10) / 20.0)  # muc_dam > 10: chữ đậm hơn
    ket_qua = (keo * 255.0).astype(np.uint8)

    # nền bàn còn lọt vào khung (mép tờ bị cắt, tờ bị che): vùng có nền tối hẳn so với giấy VÀ dính ra mép ảnh
    # thì làm trắng, trừ mảng có chữ (giấy nằm trong bóng đổ, xem _bo_mang_co_chu).
    muc_giay = float(np.percentile(nen, 90))
    toi = (nen < 0.68 * muc_giay).astype(np.uint8)
    if toi.any():
        # phần đã tô trắng (ngoài ảnh / bị che) cũng tính là "mép": mảng nền nằm kẹp trong đó vẫn bị làm trắng
        lien_mep = toi | (xam >= 254).astype(np.uint8)
        so, nhan, _, _ = cv2.connectedComponentsWithStats(lien_mep, connectivity=8)
        cham_mep = np.unique(np.concatenate([nhan[0], nhan[-1], nhan[:, 0], nhan[:, -1]]))
        cham_mep = cham_mep[cham_mep > 0]
        nen_ban = np.isin(nhan, cham_mep) & (toi > 0) if len(cham_mep) else np.zeros(toi.shape, bool)
        # mảng nền RẤT tối (< 55% mức giấy) nằm lọt giữa vẫn là nền bàn (bóng đổ trên giấy hiếm khi tối đến vậy)
        if len(cham_mep):
            nen_ban |= nen < 0.55 * muc_giay
        # bóng đổ chạm mép giấy cũng tối và dính mép: mảng nào có nét chữ thì là giấy, tuyệt đối không xóa
        nen_ban = _bo_mang_co_chu(nen_ban.astype(np.uint8), ti_le, k)
        if nen_ban.any():
            giu = (toi > 0) & (nen_ban == 0)
            nen_ban = cv2.dilate(nen_ban, cv2.getStructuringElement(cv2.MORPH_RECT, (k // 2 | 1,) * 2))
            ket_qua[(nen_ban > 0) & ~giu] = 255
    if do_net > 0:
        mo = cv2.GaussianBlur(ket_qua, (0, 0), sigmaX=1.0)
        ket_qua = cv2.addWeighted(ket_qua, 1.0 + 0.5 * float(do_net), mo, -0.5 * float(do_net), 0.0)
    return ket_qua


def chinh_tuong_phan(anh: np.ndarray, tuong_phan: float = 0.0) -> np.ndarray:
    """Tăng/giảm tương phản quanh mức xám giữa: +100 = gấp đôi độ chênh sáng, -100 = còn một nửa."""
    if abs(tuong_phan) < 1e-6:
        return anh
    he_so = 2.0 ** (float(np.clip(tuong_phan, -100, 100)) / 100.0)
    bang = np.clip((np.arange(256, dtype=np.float32) - 128.0) * he_so + 128.0, 0, 255).round().astype(np.uint8)
    return cv2.LUT(anh, bang)


def cai_thien_chat_luong_tai_lieu(
    anh_bgr: np.ndarray,
    cau_hinh: CauHinhCaiThien | None = None,
) -> np.ndarray:
    """Pipeline cải thiện chất lượng tài liệu, rồi chỉnh tương phản (ảnh đen trắng chỉ có 2 mức nên bỏ qua)."""
    cfg = cau_hinh or CauHinhCaiThien()
    ket_qua = _cai_thien_theo_che_do(anh_bgr, cfg)
    return ket_qua if cfg.che_do == "den_trang" else chinh_tuong_phan(ket_qua, cfg.tuong_phan)


def _cai_thien_theo_che_do(anh_bgr: np.ndarray, cfg: CauHinhCaiThien) -> np.ndarray:
    if cfg.che_do == "scan":
        # có pipeline riêng: chuẩn hóa nền mạnh hơn và kéo nền về trắng tuyệt đối
        return anh_kieu_scan(anh_bgr, do_net=cfg.do_net, do_sang=cfg.do_sang, muc_dam=cfg.muc_nguong)
    if cfg.che_do == "den_trang":
        return nhi_phan_tai_lieu(anh_bgr, cfg)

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
        return nhi_phan_tai_lieu(anh_bgr, cfg)

    raise ValueError(f"Chế độ không hỗ trợ: {che_do}")