"""Module phát hiện 4 góc tài liệu và nắn phẳng phối cảnh.

Quy trình xử lý ảnh 5 bước:
1. Resize ảnh về chiều cao khoảng 700px, lưu tỉ lệ để quy tọa độ về ảnh gốc.
2. Chuyển xám, Gaussian Blur, Canny Edge, Morphological Close (kèm phân vùng giấy chạm biên khi thiếu góc).
3. Tìm contour lớn nhất, dùng approxPolyDP ra tứ giác và sắp xếp 4 góc (hoặc ngoại suy góc bị khuất ngoài biên ảnh).
4. Kiểm tra độ tin cậy (diện tích > 20-30% ảnh, góc 60°-120°). Nếu không đạt hoặc ảnh thiếu góc thì
   ngoại suy an toàn / fallback giữ toàn ảnh tránh mất chữ và gắn cờ để người dùng tự chỉnh góc.
5. Nắn phẳng phối cảnh bằng getPerspectiveTransform và warpPerspective (hỗ trợ góc ngoài biên, bù nền trắng).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from io import BytesIO
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps


CHIEU_CAO_CHUAN = 700
TI_LE_DIEN_TICH_TOI_THIEU = 0.25
GOC_NOI_NHO_NHAT = 60.0
GOC_NOI_LON_NHAT = 120.0
TI_LE_MO_RONG_NGOAI_BIEN_TOI_DA = 1.5
MAU_NEN_MAC_DINH = (255, 255, 255)


@dataclass
class KetQuaPhatHien:
    """Kết quả phát hiện 4 góc tài liệu theo hệ tọa độ ảnh gốc."""

    bon_goc: list[list[float]]
    kich_thuoc_goc: dict[str, int]
    ti_le_quy_doi: dict[str, float]
    phuong_phap: str  # "tu_giac" | "ngoai_suy_goc" | "min_area_rect" | "toan_bo_anh"
    do_tin_cay: float
    ti_le_dien_tich: float
    cac_goc_noi: list[float]
    goc_nghieng_deskew: float | None = None
    thong_bao: str = ""
    thieu_goc: bool = False
    so_goc_ngoai_bien: int = 0
    can_chinh_thu_cong: bool = False
    canh_cham_bien: list[str] = field(default_factory=list)

    def sang_dict(self) -> dict:
        return asdict(self)


def giai_ma_anh(du_lieu_anh: bytes) -> np.ndarray:
    """Giải mã bytes ảnh (tôn trọng hướng EXIF) sang mảng BGR uint8 của OpenCV."""
    if not du_lieu_anh:
        raise ValueError("Dữ liệu ảnh trống.")
    try:
        with Image.open(BytesIO(du_lieu_anh)) as anh_pil:
            anh_da_xoay = ImageOps.exif_transpose(anh_pil)
            anh_rgb = anh_da_xoay.convert("RGB")
            mang_rgb = np.array(anh_rgb, dtype=np.uint8)
        return cv2.cvtColor(mang_rgb, cv2.COLOR_RGB2BGR)
    except Exception as loi:
        raise ValueError(f"Không thể đọc file ảnh hợp lệ: {loi}") from loi


def ma_hoa_anh(anh_bgr: np.ndarray, duoi_tep: str = ".png", chat_luong_jpeg: int = 95) -> bytes:
    """Mã hóa mảng ảnh BGR sang bytes PNG hoặc JPEG."""
    duoi_chuan = duoi_tep.lower() if duoi_tep.startswith(".") else f".{duoi_tep.lower()}"
    tham_so: list[int] = []
    if duoi_chuan in (".jpg", ".jpeg"):
        duoi_chuan = ".jpg"
        tham_so = [cv2.IMWRITE_JPEG_QUALITY, int(chat_luong_jpeg)]
    elif duoi_chuan != ".png":
        raise ValueError(f"Định dạng đầu ra không hỗ trợ: {duoi_tep}")

    thanh_cong, bo_dem = cv2.imencode(duoi_chuan, anh_bgr, tham_so)
    if not thanh_cong:
        raise RuntimeError("Lỗi khi mã hóa ảnh đầu ra.")
    return bo_dem.tobytes()


def thu_nho_anh_de_tim_goc(
    anh_bgr: np.ndarray,
    chieu_cao_muc_tieu: int = CHIEU_CAO_CHUAN,
) -> tuple[np.ndarray, float, float]:
    """Bước 1: Resize ảnh về chiều cao khoảng 700px và lưu tỉ lệ quy đổi về ảnh gốc."""
    if anh_bgr is None or anh_bgr.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")
    if chieu_cao_muc_tieu <= 0:
        raise ValueError("Chiều cao mục tiêu phải là số nguyên dương.")

    chieu_cao_goc, chieu_rong_goc = anh_bgr.shape[:2]
    if chieu_cao_goc <= 0 or chieu_rong_goc <= 0:
        raise ValueError("Kích thước ảnh không hợp lệ.")

    if chieu_cao_goc == chieu_cao_muc_tieu:
        return anh_bgr.copy(), 1.0, 1.0

    ti_le = chieu_cao_muc_tieu / float(chieu_cao_goc)
    chieu_cao_moi = int(chieu_cao_muc_tieu)
    chieu_rong_moi = max(1, int(round(chieu_rong_goc * ti_le)))

    noi_suy = cv2.INTER_AREA if chieu_cao_moi < chieu_cao_goc else cv2.INTER_LINEAR
    anh_resize = cv2.resize(anh_bgr, (chieu_rong_moi, chieu_cao_moi), interpolation=noi_suy)

    ti_le_x = chieu_rong_goc / float(chieu_rong_moi)
    ti_le_y = chieu_cao_goc / float(chieu_cao_moi)
    return anh_resize, ti_le_x, ti_le_y


def trich_xuat_bien_dong(
    anh_bgr: np.ndarray,
    nguong_canny_duoi: int | None = None,
    nguong_canny_tren: int | None = None,
    kich_thuoc_lam_mo: tuple[int, int] = (5, 5),
    kich_thuoc_close: tuple[int, int] = (5, 5),
    so_lan_close: int = 2,
) -> np.ndarray:
    """Bước 2: Chuyển xám, Gaussian Blur, Canny Edge, Morphological Close."""
    anh_xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY) if anh_bgr.ndim == 3 else anh_bgr.copy()
    anh_lam_mo = cv2.GaussianBlur(anh_xam, kich_thuoc_lam_mo, 0)

    if nguong_canny_duoi is None or nguong_canny_tren is None:
        gia_tri_trung_vi = float(np.median(anh_lam_mo))
        nguong_duoi = int(max(15, 0.66 * gia_tri_trung_vi))
        nguong_tren = int(min(255, max(nguong_duoi + 40, 1.33 * gia_tri_trung_vi)))
    else:
        nguong_duoi = int(np.clip(nguong_canny_duoi, 0, 255))
        nguong_tren = int(np.clip(nguong_canny_tren, 0, 255))
        if nguong_duoi >= nguong_tren:
            nguong_tren = min(255, nguong_duoi + 30)

    anh_bien = cv2.Canny(anh_lam_mo, nguong_duoi, nguong_tren)
    hat_nhan = cv2.getStructuringElement(cv2.MORPH_RECT, kich_thuoc_close)
    anh_bien_dong = cv2.morphologyEx(anh_bien, cv2.MORPH_CLOSE, hat_nhan, iterations=so_lan_close)
    return anh_bien_dong


def sap_xep_4_goc(danh_sach_diem: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Sắp xếp 4 đỉnh theo thứ tự chuẩn: [Trên-Trái, Trên-Phải, Dưới-Phải, Dưới-Trái]."""
    mang_diem = np.asarray(danh_sach_diem, dtype=np.float32).reshape(4, 2)
    tam_hinh_hoc = np.mean(mang_diem, axis=0)
    goc_cuc = np.arctan2(mang_diem[:, 1] - tam_hinh_hoc[1], mang_diem[:, 0] - tam_hinh_hoc[0])
    diem_theo_kim_dong_ho = mang_diem[np.argsort(goc_cuc)]

    vi_tri_tren_trai = int(np.argmin(diem_theo_kim_dong_ho[:, 0] + diem_theo_kim_dong_ho[:, 1]))
    diem_da_sap_xep = np.roll(diem_theo_kim_dong_ho, -vi_tri_tren_trai, axis=0)
    return diem_da_sap_xep.astype(np.float32)


def tinh_4_goc_noi(diem_da_sap_xep: np.ndarray) -> list[float]:
    """Tính 4 góc nội (đơn vị độ) tại 4 đỉnh của tứ giác."""
    mang_diem = np.asarray(diem_da_sap_xep, dtype=np.float64).reshape(4, 2)
    danh_sach_goc: list[float] = []
    for chi_so in range(4):
        diem_truoc = mang_diem[(chi_so - 1) % 4]
        diem_hien_tai = mang_diem[chi_so]
        diem_sau = mang_diem[(chi_so + 1) % 4]
        vector_1 = diem_truoc - diem_hien_tai
        vector_2 = diem_sau - diem_hien_tai
        mau_so = float(np.linalg.norm(vector_1) * np.linalg.norm(vector_2))
        if mau_so < 1e-6:
            return [0.0, 0.0, 0.0, 0.0]
        cos_goc = float(np.clip(np.dot(vector_1, vector_2) / mau_so, -1.0, 1.0))
        danh_sach_goc.append(round(float(np.degrees(np.arccos(cos_goc))), 2))
    return danh_sach_goc


def kiem_tra_do_tin_cay_tu_giac(
    diem_da_sap_xep: np.ndarray,
    dien_tich_anh: float,
    ti_le_dien_tich_toi_thieu: float = TI_LE_DIEN_TICH_TOI_THIEU,
    goc_nho_nhat: float = GOC_NOI_NHO_NHAT,
    goc_lon_nhat: float = GOC_NOI_LON_NHAT,
) -> tuple[bool, float, list[float]]:
    """Bước 4: Kiểm tra độ tin cậy (diện tích > 20-30% ảnh và 4 góc trong 60°-120°)."""
    if dien_tich_anh <= 0:
        return False, 0.0, [0.0, 0.0, 0.0, 0.0]

    da_giac = diem_da_sap_xep.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(da_giac):
        return False, 0.0, tinh_4_goc_noi(diem_da_sap_xep)

    dien_tich_tu_giac = float(cv2.contourArea(da_giac))
    ti_le_dien_tich = dien_tich_tu_giac / float(dien_tich_anh)
    cac_goc_noi = tinh_4_goc_noi(diem_da_sap_xep)

    dat_dien_tich = ti_le_dien_tich >= ti_le_dien_tich_toi_thieu
    dat_goc = all(goc_nho_nhat <= goc <= goc_lon_nhat for goc in cac_goc_noi)
    return (dat_dien_tich and dat_goc), ti_le_dien_tich, cac_goc_noi


def _quy_doi_va_kep_bien(
    diem_resize: np.ndarray,
    ti_le_x: float,
    ti_le_y: float,
    chieu_rong_goc: int,
    chieu_cao_goc: int,
    kep_trong_anh: bool = True,
) -> list[list[float]]:
    """Quy tọa độ từ ảnh resize về ảnh gốc (tùy chọn giữ ngoài biên nếu thiếu góc)."""
    diem_goc = diem_resize.astype(np.float64).copy()
    diem_goc[:, 0] *= ti_le_x
    diem_goc[:, 1] *= ti_le_y
    if kep_trong_anh:
        diem_goc[:, 0] = np.clip(diem_goc[:, 0], 0.0, float(chieu_rong_goc - 1))
        diem_goc[:, 1] = np.clip(diem_goc[:, 1], 0.0, float(chieu_cao_goc - 1))
    return [[round(float(x), 2), round(float(y), 2)] for x, y in diem_goc]


def dem_goc_ngoai_bien(
    bon_goc: Sequence[Sequence[float]] | np.ndarray,
    chieu_rong: int,
    chieu_cao: int,
    nguong_sai_so: float = 1.0,
) -> int:
    """Đếm số góc nằm ngoài (hoặc bị cắt sát) khung ảnh [0, W-1] x [0, H-1]."""
    mang = np.asarray(bon_goc, dtype=np.float64).reshape(-1, 2)
    so_luong = 0
    for x, y in mang:
        if (
            x < -nguong_sai_so
            or x > (chieu_rong - 1) + nguong_sai_so
            or y < -nguong_sai_so
            or y > (chieu_cao - 1) + nguong_sai_so
        ):
            so_luong += 1
    return so_luong


def _lay_4_goc_toan_anh(chieu_rong_goc: int, chieu_cao_goc: int) -> list[list[float]]:
    """Trả về 4 góc của toàn bộ ảnh gốc theo thứ tự [Trên-Trái, Trên-Phải, Dưới-Phải, Dưới-Trái]."""
    return [
        [0.0, 0.0],
        [float(chieu_rong_goc - 1), 0.0],
        [float(chieu_rong_goc - 1), float(chieu_cao_goc - 1)],
        [0.0, float(chieu_cao_goc - 1)],
    ]


def _phan_tich_canh_cham_bien(
    duong_bao: np.ndarray,
    chieu_rong: int,
    chieu_cao: int,
    nguong_bien: float = 4.0,
    do_dai_cham_toi_thieu: float = 12.0,
) -> list[str]:
    """Xác định các cạnh khung ảnh mà vùng giấy chạm hoặc vượt qua."""
    diem = duong_bao.reshape(-1, 2).astype(np.float64)
    if len(diem) == 0:
        return []

    canh_cham: list[str] = []
    tren = diem[diem[:, 1] <= nguong_bien]
    if len(tren) > 0 and (float(np.max(tren[:, 0]) - np.min(tren[:, 0])) >= do_dai_cham_toi_thieu or len(tren) >= 2):
        canh_cham.append("tren")

    phai = diem[diem[:, 0] >= (chieu_rong - 1) - nguong_bien]
    if len(phai) > 0 and (float(np.max(phai[:, 1]) - np.min(phai[:, 1])) >= do_dai_cham_toi_thieu or len(phai) >= 2):
        canh_cham.append("phai")

    duoi = diem[diem[:, 1] >= (chieu_cao - 1) - nguong_bien]
    if len(duoi) > 0 and (float(np.max(duoi[:, 0]) - np.min(duoi[:, 0])) >= do_dai_cham_toi_thieu or len(duoi) >= 2):
        canh_cham.append("duoi")

    trai = diem[diem[:, 0] <= nguong_bien]
    if len(trai) > 0 and (float(np.max(trai[:, 1]) - np.min(trai[:, 1])) >= do_dai_cham_toi_thieu or len(trai) >= 2):
        canh_cham.append("trai")

    return canh_cham


def _phan_vung_vung_giay(
    anh_bgr: np.ndarray,
    ti_le_dien_tich_toi_thieu: float,
) -> tuple[np.ndarray | None, float, list[str]]:
    """Phân vùng vùng giấy sáng bằng Otsu (kèm xóa chữ mảnh) và đệm viền để xử lý thiếu góc."""
    chieu_cao, chieu_rong = anh_bgr.shape[:2]
    dien_tich_anh = float(chieu_rong * chieu_cao)
    anh_xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY) if anh_bgr.ndim == 3 else anh_bgr.copy()
    # Đóng hình thái học trên ảnh xám giúp loại bỏ chữ/bảng tối mảnh để Otsu tách đúng giấy và nền sáng
    hat_nhan_xoa_chu = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    anh_khong_chu = cv2.morphologyEx(anh_xam, cv2.MORPH_CLOSE, hat_nhan_xoa_chu)
    anh_lam_mo = cv2.GaussianBlur(anh_khong_chu, (5, 5), 0)

    _, mat_na = cv2.threshold(anh_lam_mo, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hat_nhan = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mat_na = cv2.morphologyEx(mat_na, cv2.MORPH_CLOSE, hat_nhan, iterations=2)

    so_diem_sang = int(np.count_nonzero(mat_na == 255))
    so_diem_toi = int(mat_na.size - so_diem_sang)
    if so_diem_sang == 0:
        return None, 0.0, []

    if so_diem_toi > 0:
        trung_vi_sang = float(np.median(anh_lam_mo[mat_na == 255]))
        trung_vi_toi = float(np.median(anh_lam_mo[mat_na == 0]))
        if (trung_vi_sang - trung_vi_toi) < 22.0:
            return None, 0.0, []

    dem = 2
    mat_na_dem = cv2.copyMakeBorder(mat_na, dem, dem, dem, dem, cv2.BORDER_CONSTANT, value=0)
    cac_duong_bao, _ = cv2.findContours(mat_na_dem, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cac_duong_bao:
        return None, 0.0, []

    duong_bao_lon_nhat = max(cac_duong_bao, key=cv2.contourArea) - np.array([[[dem, dem]]])
    duong_bao_lon_nhat[:, :, 0] = np.clip(duong_bao_lon_nhat[:, :, 0], 0, chieu_rong - 1)
    duong_bao_lon_nhat[:, :, 1] = np.clip(duong_bao_lon_nhat[:, :, 1], 0, chieu_cao - 1)

    dien_tich_giay = float(cv2.contourArea(duong_bao_lon_nhat))
    if dien_tich_giay < dien_tich_anh * ti_le_dien_tich_toi_thieu:
        return None, 0.0, []

    canh_cham = _phan_tich_canh_cham_bien(duong_bao_lon_nhat, chieu_rong, chieu_cao)
    return duong_bao_lon_nhat, dien_tich_giay / dien_tich_anh, canh_cham


def _diem_nam_tren_bien(diem: np.ndarray, chieu_rong: int, chieu_cao: int, nguong_bien: float = 4.0) -> set[str]:
    """Trả về tập các cạnh ảnh mà một đỉnh nằm sát trên đó."""
    tap_canh: set[str] = set()
    if diem[1] <= nguong_bien:
        tap_canh.add("tren")
    if diem[1] >= (chieu_cao - 1) - nguong_bien:
        tap_canh.add("duoi")
    if diem[0] <= nguong_bien:
        tap_canh.add("trai")
    if diem[0] >= (chieu_rong - 1) - nguong_bien:
        tap_canh.add("phai")
    return tap_canh


def _doan_nam_tren_bien(
    p1: np.ndarray,
    p2: np.ndarray,
    chieu_rong: int,
    chieu_cao: int,
    nguong_bien: float = 4.0,
) -> bool:
    """Kiểm tra một đoạn thẳng của đa giác bao lồi có nằm dọc theo mép cắt ảnh không."""
    return bool(_diem_nam_tren_bien(p1, chieu_rong, chieu_cao, nguong_bien) & _diem_nam_tren_bien(p2, chieu_rong, chieu_cao, nguong_bien))


def _fit_duong_thang_canh(
    p1: np.ndarray,
    p2: np.ndarray,
    diem_contour: np.ndarray,
    chieu_rong: int,
    chieu_cao: int,
    nguong_bien: float = 4.0,
    sai_so_khoang_cach: float = 4.5,
) -> tuple[float, float, float, float] | None:
    """Khớp đường thẳng (vx, vy, x0, y0) theo các điểm contour thuộc cạnh giấy tự do."""
    vector = p2 - p1
    do_dai = float(np.linalg.norm(vector))
    if do_dai < 1e-6:
        return None
    don_vi = vector / do_dai

    chenh = diem_contour - p1
    chieu_doc = chenh @ don_vi
    khoang_cach_vuong = np.abs(chenh[:, 0] * (-don_vi[1]) + chenh[:, 1] * don_vi[0])
    thuoc_doan = (
        (chieu_doc >= -sai_so_khoang_cach)
        & (chieu_doc <= do_dai + sai_so_khoang_cach)
        & (khoang_cach_vuong <= sai_so_khoang_cach)
    )
    khong_tren_bien = (
        (diem_contour[:, 0] > nguong_bien)
        & (diem_contour[:, 0] < (chieu_rong - 1) - nguong_bien)
        & (diem_contour[:, 1] > nguong_bien)
        & (diem_contour[:, 1] < (chieu_cao - 1) - nguong_bien)
    )
    diem_chon = diem_contour[thuoc_doan & khong_tren_bien]
    if len(diem_chon) >= 6:
        ket_qua = cv2.fitLine(diem_chon.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        return float(ket_qua[0]), float(ket_qua[1]), float(ket_qua[2]), float(ket_qua[3])
    return float(don_vi[0]), float(don_vi[1]), float(p1[0]), float(p1[1])


def _giao_diem_hai_duong_thang(
    duong_1: tuple[float, float, float, float],
    duong_2: tuple[float, float, float, float],
) -> np.ndarray | None:
    """Tính giao điểm của hai đường thẳng biểu diễn bởi (vx, vy, x0, y0)."""
    vx1, vy1, x01, y01 = duong_1
    vx2, vy2, x02, y02 = duong_2
    dinh_thuc = vx1 * (-vy2) - vy1 * (-vx2)
    if abs(dinh_thuc) < 1e-6:
        return None
    t = ((x02 - x01) * (-vy2) - (y02 - y01) * (-vx2)) / dinh_thuc
    return np.array([x01 + t * vx1, y01 + t * vy1], dtype=np.float64)


def _gop_canh_tu_do_thang_hang(
    cac_canh: list[tuple[int, np.ndarray, np.ndarray]],
    n_dinh: int,
    nguong_goc_do: float = 10.0,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """Gộp các cạnh tự do liên tiếp có cùng hướng để tránh một cạnh giấy bị tách làm đôi."""
    if len(cac_canh) <= 1:
        return cac_canh

    da_gop = list(cac_canh)
    tiep_tuc = True
    cos_nguong = float(np.cos(np.radians(nguong_goc_do)))
    while tiep_tuc and len(da_gop) > 1:
        tiep_tuc = False
        for idx in range(len(da_gop)):
            i1, a1, b1 = da_gop[idx]
            nxt = (idx + 1) % len(da_gop)
            i2, a2, b2 = da_gop[nxt]
            if np.linalg.norm(b1 - a2) > 1.5:
                continue
            v1 = b1 - a1
            v2 = b2 - a2
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 < 1e-6 or n2 < 1e-6:
                continue
            cos_goc = float(np.dot(v1 / n1, v2 / n2))
            if cos_goc >= cos_nguong:
                if nxt == 0:
                    da_gop[0] = (i1, a1, b2)
                    da_gop.pop()
                else:
                    da_gop[idx] = (i1, a1, b2)
                    da_gop.pop(nxt)
                tiep_tuc = True
                break
    return da_gop


def _kiem_tra_tu_giac_ngoai_suy_hop_le(
    tu_giac_4_diem: Sequence[np.ndarray | None],
    hull_giay: np.ndarray,
    chieu_rong: int,
    chieu_cao: int,
    ti_le_dien_tich_toi_thieu: float,
    goc_nho_nhat: float,
    goc_lon_nhat: float,
) -> tuple[np.ndarray, float, list[float]] | None:
    """Xác thực tứ giác ngoại suy: lồi, góc hợp lệ, không quá biên và bao phủ trọn vùng giấy thấy được."""
    if any(diem is None for diem in tu_giac_4_diem):
        return None
    mang = np.asarray(tu_giac_4_diem, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(mang)):
        return None

    gioi_han_x_min = -0.65 * chieu_rong
    gioi_han_x_max = 1.65 * chieu_rong
    gioi_han_y_min = -0.65 * chieu_cao
    gioi_han_y_max = 1.65 * chieu_cao
    if (
        np.any(mang[:, 0] < gioi_han_x_min)
        or np.any(mang[:, 0] > gioi_han_x_max)
        or np.any(mang[:, 1] < gioi_han_y_min)
        or np.any(mang[:, 1] > gioi_han_y_max)
    ):
        return None

    diem_da_sap_xep = sap_xep_4_goc(mang)
    da_giac = diem_da_sap_xep.reshape(-1, 1, 2).astype(np.float32)
    if not cv2.isContourConvex(da_giac):
        return None

    cac_goc_noi = tinh_4_goc_noi(diem_da_sap_xep)
    if not all(goc_nho_nhat <= goc <= goc_lon_nhat for goc in cac_goc_noi):
        return None

    hull_f = hull_giay.reshape(-1, 1, 2).astype(np.float32)
    dien_tich_hull = float(cv2.contourArea(hull_f))
    if dien_tich_hull <= 0:
        return None

    dien_tich_giao, _ = cv2.intersectConvexConvex(da_giac, hull_f)
    if dien_tich_giao / dien_tich_hull < 0.95:
        return None

    khung_anh = np.array(
        [
            [[0.0, 0.0]],
            [[float(chieu_rong - 1), 0.0]],
            [[float(chieu_rong - 1), float(chieu_cao - 1)]],
            [[0.0, float(chieu_cao - 1)]],
        ],
        dtype=np.float32,
    )
    dien_tich_trong_anh, _ = cv2.intersectConvexConvex(da_giac, khung_anh)
    if dien_tich_trong_anh <= 0 or (dien_tich_hull / dien_tich_trong_anh) < 0.80:
        return None

    dien_tich_tu_giac = float(cv2.contourArea(da_giac))
    ti_le_dien_tich = dien_tich_tu_giac / float(chieu_rong * chieu_cao)
    if ti_le_dien_tich < ti_le_dien_tich_toi_thieu:
        return None

    return diem_da_sap_xep, ti_le_dien_tich, cac_goc_noi


def _ngoai_suy_tu_giac_tu_vung_giay(
    duong_bao_giay: np.ndarray,
    chieu_rong: int,
    chieu_cao: int,
    ti_le_dien_tich_toi_thieu: float,
    goc_nho_nhat: float,
    goc_lon_nhat: float,
) -> tuple[np.ndarray, float, list[float]] | None:
    """Phục hồi 4 góc từ các cạnh giấy tự do khi 1-2 góc (hoặc 1 cạnh) bị cắt ra ngoài khung ảnh."""
    hull = cv2.convexHull(duong_bao_giay)
    chu_vi = float(cv2.arcLength(hull, True))
    if chu_vi <= 0:
        return None

    diem_contour = duong_bao_giay.reshape(-1, 2).astype(np.float64)
    do_dai_canh_toi_thieu = 0.08 * float(min(chieu_rong, chieu_cao))

    for he_so in (0.008, 0.012, 0.018):
        da_giac = cv2.approxPolyDP(hull, max(3.0, he_so * chu_vi), True).reshape(-1, 2).astype(np.float64)
        n_dinh = len(da_giac)
        if n_dinh < 4:
            continue

        co_canh_bien = []
        canh_tu_do: list[tuple[int, np.ndarray, np.ndarray]] = []
        for idx in range(n_dinh):
            p1 = da_giac[idx]
            p2 = da_giac[(idx + 1) % n_dinh]
            tren_bien = _doan_nam_tren_bien(p1, p2, chieu_rong, chieu_cao)
            co_canh_bien.append(tren_bien)
            if not tren_bien and float(np.linalg.norm(p2 - p1)) >= do_dai_canh_toi_thieu:
                canh_tu_do.append((idx, p1, p2))

        canh_tu_do = _gop_canh_tu_do_thang_hang(canh_tu_do, n_dinh)

        # Trường hợp A: Thấy đủ 4 cạnh giấy tự do (thường bị cắt 1 góc hoặc 2 góc đối/lân cận)
        if len(canh_tu_do) == 4:
            cac_duong = [
                _fit_duong_thang_canh(p1, p2, diem_contour, chieu_rong, chieu_cao)
                for _, p1, p2 in canh_tu_do
            ]
            if any(d is None for d in cac_duong):
                continue
            bon_goc = [
                _giao_diem_hai_duong_thang(cac_duong[i], cac_duong[(i + 1) % 4])  # type: ignore[arg-type]
                for i in range(4)
            ]
            ket_qua = _kiem_tra_tu_giac_ngoai_suy_hop_le(
                bon_goc, hull, chieu_rong, chieu_cao, ti_le_dien_tich_toi_thieu, goc_nho_nhat, goc_lon_nhat
            )
            if ket_qua is not None:
                return ket_qua

        # Trường hợp B: Thấy 3 cạnh tự do liên tiếp (1 cạnh còn lại bị cắt hoàn toàn khỏi khung ảnh)
        if len(canh_tu_do) == 3:
            chuoi_3: tuple[tuple[int, np.ndarray, np.ndarray], ...] | None = None
            for start in range(3):
                e0 = canh_tu_do[start]
                e1 = canh_tu_do[(start + 1) % 3]
                e2 = canh_tu_do[(start + 2) % 3]
                # Kiểm tra không có đoạn biên ảnh chen giữa e0->e1 và e1->e2
                giua_01 = []
                k = (e0[0] + 1) % n_dinh
                while k != e1[0]:
                    giua_01.append(co_canh_bien[k])
                    k = (k + 1) % n_dinh
                giua_12 = []
                k = (e1[0] + 1) % n_dinh
                while k != e2[0]:
                    giua_12.append(co_canh_bien[k])
                    k = (k + 1) % n_dinh
                if not any(giua_01) and not any(giua_12):
                    chuoi_3 = (e0, e1, e2)
                    break

            if chuoi_3 is not None:
                e0, e1, e2 = chuoi_3
                l0 = _fit_duong_thang_canh(e0[1], e0[2], diem_contour, chieu_rong, chieu_cao)
                l1 = _fit_duong_thang_canh(e1[1], e1[2], diem_contour, chieu_rong, chieu_cao)
                l2 = _fit_duong_thang_canh(e2[1], e2[2], diem_contour, chieu_rong, chieu_cao)
                if l0 is not None and l1 is not None and l2 is not None:
                    goc_a = _giao_diem_hai_duong_thang(l0, l1)
                    goc_b = _giao_diem_hai_duong_thang(l1, l2)
                    diem_cat_a = e0[1]
                    diem_cat_b = e2[2]
                    vx1, vy1, x01, y01 = l1
                    phap_tuyen = np.array([-vy1, vx1], dtype=np.float64)
                    kc_a = abs(float(np.dot(diem_cat_a - np.array([x01, y01]), phap_tuyen)))
                    kc_b = abs(float(np.dot(diem_cat_b - np.array([x01, y01]), phap_tuyen)))
                    diem_neo = diem_cat_a if kc_a >= kc_b else diem_cat_b
                    l3_song_song = (vx1, vy1, float(diem_neo[0]), float(diem_neo[1]))
                    goc_c = _giao_diem_hai_duong_thang(l2, l3_song_song)
                    goc_d = _giao_diem_hai_duong_thang(l3_song_song, l0)

                    for ung_vien_4 in ([goc_a, goc_b, goc_c, goc_d], [goc_a, goc_b, diem_cat_b, diem_cat_a]):
                        ket_qua = _kiem_tra_tu_giac_ngoai_suy_hop_le(
                            ung_vien_4,
                            hull,
                            chieu_rong,
                            chieu_cao,
                            ti_le_dien_tich_toi_thieu,
                            goc_nho_nhat,
                            goc_lon_nhat,
                        )
                        if ket_qua is not None:
                            return ket_qua

        # Trường hợp C: Thấy 2 cạnh tự do đối diện nhau (2 cạnh còn lại đều bị cắt khỏi khung ảnh)
        if len(canh_tu_do) == 2:
            e0, e1 = canh_tu_do
            l0 = _fit_duong_thang_canh(e0[1], e0[2], diem_contour, chieu_rong, chieu_cao)
            l1 = _fit_duong_thang_canh(e1[1], e1[2], diem_contour, chieu_rong, chieu_cao)
            if l0 is not None and l1 is not None:
                v0 = np.array([l0[0], l0[1]], dtype=np.float64)
                v1 = np.array([l1[0], l1[1]], dtype=np.float64)
                # Hai cạnh đối diện chạy cùng hướng hoặc ngược hướng (góc giữa đường thẳng <= 25 độ)
                if abs(float(np.dot(v0, v1))) >= float(np.cos(np.radians(25.0))):
                    huong_trung_binh = v0 + (v1 if float(np.dot(v0, v1)) >= 0 else -v1)
                    do_dai_tb = float(np.linalg.norm(huong_trung_binh))
                    if do_dai_tb > 1e-6:
                        u = huong_trung_binh / do_dai_tb
                        vuong_goc = (-u[1], u[0])
                        bon_dau_mut = [e0[1], e0[2], e1[1], e1[2]]
                        chieu_doc = [float(np.dot(p, u)) for p in bon_dau_mut]
                        diem_dau = bon_dau_mut[int(np.argmin(chieu_doc))]
                        diem_cuoi = bon_dau_mut[int(np.argmax(chieu_doc))]
                        l_dau = (vuong_goc[0], vuong_goc[1], float(diem_dau[0]), float(diem_dau[1]))
                        l_cuoi = (vuong_goc[0], vuong_goc[1], float(diem_cuoi[0]), float(diem_cuoi[1]))
                        tu_giac_2_canh = [
                            _giao_diem_hai_duong_thang(l0, l_dau),
                            _giao_diem_hai_duong_thang(l0, l_cuoi),
                            _giao_diem_hai_duong_thang(l1, l_cuoi),
                            _giao_diem_hai_duong_thang(l1, l_dau),
                        ]
                        ket_qua = _kiem_tra_tu_giac_ngoai_suy_hop_le(
                            tu_giac_2_canh,
                            hull,
                            chieu_rong,
                            chieu_cao,
                            ti_le_dien_tich_toi_thieu,
                            goc_nho_nhat,
                            goc_lon_nhat,
                        )
                        if ket_qua is not None:
                            return ket_qua

    return None


def _tu_giac_bi_bao_trong_vung_giay(
    tu_giac: np.ndarray,
    duong_bao_giay: np.ndarray | None,
    dien_tich_giay: float,
) -> bool:
    """Kiểm tra tứ giác Canny có thực chất là khung/bảng nằm bên trong tờ giấy lớn hơn đang chạm biên."""
    if duong_bao_giay is None or dien_tich_giay <= 0:
        return False
    da_giac_tu_giac = tu_giac.reshape(-1, 1, 2).astype(np.float32)
    dien_tich_tu_giac = float(cv2.contourArea(da_giac_tu_giac))
    if dien_tich_tu_giac <= 0 or dien_tich_giay <= dien_tich_tu_giac * 1.25:
        return False

    hull_giay = cv2.convexHull(duong_bao_giay).reshape(-1, 1, 2).astype(np.float32)
    dien_tich_giao, _ = cv2.intersectConvexConvex(da_giac_tu_giac, hull_giay)
    return (dien_tich_giao / dien_tich_tu_giac) >= 0.85


def _thong_ke_dai_trong_ngoai(
    anh_bgr: np.ndarray, tu_giac: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """Trả về (độ sáng trong, độ sáng ngoài, mask giãn ngoài, ảnh xám) quanh viền tứ giác."""
    chieu_cao, chieu_rong = anh_bgr.shape[:2]
    anh_xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY) if anh_bgr.ndim == 3 else anh_bgr

    mat_na = np.zeros((chieu_cao, chieu_rong), dtype=np.uint8)
    cv2.fillPoly(mat_na, [tu_giac.astype(np.int32)], 255)
    hat_nhan_trong = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    hat_nhan_ngoai = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    co_vao = cv2.erode(mat_na, hat_nhan_trong)
    vung_trong = cv2.subtract(co_vao, cv2.erode(co_vao, hat_nhan_trong))
    gian_ra = cv2.dilate(mat_na, hat_nhan_trong)
    vung_ngoai_sat = cv2.subtract(cv2.dilate(mat_na, hat_nhan_ngoai), gian_ra)

    if np.count_nonzero(vung_trong) < 50 or np.count_nonzero(vung_ngoai_sat) < 50:
        return None

    mau_trong = float(np.median(anh_xam[vung_trong > 0]))
    mau_ngoai = float(np.median(anh_xam[vung_ngoai_sat > 0]))
    return mau_trong, mau_ngoai, gian_ra, anh_xam


def _chenh_lech_mau_trong_ngoai(anh_bgr: np.ndarray, tu_giac: np.ndarray) -> float | None:
    """Tính độ chênh lệch độ sáng trung vị giữa dải bên trong và dải sát bên ngoài tứ giác."""
    thong_ke = _thong_ke_dai_trong_ngoai(anh_bgr, tu_giac)
    if thong_ke is None:
        return None
    mau_trong, mau_ngoai, _, _ = thong_ke
    return abs(mau_trong - mau_ngoai)


def _la_khung_noi_bo_tren_trang_day(
    anh_bgr: np.ndarray,
    anh_bien_dong: np.ndarray,
    tu_giac: np.ndarray,
) -> bool:
    """Phát hiện trường hợp tứ giác Canny là khung bảng bên trong trang giấy chụp cận cảnh."""
    thong_ke = _thong_ke_dai_trong_ngoai(anh_bgr, tu_giac)
    if thong_ke is None:
        return False
    mau_trong, mau_ngoai, gian_ra, anh_xam = thong_ke
    if abs(mau_trong - mau_ngoai) > 18.0:
        return False

    chieu_cao, chieu_rong = anh_bgr.shape[:2]
    vung_ngoai_xa = cv2.bitwise_not(gian_ra)
    so_pixel_ngoai = int(np.count_nonzero(vung_ngoai_xa))
    if so_pixel_ngoai <= 0:
        return False

    bien_ngoai = cv2.bitwise_and(anh_bien_dong, vung_ngoai_xa)
    mat_do_bien_ngoai = float(np.count_nonzero(bien_ngoai)) / float(so_pixel_ngoai)
    if mat_do_bien_ngoai >= 0.018:
        return True

    hat_nhan_nho = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    vung_cung_mau_giay = cv2.inRange(
        anh_xam,
        int(max(0.0, mau_trong - 22.0)),
        int(min(255.0, mau_trong + 22.0)),
    )
    vung_giay_ngoai = cv2.bitwise_and(cv2.dilate(vung_cung_mau_giay, hat_nhan_nho), vung_ngoai_xa)
    so_pixel_giay_ngoai = int(np.count_nonzero(vung_giay_ngoai))
    if so_pixel_giay_ngoai >= int(0.05 * chieu_rong * chieu_cao):
        mat_do_trong_giay_ngoai = float(np.count_nonzero(cv2.bitwise_and(bien_ngoai, vung_giay_ngoai))) / float(
            so_pixel_giay_ngoai
        )
        if mat_do_trong_giay_ngoai >= 0.015:
            return True

    cac_doan = cv2.HoughLinesP(
        bien_ngoai,
        1,
        np.pi / 180.0,
        threshold=60,
        minLineLength=max(40, int(0.20 * min(chieu_rong, chieu_cao))),
        maxLineGap=15,
    )
    return cac_doan is not None and len(cac_doan) >= 2


def _xap_xi_tu_giac_hop_le(
    hinh_dang: np.ndarray,
    dien_tich_contour: float,
    dien_tich_resize: float,
    ti_le_dien_tich_toi_thieu: float,
    goc_nho_nhat: float,
    goc_lon_nhat: float,
) -> tuple[np.ndarray, float, list[float]] | None:
    """Thử xấp xỉ một đường bao (hoặc convex hull của nó) về tứ giác đạt chuẩn tin cậy."""
    chu_vi = cv2.arcLength(hinh_dang, True)
    if chu_vi <= 0 or dien_tich_contour <= 0:
        return None

    for he_so_xap_xi in (0.02, 0.03, 0.015, 0.04):
        da_giac_xap_xi = cv2.approxPolyDP(hinh_dang, he_so_xap_xi * chu_vi, True)
        if len(da_giac_xap_xi) != 4 or not cv2.isContourConvex(da_giac_xap_xi):
            continue

        dien_tich_xap_xi = float(cv2.contourArea(da_giac_xap_xi))
        # Tránh hình tròn/hình cong bị ép thành tứ giác sai lệch diện tích
        if not (0.85 <= dien_tich_xap_xi / dien_tich_contour <= 1.15):
            continue

        diem_da_sap_xep = sap_xep_4_goc(da_giac_xap_xi.reshape(4, 2))
        dat_chuan, ti_le_dien_tich, cac_goc_noi = kiem_tra_do_tin_cay_tu_giac(
            diem_da_sap_xep,
            dien_tich_resize,
            ti_le_dien_tich_toi_thieu=ti_le_dien_tich_toi_thieu,
            goc_nho_nhat=goc_nho_nhat,
            goc_lon_nhat=goc_lon_nhat,
        )
        if dat_chuan:
            return diem_da_sap_xep, ti_le_dien_tich, cac_goc_noi
    return None


def _tim_tu_giac_tot_nhat(
    anh_bien_dong: np.ndarray,
    dien_tich_resize: float,
    ti_le_dien_tich_toi_thieu: float,
    goc_nho_nhat: float,
    goc_lon_nhat: float,
) -> tuple[np.ndarray | None, float, list[float], np.ndarray | None]:
    """Bước 3 & 4: Tìm contour lớn nhất, approxPolyDP ra tứ giác và kiểm tra độ tin cậy."""
    cac_duong_bao, _ = cv2.findContours(anh_bien_dong, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    if not cac_duong_bao:
        return None, 0.0, [], None

    duong_bao_giam_dan = sorted(cac_duong_bao, key=cv2.contourArea, reverse=True)
    duong_bao_lon_nhat = duong_bao_giam_dan[0]

    for duong_bao in duong_bao_giam_dan[:10]:
        dien_tich_contour = float(cv2.contourArea(duong_bao))
        if dien_tich_contour < dien_tich_resize * ti_le_dien_tich_toi_thieu:
            break

        for ung_vien in (duong_bao, cv2.convexHull(duong_bao)):
            ket_qua = _xap_xi_tu_giac_hop_le(
                ung_vien,
                dien_tich_contour=dien_tich_contour,
                dien_tich_resize=dien_tich_resize,
                ti_le_dien_tich_toi_thieu=ti_le_dien_tich_toi_thieu,
                goc_nho_nhat=goc_nho_nhat,
                goc_lon_nhat=goc_lon_nhat,
            )
            if ket_qua is not None:
                diem_da_sap_xep, ti_le_dien_tich, cac_goc_noi = ket_qua
                return diem_da_sap_xep, ti_le_dien_tich, cac_goc_noi, duong_bao_lon_nhat

    return None, 0.0, [], duong_bao_lon_nhat


def _chuan_hoa_goc_deskew(hinh_chu_nhat_min: tuple) -> float:
    """Chuẩn hóa góc nghiêng của minAreaRect về khoảng [-45, 45] độ."""
    (_, (rong_hop, cao_hop), goc_xoay) = hinh_chu_nhat_min
    if rong_hop < cao_hop:
        goc_xoay = goc_xoay - 90.0
    while goc_xoay <= -45.0:
        goc_xoay += 90.0
    while goc_xoay > 45.0:
        goc_xoay -= 90.0
    return round(float(goc_xoay), 2)


def phat_hien_4_goc(
    anh_bgr: np.ndarray,
    chieu_cao_muc_tieu: int = CHIEU_CAO_CHUAN,
    ti_le_dien_tich_toi_thieu: float = TI_LE_DIEN_TICH_TOI_THIEU,
    goc_nho_nhat: float = GOC_NOI_NHO_NHAT,
    goc_lon_nhat: float = GOC_NOI_LON_NHAT,
    nguong_canny_duoi: int | None = None,
    nguong_canny_tren: int | None = None,
    tu_dong_ngoai_suy: bool = True,
) -> KetQuaPhatHien:
    """Chạy trọn bộ pipeline phát hiện 4 góc tài liệu (Bước 1 -> Bước 4), có xử lý thiếu góc."""
    chieu_cao_goc, chieu_rong_goc = anh_bgr.shape[:2]
    anh_resize, ti_le_x, ti_le_y = thu_nho_anh_de_tim_goc(anh_bgr, chieu_cao_muc_tieu=chieu_cao_muc_tieu)
    chieu_cao_resize, chieu_rong_resize = anh_resize.shape[:2]
    dien_tich_resize = float(chieu_rong_resize * chieu_cao_resize)

    kich_thuoc_goc = {"rong": int(chieu_rong_goc), "cao": int(chieu_cao_goc)}
    ti_le_quy_doi = {"x": round(ti_le_x, 6), "y": round(ti_le_y, 6)}

    def _dong_goi_ket_qua(
        bon_goc: list[list[float]],
        phuong_phap: str,
        do_tin_cay: float,
        ti_le_dien_tich: float,
        cac_goc_noi: list[float],
        goc_nghieng_deskew: float | None,
        thong_bao: str,
        thieu_goc: bool = False,
        so_goc_ngoai_bien: int = 0,
        can_chinh_thu_cong: bool = False,
        canh_cham_bien: list[str] | None = None,
    ) -> KetQuaPhatHien:
        return KetQuaPhatHien(
            bon_goc=bon_goc,
            kich_thuoc_goc=kich_thuoc_goc,
            ti_le_quy_doi=ti_le_quy_doi,
            phuong_phap=phuong_phap,
            do_tin_cay=do_tin_cay,
            ti_le_dien_tich=round(ti_le_dien_tich, 4),
            cac_goc_noi=cac_goc_noi,
            goc_nghieng_deskew=goc_nghieng_deskew,
            thong_bao=thong_bao,
            thieu_goc=thieu_goc,
            so_goc_ngoai_bien=so_goc_ngoai_bien,
            can_chinh_thu_cong=can_chinh_thu_cong,
            canh_cham_bien=list(canh_cham_bien or []),
        )

    duong_bao_giay, ti_le_giay, canh_cham_bien = _phan_vung_vung_giay(
        anh_resize, ti_le_dien_tich_toi_thieu=ti_le_dien_tich_toi_thieu
    )
    dien_tich_giay_px = float(cv2.contourArea(duong_bao_giay)) if duong_bao_giay is not None else 0.0
    giay_cham_bien = len(canh_cham_bien) > 0

    cau_hinh_canny: list[tuple[int | None, int | None]] = [(nguong_canny_duoi, nguong_canny_tren)]
    if nguong_canny_duoi is None and nguong_canny_tren is None:
        cau_hinh_canny.extend([(50, 150), (30, 100), (20, 70)])

    duong_bao_tot_nhat: np.ndarray | None = None
    dien_tich_tot_nhat = 0.0
    tu_giac_bi_nghi_noi_bo = False
    ung_vien_tu_giac_tot: tuple[np.ndarray, float, list[float]] | None = None

    for nguong_duoi, nguong_tren in cau_hinh_canny:
        anh_bien_dong = trich_xuat_bien_dong(
            anh_resize,
            nguong_canny_duoi=nguong_duoi,
            nguong_canny_tren=nguong_tren,
        )
        tu_giac, ti_le_dien_tich, cac_goc_noi, duong_bao_lon_nhat = _tim_tu_giac_tot_nhat(
            anh_bien_dong,
            dien_tich_resize=dien_tich_resize,
            ti_le_dien_tich_toi_thieu=ti_le_dien_tich_toi_thieu,
            goc_nho_nhat=goc_nho_nhat,
            goc_lon_nhat=goc_lon_nhat,
        )
        if duong_bao_lon_nhat is not None:
            dien_tich_hien_tai = float(cv2.contourArea(duong_bao_lon_nhat))
            if dien_tich_hien_tai > dien_tich_tot_nhat:
                dien_tich_tot_nhat = dien_tich_hien_tai
                duong_bao_tot_nhat = duong_bao_lon_nhat

        if tu_giac is not None:
            la_khung_trong = (
                giay_cham_bien and _tu_giac_bi_bao_trong_vung_giay(tu_giac, duong_bao_giay, dien_tich_giay_px)
            ) or _la_khung_noi_bo_tren_trang_day(anh_resize, anh_bien_dong, tu_giac)
            if la_khung_trong:
                tu_giac_bi_nghi_noi_bo = True
                continue

            if ung_vien_tu_giac_tot is None:
                ung_vien_tu_giac_tot = (tu_giac, ti_le_dien_tich, cac_goc_noi)
                chenh_mau = _chenh_lech_mau_trong_ngoai(anh_resize, tu_giac)
                # Nếu biên đã tương phản rõ rệt giữa giấy và nền thì không cần tìm mở rộng thêm
                if chenh_mau is not None and chenh_mau > 22.0:
                    break
            else:
                tu_giac_cu, ti_le_cu, _ = ung_vien_tu_giac_tot
                if ti_le_dien_tich > ti_le_cu * 1.25 and _tu_giac_bi_bao_trong_vung_giay(
                    tu_giac_cu, tu_giac.reshape(-1, 1, 2).astype(np.int32), float(cv2.contourArea(tu_giac))
                ):
                    ung_vien_tu_giac_tot = (tu_giac, ti_le_dien_tich, cac_goc_noi)
                    chenh_mau = _chenh_lech_mau_trong_ngoai(anh_resize, tu_giac)
                    if chenh_mau is not None and chenh_mau > 22.0:
                        break

    if ung_vien_tu_giac_tot is not None:
        tu_giac, ti_le_dien_tich, cac_goc_noi = ung_vien_tu_giac_tot
        bon_goc_anh_goc = _quy_doi_va_kep_bien(tu_giac, ti_le_x, ti_le_y, chieu_rong_goc, chieu_cao_goc)
        so_goc_sat_bien = dem_goc_ngoai_bien(bon_goc_anh_goc, chieu_rong_goc, chieu_cao_goc, nguong_sai_so=-3.0)
        do_lech_vuong = sum(abs(g - 90.0) for g in cac_goc_noi) / 120.0
        do_tin_cay = round(
            float(np.clip(0.65 + 0.35 * min(ti_le_dien_tich, 1.0) - 0.15 * do_lech_vuong, 0.5, 0.99)),
            3,
        )
        return _dong_goi_ket_qua(
            bon_goc=bon_goc_anh_goc,
            phuong_phap="tu_giac",
            do_tin_cay=do_tin_cay,
            ti_le_dien_tich=ti_le_dien_tich,
            cac_goc_noi=cac_goc_noi,
            goc_nghieng_deskew=None,
            thong_bao="Phát hiện thành công tứ giác tài liệu đạt ngưỡng tin cậy.",
            thieu_goc=giay_cham_bien and so_goc_sat_bien > 0,
            so_goc_ngoai_bien=so_goc_sat_bien if giay_cham_bien else 0,
            can_chinh_thu_cong=False,
            canh_cham_bien=canh_cham_bien if giay_cham_bien else [],
        )

    # Thử tìm / ngoại suy tứ giác từ vùng giấy (đặc biệt hữu ích khi 1-2 góc bị cắt ngoài khung ảnh)
    if duong_bao_giay is not None:
        if not giay_cham_bien:
            ket_qua_giay = _xap_xi_tu_giac_hop_le(
                cv2.convexHull(duong_bao_giay),
                dien_tich_contour=dien_tich_giay_px,
                dien_tich_resize=dien_tich_resize,
                ti_le_dien_tich_toi_thieu=ti_le_dien_tich_toi_thieu,
                goc_nho_nhat=goc_nho_nhat,
                goc_lon_nhat=goc_lon_nhat,
            )
            if ket_qua_giay is not None:
                tu_giac_giay, ti_le_dt, cac_goc_noi = ket_qua_giay
                bon_goc_anh_goc = _quy_doi_va_kep_bien(
                    tu_giac_giay, ti_le_x, ti_le_y, chieu_rong_goc, chieu_cao_goc
                )
                return _dong_goi_ket_qua(
                    bon_goc=bon_goc_anh_goc,
                    phuong_phap="tu_giac",
                    do_tin_cay=0.72,
                    ti_le_dien_tich=ti_le_dt,
                    cac_goc_noi=cac_goc_noi,
                    goc_nghieng_deskew=None,
                    thong_bao="Phát hiện tứ giác tài liệu từ vùng giấy.",
                )
        elif tu_dong_ngoai_suy:
            ket_qua_ngoai_suy = _ngoai_suy_tu_giac_tu_vung_giay(
                duong_bao_giay,
                chieu_rong=chieu_rong_resize,
                chieu_cao=chieu_cao_resize,
                ti_le_dien_tich_toi_thieu=ti_le_dien_tich_toi_thieu,
                goc_nho_nhat=goc_nho_nhat,
                goc_lon_nhat=goc_lon_nhat,
            )
            if ket_qua_ngoai_suy is not None:
                tu_giac_ns, ti_le_dt, cac_goc_noi = ket_qua_ngoai_suy
                bon_goc_anh_goc = _quy_doi_va_kep_bien(
                    tu_giac_ns,
                    ti_le_x,
                    ti_le_y,
                    chieu_rong_goc,
                    chieu_cao_goc,
                    kep_trong_anh=False,
                )
                so_goc_ngoai = dem_goc_ngoai_bien(bon_goc_anh_goc, chieu_rong_goc, chieu_cao_goc)
                return _dong_goi_ket_qua(
                    bon_goc=bon_goc_anh_goc,
                    phuong_phap="ngoai_suy_goc",
                    do_tin_cay=0.62,
                    ti_le_dien_tich=ti_le_dt,
                    cac_goc_noi=cac_goc_noi,
                    goc_nghieng_deskew=None,
                    thong_bao=(
                        f"Ảnh chụp không đủ 4 góc giấy (chạm biên: {', '.join(canh_cham_bien)}). "
                        "Đã tự động ngoại suy góc bị khuất để tránh mất chữ; bạn có thể kéo chỉnh lại 4 góc nếu cần."
                    ),
                    thieu_goc=True,
                    so_goc_ngoai_bien=so_goc_ngoai,
                    can_chinh_thu_cong=True,
                    canh_cham_bien=canh_cham_bien,
                )

    # Nếu ảnh thiếu nhiều góc / chụp cận cảnh toàn chữ, không ép minAreaRect lên khung nhỏ bên trong gây mất chữ
    if giay_cham_bien or tu_giac_bi_nghi_noi_bo:
        return _dong_goi_ket_qua(
            bon_goc=_lay_4_goc_toan_anh(chieu_rong_goc, chieu_cao_goc),
            phuong_phap="toan_bo_anh",
            do_tin_cay=0.25,
            ti_le_dien_tich=round(ti_le_giay if giay_cham_bien else 1.0, 4),
            cac_goc_noi=[90.0, 90.0, 90.0, 90.0],
            goc_nghieng_deskew=0.0,
            thong_bao=(
                "Ảnh chụp không đủ 4 góc giấy hoặc chụp sát nội dung bên trong. "
                "Đã giữ nguyên toàn bộ khung ảnh để không làm mất chữ; vui lòng tự chỉnh 4 góc thủ công (có thể kéo ra ngoài viền ảnh)."
            ),
            thieu_goc=True,
            so_goc_ngoai_bien=len(canh_cham_bien),
            can_chinh_thu_cong=True,
            canh_cham_bien=canh_cham_bien,
        )

    # Fallback 1: Dùng deskew bằng minAreaRect trên contour lớn nhất (không cắt cụt nếu hơi chạm biên)
    if duong_bao_tot_nhat is not None and dien_tich_tot_nhat >= dien_tich_resize * ti_le_dien_tich_toi_thieu:
        hinh_chu_nhat_min = cv2.minAreaRect(duong_bao_tot_nhat)
        bon_diem_hop = cv2.boxPoints(hinh_chu_nhat_min)
        hop_da_sap_xep = sap_xep_4_goc(bon_diem_hop)
        da_giac_hop = hop_da_sap_xep.reshape(-1, 1, 2)
        dien_tich_hop = float(cv2.contourArea(da_giac_hop))
        ti_le_dien_tich_hop = dien_tich_hop / dien_tich_resize

        if cv2.isContourConvex(da_giac_hop) and ti_le_dien_tich_hop >= ti_le_dien_tich_toi_thieu:
            bon_goc_anh_goc = _quy_doi_va_kep_bien(
                hop_da_sap_xep, ti_le_x, ti_le_y, chieu_rong_goc, chieu_cao_goc, kep_trong_anh=False
            )
            so_goc_ngoai = dem_goc_ngoai_bien(bon_goc_anh_goc, chieu_rong_goc, chieu_cao_goc)
            goc_nghieng = _chuan_hoa_goc_deskew(hinh_chu_nhat_min)
            return _dong_goi_ket_qua(
                bon_goc=bon_goc_anh_goc,
                phuong_phap="min_area_rect",
                do_tin_cay=0.55,
                ti_le_dien_tich=ti_le_dien_tich_hop,
                cac_goc_noi=tinh_4_goc_noi(hop_da_sap_xep),
                goc_nghieng_deskew=goc_nghieng,
                thong_bao=f"Không tìm thấy tứ giác chuẩn; đã dùng minAreaRect (góc nghiêng {goc_nghieng}°).",
                thieu_goc=so_goc_ngoai > 0,
                so_goc_ngoai_bien=so_goc_ngoai,
                can_chinh_thu_cong=so_goc_ngoai > 0,
                canh_cham_bien=canh_cham_bien,
            )

    # Fallback 2: Trả về 4 góc toàn bộ ảnh
    return _dong_goi_ket_qua(
        bon_goc=_lay_4_goc_toan_anh(chieu_rong_goc, chieu_cao_goc),
        phuong_phap="toan_bo_anh",
        do_tin_cay=0.2,
        ti_le_dien_tich=1.0,
        cac_goc_noi=[90.0, 90.0, 90.0, 90.0],
        goc_nghieng_deskew=0.0,
        thong_bao="Không phát hiện được biên tài liệu rõ ràng; trả về 4 góc toàn bộ ảnh để tránh mất chữ.",
        thieu_goc=True,
        can_chinh_thu_cong=True,
        canh_cham_bien=canh_cham_bien,
    )


def chuan_hoa_4_goc_thu_cong(
    bon_goc: Iterable[Sequence[float]],
    chieu_rong: int,
    chieu_cao: int,
    tu_dong_sap_xep: bool = True,
    cho_phep_ngoai_bien: bool = True,
    ti_le_mo_rong_toi_da: float = TI_LE_MO_RONG_NGOAI_BIEN_TOI_DA,
) -> np.ndarray:
    """Kiểm tra, chuẩn hóa và sắp xếp 4 điểm góc do người dùng chỉnh tay."""
    if chieu_rong <= 0 or chieu_cao <= 0:
        raise ValueError("Kích thước ảnh không hợp lệ.")
    if not isinstance(bon_goc, (list, tuple, np.ndarray)):
        raise ValueError("Cần truyền đúng 4 điểm tọa độ dạng [[x, y], ...].")

    try:
        mang_diem = np.asarray(bon_goc, dtype=np.float32)
    except (TypeError, ValueError) as loi:
        raise ValueError("Cần truyền đúng 4 điểm tọa độ dạng [[x, y], ...].") from loi

    if mang_diem.shape != (4, 2):
        raise ValueError("Cần truyền đúng 4 điểm tọa độ dạng [[x, y], ...].")
    if not np.all(np.isfinite(mang_diem)):
        raise ValueError("Tọa độ 4 góc chứa giá trị không hợp lệ.")

    if cho_phep_ngoai_bien:
        bien_mo_rong_x = float(chieu_rong) * max(0.0, float(ti_le_mo_rong_toi_da))
        bien_mo_rong_y = float(chieu_cao) * max(0.0, float(ti_le_mo_rong_toi_da))
        if (
            np.any(mang_diem[:, 0] < -bien_mo_rong_x)
            or np.any(mang_diem[:, 0] > float(chieu_rong - 1) + bien_mo_rong_x)
            or np.any(mang_diem[:, 1] < -bien_mo_rong_y)
            or np.any(mang_diem[:, 1] > float(chieu_cao - 1) + bien_mo_rong_y)
        ):
            raise ValueError("Tọa độ 4 góc vượt quá phạm vi mở rộng cho phép ngoài viền ảnh.")
    else:
        mang_diem[:, 0] = np.clip(mang_diem[:, 0], 0.0, float(chieu_rong - 1))
        mang_diem[:, 1] = np.clip(mang_diem[:, 1], 0.0, float(chieu_cao - 1))

    tu_giac_nguon = sap_xep_4_goc(mang_diem) if tu_dong_sap_xep else mang_diem.copy()
    da_giac_kiem_tra = tu_giac_nguon.reshape(-1, 1, 2)
    if not cv2.isContourConvex(da_giac_kiem_tra) or cv2.contourArea(da_giac_kiem_tra) < 16.0:
        raise ValueError("4 điểm góc không tạo thành tứ giác lồi hợp lệ.")
    return tu_giac_nguon


def ve_khung_4_goc(
    anh_bgr: np.ndarray,
    bon_goc: Iterable[Sequence[float]],
    le_hien_thi: int = 0,
    mau_duong: tuple[int, int, int] = (0, 210, 80),
    mau_goc: tuple[int, int, int] = (0, 60, 255),
    mau_nen_ngoai: tuple[int, int, int] = (235, 238, 242),
    nhan_goc: Sequence[str] = ("TL", "TR", "BR", "BL"),
) -> np.ndarray:
    """Vẽ tứ giác 4 góc lên ảnh (tự động thêm viền đệm nếu có góc nằm ngoài khung ảnh)."""
    if anh_bgr is None or anh_bgr.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")
    chieu_cao, chieu_rong = anh_bgr.shape[:2]
    diem = np.asarray(bon_goc, dtype=np.float64).reshape(4, 2)

    le_co_so = max(0, int(le_hien_thi))
    min_x, min_y = float(np.min(diem[:, 0])), float(np.min(diem[:, 1]))
    max_x, max_y = float(np.max(diem[:, 0])), float(np.max(diem[:, 1]))
    pad_trai = max(le_co_so, int(np.ceil(-min_x + 24.0))) if min_x < 0 else le_co_so
    pad_tren = max(le_co_so, int(np.ceil(-min_y + 24.0))) if min_y < 0 else le_co_so
    pad_phai = max(le_co_so, int(np.ceil(max_x - (chieu_rong - 1) + 24.0))) if max_x > (chieu_rong - 1) else le_co_so
    pad_duoi = max(le_co_so, int(np.ceil(max_y - (chieu_cao - 1) + 24.0))) if max_y > (chieu_cao - 1) else le_co_so

    khung_ve = cv2.copyMakeBorder(
        anh_bgr,
        pad_tren,
        pad_duoi,
        pad_trai,
        pad_phai,
        cv2.BORDER_CONSTANT,
        value=mau_nen_ngoai if anh_bgr.ndim == 3 else int(mau_nen_ngoai[0]),
    )
    if khung_ve.ndim == 2:
        khung_ve = cv2.cvtColor(khung_ve, cv2.COLOR_GRAY2BGR)

    if pad_trai > 0 or pad_tren > 0 or pad_phai > 0 or pad_duoi > 0:
        cv2.rectangle(
            khung_ve,
            (pad_trai, pad_tren),
            (pad_trai + chieu_rong - 1, pad_tren + chieu_cao - 1),
            (150, 150, 150),
            2,
        )

    do_day = max(2, int(round(max(chieu_rong, chieu_cao) / 350.0)))
    ban_kinh = max(6, do_day * 3)
    diem_ve = np.round(diem + np.array([pad_trai, pad_tren])).astype(np.int32)
    cv2.polylines(khung_ve, [diem_ve.reshape(-1, 1, 2)], True, mau_duong, do_day, lineType=cv2.LINE_AA)

    for chi_so, (px, py) in enumerate(diem_ve):
        cv2.circle(khung_ve, (int(px), int(py)), ban_kinh, mau_goc, -1, lineType=cv2.LINE_AA)
        cv2.circle(khung_ve, (int(px), int(py)), ban_kinh, (255, 255, 255), max(1, do_day // 2), lineType=cv2.LINE_AA)
        nhan = nhan_goc[chi_so] if chi_so < len(nhan_goc) else str(chi_so + 1)
        cv2.putText(
            khung_ve,
            str(nhan),
            (int(px) + ban_kinh + 4, int(py) - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.5, do_day * 0.25),
            mau_goc,
            max(1, do_day),
            lineType=cv2.LINE_AA,
        )
    return khung_ve


def nan_phoi_canh(
    anh_bgr: np.ndarray,
    bon_goc: Iterable[Sequence[float]],
    tu_dong_sap_xep: bool = True,
    cho_phep_ngoai_bien: bool = True,
    mau_nen: tuple[int, int, int] = MAU_NEN_MAC_DINH,
    ti_le_mo_rong_toi_da: float = TI_LE_MO_RONG_NGOAI_BIEN_TOI_DA,
) -> np.ndarray:
    """Bước 5: Nắn phẳng phối cảnh bằng getPerspectiveTransform và warpPerspective."""
    if anh_bgr is None or anh_bgr.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")

    chieu_cao, chieu_rong = anh_bgr.shape[:2]
    tu_giac_nguon = chuan_hoa_4_goc_thu_cong(
        bon_goc,
        chieu_rong=chieu_rong,
        chieu_cao=chieu_cao,
        tu_dong_sap_xep=tu_dong_sap_xep,
        cho_phep_ngoai_bien=cho_phep_ngoai_bien,
        ti_le_mo_rong_toi_da=ti_le_mo_rong_toi_da,
    )

    tren_trai, tren_phai, duoi_phai, duoi_trai = tu_giac_nguon
    chieu_rong_duoi = float(np.linalg.norm(duoi_phai - duoi_trai))
    chieu_rong_tren = float(np.linalg.norm(tren_phai - tren_trai))
    chieu_rong_moi = max(int(round(max(chieu_rong_duoi, chieu_rong_tren))) + 1, 2)

    chieu_cao_phai = float(np.linalg.norm(duoi_phai - tren_phai))
    chieu_cao_trai = float(np.linalg.norm(duoi_trai - tren_trai))
    chieu_cao_moi = max(int(round(max(chieu_cao_phai, chieu_cao_trai))) + 1, 2)

    if max(chieu_rong_moi, chieu_cao_moi) > 10000 or (chieu_rong_moi * chieu_cao_moi) > 64_000_000:
        raise ValueError("Kích thước ảnh sau nắn phối cảnh quá lớn; vui lòng kiểm tra lại vị trí 4 góc.")

    tu_giac_dich = np.array(
        [
            [0.0, 0.0],
            [float(chieu_rong_moi - 1), 0.0],
            [float(chieu_rong_moi - 1), float(chieu_cao_moi - 1)],
            [0.0, float(chieu_cao_moi - 1)],
        ],
        dtype=np.float32,
    )

    if anh_bgr.ndim == 2:
        gia_tri_vien: int | tuple[int, ...] = int(mau_nen[0]) if isinstance(mau_nen, (tuple, list)) else int(mau_nen)
    else:
        gia_tri_vien = tuple(int(c) for c in mau_nen[: anh_bgr.shape[2]])

    ma_tran_bien_doi = cv2.getPerspectiveTransform(tu_giac_nguon, tu_giac_dich)
    anh_da_nan = cv2.warpPerspective(
        anh_bgr,
        ma_tran_bien_doi,
        (chieu_rong_moi, chieu_cao_moi),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=gia_tri_vien,
    )
    return anh_da_nan
