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

try:  # ảnh iPhone (HEIC/HEIF): đọc được nếu đã cài pillow-heif (không bắt buộc)
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:  # noqa: BLE001
    pass


# đổi mỗi khi sửa thuật toán dò góc: app dò lại ảnh đang mở thay vì giữ góc của bản cũ
PHIEN_BAN_DO_GOC = "2026-12-22.8"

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


def _cac_mat_na_tach_nen(anh_bgr: np.ndarray) -> list[np.ndarray]:
    """Nhiều cách tách giấy khỏi nền: mặt nạ thường, và mặt nạ trên ảnh đã làm phẳng vân bằng trung vị.

    Phép đóng (xóa chữ) làm vân đá sáng lên gần bằng giấy; trung vị thì không, vì vân sáng chỉ chiếm phần nhỏ mỗi vùng.
    """
    cao, rong = anh_bgr.shape[:2]
    cac_mat_na = [_mat_na_giay(anh_bgr)]
    for co in (0.02, 0.035):
        phang = cv2.medianBlur(anh_bgr, max(5, int(co * min(cao, rong))) | 1)
        sang = cv2.cvtColor(phang, cv2.COLOR_BGR2HSV)[:, :, 2]
        cac_mat_na.append(cv2.threshold(sang, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
        # mức xanh lam tách giấy khỏi nền ngả xanh lục/vàng/nâu tốt hơn độ sáng
        cac_mat_na.append(cv2.threshold(phang[:, :, 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
    return cac_mat_na


def _ngoai_suy_sau_khi_lam_sach(
    anh_bgr: np.ndarray,
    ti_le_dien_tich_toi_thieu: float,
    goc_nho_nhat: float,
    goc_lon_nhat: float,
) -> tuple[np.ndarray, float, list[float]] | None:
    """Ngoại suy lại khi đường bao giấy bị lởm chởm vì vân nền sáng (đá, gạch, vệt nắng) dính vào mép giấy.

    Tách giấy theo cả độ sáng lẫn màu rồi mở hình thái với nhân lớn dần để cắt các mảng nền dính vào. Khung chỉ được
    nhận khi phần cạnh nằm trong ảnh bám đúng mép thật (gradient), nên không ghép bừa trên nền nhiều vân.
    """
    cao, rong = anh_bgr.shape[:2]
    xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY)
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    grad: list[np.ndarray] = []
    for anh in (cv2.GaussianBlur(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, k5), (5, 5), 0), cv2.GaussianBlur(xam, (3, 3), 0)):
        grad += [cv2.Sobel(anh, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(anh, cv2.CV_32F, 0, 1, ksize=3)]

    # ảnh đã xóa chữ, để so độ sáng hai bên cạnh
    nen_sang = cv2.GaussianBlur(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, k5), (5, 5), 0).astype(np.float32)

    cac_mat_na = _cac_mat_na_tach_nen(anh_bgr)
    for mat_na in cac_mat_na:
        for ti_le_nhan in (0.02, 0.05, 0.09):
            k = int(ti_le_nhan * min(cao, rong)) | 1
            # đệm lặp mép để phép mở không gọt phần giấy nằm sát viền ảnh
            dem = cv2.copyMakeBorder(mat_na, k, k, k, k, cv2.BORDER_REPLICATE)
            sach = cv2.morphologyEx(dem, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[k:-k, k:-k]
            cac_bao, _ = cv2.findContours(sach, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cac_bao:
                break
            bao = max(cac_bao, key=cv2.contourArea)
            if cv2.contourArea(bao) < ti_le_dien_tich_toi_thieu * cao * rong:
                break
            kq = _ngoai_suy_tu_giac_tu_vung_giay(
                bao, rong, cao, ti_le_dien_tich_toi_thieu, goc_nho_nhat, goc_lon_nhat
            )
            if kq is None:
                continue
            khung = _ep_canh_vao_mep(kq[0], tuple(grad), nen_sang, rong, cao)
            if khung is None:
                continue
            goc = tinh_4_goc_noi(khung)
            if cv2.isContourConvex(khung.reshape(-1, 1, 2)) and all(goc_nho_nhat <= g <= goc_lon_nhat for g in goc):
                return khung, float(cv2.contourArea(khung)) / float(rong * cao), goc
    return None


def _ep_canh_vao_mep(
    tu_giac: np.ndarray, grad: tuple, nen_sang: np.ndarray, rong: int, cao: int, ti_le_doi: float = 0.05
) -> np.ndarray | None:
    """Dời từng cạnh (tối đa ~5% cỡ ảnh ở mỗi đầu) về đúng mép giấy, chỉ xét phần cạnh nằm trong ảnh.

    Chỗ đúng là chỗ phía trong sáng hơn phía ngoài trên suốt chiều dài cạnh; vân đá chỉ sáng/tối lác đác nên thua.

    Trả khung mới, hoặc None nếu có cạnh không bám mép thật nào hay ít hơn 3 cạnh nhìn thấy được trong ảnh.
    """
    q = np.asarray(tu_giac, np.float64)
    lech_max = max(6, int(ti_le_doi * min(rong, cao)))
    do_lech = np.arange(-lech_max, lech_max + 1, 2)
    tam = q.mean(axis=0)

    def _sang(z: np.ndarray) -> np.ndarray:
        return nen_sang[np.round(z[:, 1]).astype(int).clip(0, cao - 1), np.round(z[:, 0]).astype(int).clip(0, rong - 1)]
    cac_duong, so_canh = [], 0
    for i in range(4):
        p, r = q[i], q[(i + 1) % 4]
        dai = float(np.hypot(*(r - p)))
        if dai < 1:
            return None
        huong = (r - p) / dai
        phap = np.array([-huong[1], huong[0]])
        if np.dot(tam - (p + r) / 2, phap) < 0:
            phap = -phap  # hướng vào trong tờ giấy
        diem = p + (r - p) * np.linspace(0.03, 0.97, max(2, int(dai / 3)))[:, None]
        trong = (diem[:, 0] > 4) & (diem[:, 1] > 4) & (diem[:, 0] < rong - 5) & (diem[:, 1] < cao - 5)
        d = diem[trong]
        if len(d) * 3 < 0.1 * min(rong, cao):  # cạnh nằm ngoài ảnh: không có gì để kiểm, giữ nguyên
            cac_duong.append((huong[0], huong[1], p[0], p[1]))
            continue
        t = np.linspace(0.0, 1.0, len(d))[:, None]
        tot = (-1e9, 0, 0)
        for a in do_lech:
            for b in do_lech:
                x = d + phap * (a * (1 - t) + b * t)
                chenh = np.clip(_sang(x + 5 * phap) - _sang(x - 5 * phap), -10.0, 40.0).mean()
                diem_so = float(chenh) - 2.0 * (abs(a) + abs(b)) / (2 * lech_max)
                if diem_so > tot[0]:
                    tot = (diem_so, a, b)
        dau, cuoi = d[0] + tot[1] * phap, d[-1] + tot[2] * phap
        v = (cuoi - dau) / max(1e-6, float(np.hypot(*(cuoi - dau))))
        x, n = dau + (cuoi - dau) * t, np.array([-v[1], v[0]])
        bam = (_diem_co_mep(x, n, grad[0], grad[1], rong, cao) | _diem_co_mep(x, n, grad[2], grad[3], rong, cao)).mean()
        if bam < 0.55:
            return None
        cac_duong.append((v[0], v[1], dau[0], dau[1]))
        so_canh += 1
    if so_canh < 3:
        return None
    dinh = [_giao_diem_hai_duong_thang(cac_duong[i - 1], cac_duong[i]) for i in range(4)]
    if any(x is None for x in dinh):
        return None
    return sap_xep_4_goc(np.array(dinh))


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


def _phat_hien_4_goc_co_ban(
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
            if ket_qua_ngoai_suy is None:
                ket_qua_ngoai_suy = _ngoai_suy_sau_khi_lam_sach(
                    anh_resize, ti_le_dien_tich_toi_thieu, goc_nho_nhat, goc_lon_nhat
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


def chuan_hoa_sang_mau(anh_bgr: np.ndarray) -> np.ndarray:
    """Đưa ảnh thiếu sáng / ám màu đèn về mức bình thường TRƯỚC khi dò góc (chỉ để dò, ảnh xuất ra không đổi).

    Các ngưỡng gradient, độ sáng, độ bão hòa của bộ dò là số cố định, chỉnh cho ảnh đủ sáng và giấy gần trắng.
    Lấy vùng sáng nhất, ít màu nhất trong nửa sáng của ảnh làm "giấy", rồi nhân từng kênh cho nó về trắng xám.
    """
    if anh_bgr is None or anh_bgr.ndim != 3 or anh_bgr.size == 0:
        return anh_bgr
    he = max(1, max(anh_bgr.shape[:2]) // 400)
    nho = cv2.medianBlur(cv2.resize(anh_bgr, (max(8, anh_bgr.shape[1] // he), max(8, anh_bgr.shape[0] // he)),
                                    interpolation=cv2.INTER_AREA), 5)
    v = nho.max(axis=2)
    nguong, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    sang = nho[v >= max(nguong, np.percentile(v, 60))].astype(np.float32)
    if len(sang) < 50:
        return anh_bgr
    muc = np.median(sang, axis=0)  # màu giấy dưới ánh đèn hiện tại
    dinh = float(np.percentile(v, 95))
    if dinh < 8:
        return anh_bgr
    he_so = np.ones(3, np.float32)
    bao_hoa = 1.0 - float(muc.min()) / max(1.0, float(muc.max()))
    if 0.12 < bao_hoa < 0.55:  # ám màu vừa phải là do đèn; đậm hơn nữa thì là vật có màu thật, không đụng
        he_so = np.clip(float(muc.max()) / np.maximum(muc, 1.0), 1.0, 2.0).astype(np.float32)
    if dinh < 170:
        he_so = he_so * min(6.0, 215.0 / dinh)
    if float(he_so.max()) < 1.08:
        return anh_bgr
    ra = np.clip(anh_bgr.astype(np.float32) * he_so, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(ra, (3, 3), 0) if float(he_so.min()) > 2.0 else ra  # nhân nhiều thì nhiễu cũng tăng


def phat_hien_4_goc(anh_bgr: np.ndarray, *args, **kwargs) -> KetQuaPhatHien:
    """Dò 4 góc một tờ (xem _phat_hien_4_goc_da_chuan_hoa), trên ảnh đã chuẩn hóa sáng và màu."""
    from dataclasses import replace

    anh = chuan_hoa_sang_mau(anh_bgr)
    kq = _phat_hien_4_goc_da_chuan_hoa(anh, *args, **kwargs)
    if kq.phuong_phap == "toan_bo_anh" or _khung_co_mep(anh, kq.bon_goc):
        return kq
    # khung không nằm trên mép giấy nào (thường là khối chữ hoặc hình trong trang chụp sát): lấy cả ảnh
    cao, rong = anh_bgr.shape[:2]
    return replace(kq, bon_goc=_lay_4_goc_toan_anh(rong, cao), phuong_phap="toan_bo_anh", do_tin_cay=0.0,
                   ti_le_dien_tich=1.0, cac_goc_noi=[90.0] * 4, goc_nghieng_deskew=None, thieu_goc=False,
                   so_goc_ngoai_bien=0, can_chinh_thu_cong=True, canh_cham_bien=[],
                   thong_bao="Không thấy mép giấy rõ ràng nên lấy cả ảnh; hãy kéo 4 góc nếu ảnh có nền.")


def _phat_hien_4_goc_da_chuan_hoa(anh_bgr: np.ndarray, *args, **kwargs) -> KetQuaPhatHien:
    """Chạy trọn bộ pipeline phát hiện 4 góc tài liệu (Bước 1 -> Bước 4), có xử lý thiếu góc.

    Thêm một bước kiểm tra: trang chụp sát (giấy phủ kín khung ảnh) thì không có mép giấy, bộ dò dễ bắt nhầm
    khung bảng / khối chữ bên trong làm "tờ giấy" và cắt mất chữ. Nếu phần ảnh nằm ngoài khung tìm được vẫn
    là giấy và còn chữ, lấy cả khung ảnh.
    """
    khung = _khung_bo_vien_don_sac(anh_bgr)
    if khung is not None:  # ảnh chụp màn hình có viền một màu: dò trên phần ảnh thật rồi dời tọa độ
        from dataclasses import replace

        x0, y0, x1, y1 = khung
        kq = _phat_hien_4_goc_da_chuan_hoa(anh_bgr[y0:y1, x0:x1], *args, **kwargs)
        return replace(kq, bon_goc=[[float(x) + x0, float(y) + y0] for x, y in kq.bon_goc])
    kq = _phat_hien_4_goc_co_ban(anh_bgr, *args, **kwargs)
    if kwargs.get("tu_dong_ngoai_suy", True):
        kq = _thu_lai_neu_lay_ca_anh(anh_bgr, kq)
        kq = _ep_khung_ngoai_suy(anh_bgr, kq)
    if kq.phuong_phap == "toan_bo_anh" or not _ngoai_khung_van_la_trang_giay(anh_bgr, kq.bon_goc):
        return kq
    from dataclasses import replace

    cao, rong = anh_bgr.shape[:2]
    return replace(
        kq,
        bon_goc=_lay_4_goc_toan_anh(rong, cao),
        phuong_phap="toan_bo_anh",
        do_tin_cay=0.5,
        ti_le_dien_tich=1.0,
        cac_goc_noi=[90.0, 90.0, 90.0, 90.0],
        goc_nghieng_deskew=0.0,
        thong_bao="Trang giấy phủ kín khung ảnh (ngoài khung tìm được vẫn còn chữ): lấy toàn bộ ảnh để không mất chữ.",
        thieu_goc=False,
        so_goc_ngoai_bien=0,
        can_chinh_thu_cong=False,
    )


def _ep_khung_ngoai_suy(anh_bgr: np.ndarray, kq: KetQuaPhatHien) -> KetQuaPhatHien:
    """Khung ngoại suy dựng từ mặt nạ sáng thường rộng hơn giấy khi mảng nền sáng dính vào mép: ép từng cạnh về mép thật."""
    if kq.phuong_phap != "ngoai_suy_goc":
        return kq
    from dataclasses import replace

    nho, sx, sy = thu_nho_anh_de_tim_goc(anh_bgr)
    cao, rong = nho.shape[:2]
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    nen = cv2.GaussianBlur(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, k5), (5, 5), 0)
    grad: list[np.ndarray] = []
    for anh in (nen, cv2.GaussianBlur(xam, (3, 3), 0)):
        grad += [cv2.Sobel(anh, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(anh, cv2.CV_32F, 0, 1, ksize=3)]
    cu = np.asarray(kq.bon_goc, np.float64) / [sx, sy]
    moi = _ep_canh_vao_mep(cu, tuple(grad), nen.astype(np.float32), rong, cao, 0.08)
    if moi is None or not cv2.isContourConvex(moi.reshape(-1, 1, 2)):
        return kq
    cac_goc = tinh_4_goc_noi(moi)
    dt_cu, dt_moi = cv2.contourArea(cu.astype(np.float32)), cv2.contourArea(moi)
    if not all(GOC_NOI_NHO_NHAT <= g <= GOC_NOI_LON_NHAT for g in cac_goc) or not 0.8 <= dt_moi / max(dt_cu, 1.0) <= 1.15:
        return kq
    bon_goc = _quy_doi_va_kep_bien(moi, sx, sy, rong, cao, kep_trong_anh=False)
    return replace(kq, bon_goc=bon_goc, cac_goc_noi=cac_goc, ti_le_dien_tich=round(dt_moi / float(rong * cao), 4),
                   so_goc_ngoai_bien=dem_goc_ngoai_bien(bon_goc, anh_bgr.shape[1], anh_bgr.shape[0]))


def _thu_lai_neu_lay_ca_anh(anh_bgr: np.ndarray, kq: KetQuaPhatHien) -> KetQuaPhatHien:
    """Bộ dò trả về cả khung ảnh: thử tách giấy khỏi nền nhiều vân lần nữa trước khi chịu lấy cả ảnh."""
    from dataclasses import replace

    cao, rong = anh_bgr.shape[:2]
    lech = np.abs(np.asarray(kq.bon_goc) - np.asarray(_lay_4_goc_toan_anh(rong, cao))) / [rong, cao]
    if lech.max() > 0.02:
        return kq
    nho, sx, sy = thu_nho_anh_de_tim_goc(anh_bgr)
    thu = _ngoai_suy_sau_khi_lam_sach(nho, TI_LE_DIEN_TICH_TOI_THIEU, GOC_NOI_NHO_NHAT, GOC_NOI_LON_NHAT)
    if thu is None:
        return kq
    khung, ti_le, cac_goc = thu
    bon_goc = _quy_doi_va_kep_bien(khung, sx, sy, rong, cao, kep_trong_anh=False)
    so_ngoai = dem_goc_ngoai_bien(bon_goc, rong, cao)
    return replace(
        kq, bon_goc=bon_goc, phuong_phap="ngoai_suy_goc", do_tin_cay=0.6, ti_le_dien_tich=round(ti_le, 4),
        cac_goc_noi=cac_goc, goc_nghieng_deskew=None, thieu_goc=so_ngoai > 0, so_goc_ngoai_bien=so_ngoai,
        can_chinh_thu_cong=True,
        thong_bao="Đã tách tờ giấy khỏi nền nhiều vân; hãy xem lại 4 góc và kéo chỉnh nếu cần.",
    )


def _ngoai_khung_van_la_trang_giay(anh_bgr: np.ndarray, bon_goc: Sequence[Sequence[float]]) -> bool:
    """Phần ảnh nằm ngoài khung (cách khung một chút) gần như toàn giấy trắng và có chữ: khung đã bắt nhầm vào trong."""
    nho, sx, sy = thu_nho_anh_de_tim_goc(anh_bgr, 900)
    cao, rong = nho.shape[:2]
    q = np.asarray(bon_goc, dtype=np.float64) / [sx, sy]
    mn = np.zeros((cao, rong), np.uint8)
    cv2.fillPoly(mn, [np.round(q).astype(np.int32)], 255)
    le = max(5, int(0.015 * min(cao, rong)))
    vanh = cv2.bitwise_not(cv2.dilate(mn, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * le + 1, 2 * le + 1))))
    if cv2.countNonZero(vanh) < 0.03 * cao * rong:
        return False  # khung đã gần trùm hết ảnh
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    hsv = cv2.cvtColor(cv2.morphologyEx(nho, cv2.MORPH_CLOSE, k5), cv2.COLOR_BGR2HSV)
    if not cv2.countNonZero(mn):
        return False
    sang_trong = float(np.median(hsv[:, :, 2][mn > 0]))
    # màu giấy lấy theo chính phần trong khung (giấy chụp dưới đèn có thể ám xanh/vàng, độ bão hòa không thấp)
    giay_trong = (mn > 0) & (hsv[:, :, 2] >= 0.8 * sang_trong)
    bao_hoa_giay = float(np.median(hsv[:, :, 1][giay_trong])) if giay_trong.any() else 30.0
    giay = (hsv[:, :, 2] >= 0.8 * sang_trong) & (hsv[:, :, 1] <= max(60.0, bao_hoa_giay + 25))
    if float(giay[vanh > 0].mean()) < 0.85:
        return False  # ngoài khung là nền bàn / vật khác: khung là mép giấy thật
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)
    muc = cv2.adaptiveThreshold(cv2.GaussianBlur(xam, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, 15, 12)
    muc = cv2.bitwise_and(muc, vanh)
    so, _, tk, _ = cv2.connectedComponentsWithStats(muc, connectivity=8)
    if so <= 1:
        return False
    h = tk[1:, cv2.CC_STAT_HEIGHT]
    w = tk[1:, cv2.CC_STAT_WIDTH]
    co_chu = (h >= 4) & (h <= 0.05 * cao) & (w <= 0.1 * rong)
    return int(co_chu.sum()) >= 25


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


# Tờ nhỏ hơn mức này (cạnh dài, px) thì nắn ra khổ lớn hơn để chữ sau khi làm sạch không nhòe/răng cưa.
CANH_DAI_TOI_THIEU_KHI_NAN = 2000


def nan_phoi_canh(
    anh_bgr: np.ndarray,
    bon_goc: Iterable[Sequence[float]],
    tu_dong_sap_xep: bool = True,
    cho_phep_ngoai_bien: bool = True,
    mau_nen: tuple[int, int, int] = MAU_NEN_MAC_DINH,
    ti_le_mo_rong_toi_da: float = TI_LE_MO_RONG_NGOAI_BIEN_TOI_DA,
    canh_dai_toi_thieu: int = 0,
) -> np.ndarray:
    """Bước 5: Nắn phẳng phối cảnh bằng getPerspectiveTransform và warpPerspective.

    canh_dai_toi_thieu: nếu tờ trong ảnh quá nhỏ (ảnh chụp độ phân giải thấp, ảnh qua Messenger/Zalo...)
    thì nắn thẳng ra khổ lớn hơn (tối đa gấp 3) ngay trong một lần nội suy, để chữ sau bước làm sạch
    có mép mịn thay vì răng cưa và không bị trình duyệt phóng to làm nhòe. 0 = giữ đúng cỡ như trong ảnh.
    """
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
    if canh_dai_toi_thieu and max(chieu_rong_moi, chieu_cao_moi) < canh_dai_toi_thieu:
        phong = min(3.0, canh_dai_toi_thieu / float(max(chieu_rong_moi, chieu_cao_moi)))
        chieu_rong_moi = max(int(round(chieu_rong_moi * phong)), 2)
        chieu_cao_moi = max(int(round(chieu_cao_moi * phong)), 2)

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


# =====================================================================================
# NHIỀU TÀI LIỆU TRONG MỘT ẢNH
# =====================================================================================
# Ý tưởng: mép giấy là các đoạn thẳng dài. Gom chúng thành đường thẳng (kể cả 4 viền ảnh),
# thử mọi bộ 2 cặp đường gần song song, giữ tứ giác nào:
#   - có mép thật bám theo phần lớn chu vi (độ bám cạnh), mỗi cạnh đều có mép,
#   - bên trong gần như toàn là giấy (sáng, ít màu) (độ phủ giấy),
# rồi chọn tham lam, bỏ tứ giác trùng hoặc nằm gọn trong tờ đã chọn (khung bảng, ảnh in...).
# Cách này tìm được cả hình đầy đủ của tờ bị tờ khác đè một phần, miễn mép của nó còn thấy.

CHIEU_CAO_NHIEU_TL = 900
TI_LE_DIEN_TICH_TL_NHO_NHAT = 0.03
TI_LE_DIEN_TICH_BI_CHE_NHO_NHAT = 0.04  # phần nhìn thấy của tờ bị đè phải >= 4% ảnh
NGUONG_BAO_HOA_GIAY = 40       # tờ bị đè: >= 85% điểm nhìn thấy có độ bão hòa dưới mức này
NGUONG_NEN_NHIEU_MAU = 110  # độ bão hòa trung vị của nền; từ mức này coi là nền màu (gỗ...)
NGUONG_MEP_GIUA_GIAY = 0.08  # cạnh giữa giấy cần tối thiểu tỉ lệ này có mép trên ảnh đã xóa chữ
NGUONG_LOANG_MAU = 0.12  # tỉ lệ điểm loang màu tối đa trong khung một tờ giấy
NGUONG_KHUNG_NHIEU_CHU = 80  # có ít nhất một khung nhiều chữ cỡ này...
NGUONG_KHUNG_IT_CHU = 12     # ...thì bỏ các khung ít chữ hơn mức này (không phải tờ tài liệu)
SO_CAP_TOI_DA = 300  # số cặp đường song song tối đa đem ghép tứ giác (giới hạn thời gian chạy)
NGUONG_BAM_CANH = 0.75        # tỉ lệ chu vi có mép thật
NGUONG_BAM_CANH_TUNG_CANH = 0.4
NGUONG_PHU_GIAY = 0.85
NGUONG_TRONG_LA_GIAY = 0.7    # mỗi cạnh: ít nhất 70% điểm ngay phía trong là giấy
NGUONG_GRADIENT_MEP = 60.0    # Sobel 3x3 trên ảnh 0-255 đã làm mờ; bước sáng ~15 mức xám
SO_DUONG_TOI_DA = 80
GOC_LECH_CAP_DOI_DIEN = 28.0  # lượt 2: độ lệch hướng tối đa giữa hai mép đối nhau (phối cảnh mạnh)
GIOI_HAN_NGOAI_ANH = 0.25     # góc tứ giác được nằm ngoài ảnh tối đa 25% kích thước ảnh (tờ bị cắt ở mép)
TI_LE_PHU_KIN_ANH = 0.75      # tờ chiếm từ mức này diện tích ảnh: không ngoại suy cạnh bị viền ảnh cắt


@dataclass
class TaiLieuPhatHien:
    """Một tài liệu tìm được, tọa độ theo ảnh gốc, thứ tự [Trên-Trái, Trên-Phải, Dưới-Phải, Dưới-Trái]."""

    bon_goc: list[list[float]]
    ti_le_dien_tich: float
    do_bam_canh: float
    do_phu_giay: float
    do_tin_cay: float
    cham_vien_anh: bool = False   # có cạnh nằm trên viền ảnh: tờ có thể bị cắt mất một phần
    chong_tai_lieu_khac: bool = False  # chồng lên / bị chồng bởi tờ khác đã tìm thấy
    bi_che: bool = False          # tờ nằm dưới, khung được dựng lại từ phần nhìn thấy
    vung_thay: list[list[float]] | None = None  # đa giác phần nhìn thấy (tọa độ ảnh gốc), chỉ có khi bi_che
    them_tay: bool = False        # do người dùng thêm (app tự tìm sót), góc ban đầu chỉ là khung gợi ý

    def sang_dict(self) -> dict:
        return asdict(self)


def _them_giay_bi_bong(anh, mat_na, sang, bao_hoa, nguong_sang, k5, md):
    """Bóng người/đèn hắt lên giấy thường ám màu (độ bão hòa 60..90) nên bị loại khỏi mặt nạ "ít màu". Lấy lại các
    mảng đủ sáng, phẳng lì (không vân như đá/gỗ) và nằm phần lớn giữa giấy (viền của mảng chủ yếu tiếp giáp giấy)."""
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY).astype(np.float32)
    xc = cv2.GaussianBlur(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, k5), (5, 5), 0)
    tb = cv2.blur(xc, (9, 9))
    do_lech = np.sqrt(np.maximum(cv2.blur(xc * xc, (9, 9)) - tb * tb, 0))
    # bóng đổ (điện thoại, tay, người): giấy tối hẳn đi nhưng vẫn ít màu và phẳng; ngưỡng sáng tính theo mặt giấy sáng
    sang_giay = float(np.median(sang[mat_na > 0])) if mat_na.any() else 200.0
    them = ((sang >= 0.4 * sang_giay) & (bao_hoa < 90) & (do_lech < 6) & (mat_na == 0)).astype(np.uint8)
    them = cv2.morphologyEx(them, cv2.MORPH_OPEN, k5)
    so, nhan, tk, _ = cv2.connectedComponentsWithStats(them, connectivity=8)
    k7 = np.ones((7, 7), np.uint8)
    for i in range(1, so):
        if tk[i, cv2.CC_STAT_AREA] < (0.03 * md) ** 2:
            continue
        x, y, w, h = tk[i, cv2.CC_STAT_LEFT], tk[i, cv2.CC_STAT_TOP], tk[i, cv2.CC_STAT_WIDTH], tk[i, cv2.CC_STAT_HEIGHT]
        x0, y0 = max(0, x - 4), max(0, y - 4)
        x1, y1 = min(anh.shape[1], x + w + 4), min(anh.shape[0], y + h + 4)
        c = (nhan[y0:y1, x0:x1] == i).astype(np.uint8)
        vien = cv2.dilate(c, k7) - c
        if ((vien > 0) & (mat_na[y0:y1, x0:x1] > 0)).sum() >= 0.5 * max(1, int(vien.sum())):
            mat_na[y0:y1, x0:x1][c > 0] = 255
    return mat_na


def _mat_na_giay_ca_bong(anh: np.ndarray, mat_na: np.ndarray) -> np.ndarray:
    """Mặt nạ giấy nới rộng, chỉ dùng để kiểm "phía trong cạnh là giấy": thêm các vùng phẳng lì, không quá tối, không
    quá màu (giấy bị bóng tay/điện thoại đổ lên thường tối và ám màu). Nền đá/gỗ có vân nên không lọt vào."""
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY).astype(np.float32)
    xc = cv2.GaussianBlur(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, k5), (5, 5), 0)
    tb = cv2.blur(xc, (9, 9))
    do_lech = np.sqrt(np.maximum(cv2.blur(xc * xc, (9, 9)) - tb * tb, 0))
    hsv = cv2.cvtColor(cv2.morphologyEx(anh, cv2.MORPH_CLOSE, k5), cv2.COLOR_BGR2HSV)
    sang_giay = float(np.median(hsv[:, :, 2][mat_na > 0])) if mat_na.any() else 200.0
    phang = ((do_lech < 5) & (hsv[:, :, 2] >= 0.35 * sang_giay) & (hsv[:, :, 1] < 140)).astype(np.uint8) * 255
    phang = cv2.morphologyEx(phang, cv2.MORPH_OPEN, k5)
    phang[mat_na > 0] = 0
    # chỉ giữ mảng nằm phần lớn giữa giấy (viền tiếp giáp giấy): nền đá phẳng tối ở xa tờ giấy không được tính
    so, nhan, tk, _ = cv2.connectedComponentsWithStats(phang, connectivity=8)
    kq = mat_na.copy()
    k7 = np.ones((7, 7), np.uint8)
    for i in range(1, so):
        x, y, w, h = tk[i, cv2.CC_STAT_LEFT], tk[i, cv2.CC_STAT_TOP], tk[i, cv2.CC_STAT_WIDTH], tk[i, cv2.CC_STAT_HEIGHT]
        x0, y0 = max(0, x - 4), max(0, y - 4)
        x1, y1 = min(anh.shape[1], x + w + 4), min(anh.shape[0], y + h + 4)
        c = (nhan[y0:y1, x0:x1] == i).astype(np.uint8)
        vien = cv2.dilate(c, k7) - c
        if ((vien > 0) & (mat_na[y0:y1, x0:x1] > 0)).sum() >= 0.4 * max(1, int(vien.sum())):
            kq[y0:y1, x0:x1][c > 0] = 255
    return kq


def _lap_hinh_trong_trang(mat_na: np.ndarray) -> np.ndarray:
    """Hình ảnh, ô tô màu in trên trang là "lỗ" trong mặt nạ giấy nhưng vẫn thuộc trang: lấp lại.

    Chỉ lấp lỗ được giấy bao kín và nhỏ hơn phần giấy bao quanh nó (khoảng nền hở giữa mấy tờ xếp vòng thì to)."""
    bao, cap = cv2.findContours(mat_na, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if cap is None:
        return mat_na
    ra = mat_na.copy()
    for i, c in enumerate(bao):
        cha = cap[0][i][3]
        if cha < 0:
            continue
        dt = cv2.contourArea(c)
        if dt < 0.5 * cv2.contourArea(bao[cha]):
            cv2.drawContours(ra, [c], -1, 255, -1)
    return ra


def _mat_na_giay(anh: np.ndarray) -> np.ndarray:
    """Vùng giấy: sáng (Otsu trên kênh V) và ít màu. Chỉ đóng nhẹ trước khi lấy màu để không lấp khe giữa các tờ."""
    md = min(anh.shape[:2])
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    hsv = cv2.cvtColor(cv2.morphologyEx(anh, cv2.MORPH_CLOSE, k5), cv2.COLOR_BGR2HSV)
    bao_hoa, sang = hsv[:, :, 1], hsv[:, :, 2]
    nguong_sang, _ = cv2.threshold(sang, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mat_na = ((sang >= nguong_sang) & (bao_hoa < 60)).astype(np.uint8) * 255
    # nền bàn nhiều màu (gỗ, vải màu): màu tách giấy với nền tốt hơn độ sáng. Phần giấy bị bóng người/bóng đèn tối
    # hơn ngưỡng Otsu sáng nhưng vẫn gần như không màu, nên lấy thêm theo độ bão hòa.
    nguong_bh, _ = cv2.threshold(bao_hoa, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    it_mau = bao_hoa <= nguong_bh
    if it_mau.any() and (~it_mau).any() and np.median(bao_hoa[~it_mau]) >= NGUONG_NEN_NHIEU_MAU:
        sang_giay = float(np.median(sang[(sang >= nguong_sang) & (bao_hoa < 60)])) if mat_na.any() else 200.0
        mat_na |= ((bao_hoa < min(60.0, 0.6 * nguong_bh)) & (sang >= 0.45 * sang_giay)).astype(np.uint8) * 255
    mat_na = _them_giay_bi_bong(anh, mat_na, sang, bao_hoa, nguong_sang, k5, md)
    k_lon = cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, md // 45) | 1,) * 2)
    mat_na = cv2.morphologyEx(mat_na, cv2.MORPH_CLOSE, k_lon)  # lấp lỗ do chữ
    return _lap_hinh_trong_trang(cv2.morphologyEx(mat_na, cv2.MORPH_OPEN, k5))


def _doan_thang_dai(anh_xam: np.ndarray, do_dai_toi_thieu: float) -> np.ndarray:
    """Đoạn thẳng (N, 4) từ ảnh đã xóa chữ và ảnh gần gốc (bắt mép giấy chồng giấy, độ tương phản thấp)."""
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    da_xoa_chu = cv2.GaussianBlur(cv2.morphologyEx(anh_xam, cv2.MORPH_CLOSE, k5), (5, 5), 0)
    gan_goc = cv2.GaussianBlur(anh_xam, (3, 3), 0)
    cac_doan: list[np.ndarray] = []
    if hasattr(cv2, "createLineSegmentDetector"):
        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        for anh in (da_xoa_chu, gan_goc):
            kq = lsd.detect(anh)[0]
            if kq is not None:
                cac_doan.append(kq.reshape(-1, 4))
    else:  # bản OpenCV không có LSD
        bien = cv2.Canny(da_xoa_chu, 15, 45)
        kq = cv2.HoughLinesP(bien, 1, np.pi / 360, threshold=int(do_dai_toi_thieu * 0.6),
                             minLineLength=int(do_dai_toi_thieu), maxLineGap=5)
        if kq is not None:
            cac_doan.append(kq.reshape(-1, 4))  # OpenCV 4.x trả (N,1,4), 5.x trả (N,4)
    if not cac_doan:
        return np.zeros((0, 4))
    doan = np.vstack(cac_doan).astype(np.float64)
    do_dai = np.hypot(doan[:, 2] - doan[:, 0], doan[:, 3] - doan[:, 1])
    return doan[do_dai >= do_dai_toi_thieu]


def _gom_duong_thang(doan: np.ndarray, rong: int, cao: int) -> list[tuple[float, float, bool]]:
    """Gộp đoạn cùng nằm trên một đường. Đường biểu diễn (theta, rho, la_vien_anh); pháp tuyến (-sin, cos)."""
    md = min(rong, cao)
    da_gom: list[list] = []
    do_dai = np.hypot(doan[:, 2] - doan[:, 0], doan[:, 3] - doan[:, 1])
    for idx in np.argsort(-do_dai):
        x1, y1, x2, y2 = doan[idx]
        theta = float(np.arctan2(y2 - y1, x2 - x1) % np.pi)
        rho = float(-np.sin(theta) * x1 + np.cos(theta) * y1)
        for duong in da_gom:
            lech = abs(theta - duong[0])
            cung_chieu = lech < np.pi / 2
            lech = min(lech, np.pi - lech)
            if lech < np.radians(1.0) and abs((rho if cung_chieu else -rho) - duong[1]) < 0.005 * md:
                break
        else:
            da_gom.append([theta, rho])
            if len(da_gom) >= SO_DUONG_TOI_DA:
                break
    ket_qua = [(t, r, False) for t, r in da_gom]
    ket_qua += [(0.0, 0.0, True), (0.0, float(cao - 1), True),
                (np.pi / 2, 0.0, True), (np.pi / 2, -float(rong - 1), True)]
    return ket_qua


def _mat_na_cat(diem_nguyen: np.ndarray, rong: int, cao: int):
    """Tô đa giác (tọa độ nguyên) trên mặt nạ chỉ bằng khung bao giao với ảnh. Kết quả từng điểm ảnh giống hệt tô trên
    mặt nạ cả ảnh (dời nguyên không đổi cách tô). Trả (mặt nạ hoặc None nếu nằm ngoài ảnh, (x0, y0, x1, y1))."""
    x0 = max(0, int(diem_nguyen[:, 0].min())); y0 = max(0, int(diem_nguyen[:, 1].min()))
    x1 = min(rong, int(diem_nguyen[:, 0].max()) + 1); y1 = min(cao, int(diem_nguyen[:, 1].max()) + 1)
    if x1 <= x0 or y1 <= y0:
        return None, (0, 0, 1, 1)
    mn = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mn, [diem_nguyen - np.array([x0, y0], np.int32)], 255)
    return mn, (x0, y0, x1, y1)


def _giao_diem(a: tuple, b: tuple) -> np.ndarray | None:
    ma_tran = np.array([[-np.sin(a[0]), np.cos(a[0])], [-np.sin(b[0]), np.cos(b[0])]])
    if abs(np.linalg.det(ma_tran)) < 1e-6:
        return None
    return np.linalg.solve(ma_tran, np.array([a[1], b[1]]))


def _diem_co_mep(diem: np.ndarray, phap: np.ndarray, gx: np.ndarray, gy: np.ndarray, rong: int, cao: int) -> np.ndarray:
    """Trong khoảng ±3 px theo pháp tuyến có gradient đủ mạnh và vuông góc với cạnh hay không (mỗi điểm)."""
    lech = np.arange(-3, 4)
    vung = diem[:, None, :] + lech[None, :, None] * phap[None, None, :]
    vx = np.round(vung[..., 0]).astype(int).clip(0, rong - 1)
    vy = np.round(vung[..., 1]).astype(int).clip(0, cao - 1)
    tx, ty = gx[vy, vx], gy[vy, vx]
    chieu = np.abs(tx * phap[0] + ty * phap[1])
    return ((chieu >= NGUONG_GRADIENT_MEP) & (chieu >= 0.75 * (np.hypot(tx, ty) + 1e-6))).any(axis=1)


def _do_bam_canh(
    tu_giac: np.ndarray,
    grad: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    mat_na: np.ndarray,
    rong: int,
    cao: int,
) -> tuple[float, float, float]:
    """Đánh giá 4 cạnh của tứ giác.

    Trả (tỉ lệ chu vi có mép thật, tỉ lệ thấp nhất trong 4 cạnh, tỉ lệ thấp nhất "phía trong cạnh là giấy").
    Mép thật = gradient đủ mạnh và vuông góc với cạnh (vân đá, vân gỗ, nếp vải chạy lung tung nên không tính).
    Hai nguồn gradient: ảnh đã xóa chữ (mép giấy/nền) và ảnh gần gốc (khe tối mảnh giữa hai tờ sát nhau).
    Điểm nằm trên viền ảnh luôn được tính.
    """
    bam, tung_canh, trong_min = _do_bam_canh_chi_tiet(tu_giac, grad, mat_na, rong, cao)
    return bam, (min(tung_canh) if tung_canh else 0.0), trong_min


def _do_bam_canh_chi_tiet(
    tu_giac: np.ndarray,
    grad: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    mat_na: np.ndarray,
    rong: int,
    cao: int,
    dung_som: bool = False,
    bo_nho: dict | None = None,
) -> tuple[float, list[float], float]:
    """Như _do_bam_canh nhưng trả độ bám của TỪNG cạnh: (tỉ lệ chung, [4 cạnh], tỉ lệ thấp nhất phía trong là giấy).
    dung_som: dừng ngay khi một cạnh có phía trong không phải giấy (khung đó chắc chắn bị loại) cho nhanh."""
    gx1, gy1, gx2, gy2 = grad
    tam = tu_giac.mean(axis=0)
    tong = 0
    co = 0.0
    tung_canh, trong_giay = [], []
    for i in range(4):
        p, r = tu_giac[i], tu_giac[(i + 1) % 4]
        do_dai = float(np.hypot(*(r - p)))
        if do_dai < 1:
            return 0.0, [0.0] * 4, 0.0
        huong = (r - p) / do_dai
        phap = np.array([-huong[1], huong[0]])
        dao = bool(np.dot(tam - (p + r) / 2, phap) < 0)
        if dao:
            phap = -phap  # pháp tuyến hướng vào trong tứ giác
        n = max(2, int(do_dai / 3))
        # cùng một cạnh (cùng hai đầu mút, cùng phía trong) xuất hiện ở rất nhiều tứ giác ứng viên: nhớ kết quả
        khoa = (float(p[0]), float(p[1]), float(r[0]), float(r[1]), dao) if bo_nho is not None else None
        if khoa is not None and khoa in bo_nho:
            tg_i, ty_le = bo_nho[khoa]
            trong_giay.append(tg_i)
            if dung_som and tg_i < NGUONG_TRONG_LA_GIAY:
                return 0.0, [0.0] * 4, tg_i
            tung_canh.append(ty_le)
            if dung_som and ty_le < 0.15:
                return 0.0, [0.0] * 4, min(trong_giay)
            tong += n
            co += ty_le * n
            continue
        diem = p + (r - p) * np.linspace(0.03, 0.97, n)[:, None]

        trong = np.round(diem + phap * 8).astype(int)  # điểm phía trong cạnh 8 px phải là giấy
        trong_giay.append(float((mat_na[trong[:, 1].clip(0, cao - 1), trong[:, 0].clip(0, rong - 1)] > 0).mean()))
        if dung_som and trong_giay[-1] < NGUONG_TRONG_LA_GIAY:
            if khoa is not None:
                bo_nho[khoa] = (trong_giay[-1], -1.0)  # ty_le chưa tính; lần sau cũng dừng ở bước trên
            return 0.0, [0.0] * 4, trong_giay[-1]

        x0, y0 = np.round(diem[:, 0]).astype(int), np.round(diem[:, 1]).astype(int)
        tren_vien = (x0 <= 3) | (y0 <= 3) | (x0 >= rong - 4) | (y0 >= cao - 4)
        ok1 = tren_vien | _diem_co_mep(diem, phap, gx1, gy1, rong, cao)
        ok2 = ok1 | _diem_co_mep(diem, phap, gx2, gy2, rong, cao)
        ty_le = float(ok2.mean())
        # cạnh nằm giữa giấy (hai bên đều là giấy) mà ảnh đã xóa chữ hoàn toàn không có mép: đó là một dòng chữ đậm
        # hay đường kẻ bảng, không phải mép tờ. Mép thật giữa hai tờ chồng nhau luôn để lại chút bóng/khe.
        ngoai = np.round(diem - phap * 8).astype(int)
        trong_anh = (ngoai[:, 0] >= 0) & (ngoai[:, 1] >= 0) & (ngoai[:, 0] < rong) & (ngoai[:, 1] < cao)
        if trong_anh.mean() > 0.8:
            ngoai_giay = float((mat_na[ngoai[trong_anh, 1], ngoai[trong_anh, 0]] > 0).mean())
            if ngoai_giay >= 0.8 and float(ok1[~tren_vien].mean() if (~tren_vien).any() else 1.0) < NGUONG_MEP_GIUA_GIAY:
                ty_le = 0.0
        if khoa is not None:
            bo_nho[khoa] = (trong_giay[-1], ty_le)
        tung_canh.append(ty_le)
        if dung_som and ty_le < 0.15:  # dưới mức tối thiểu của cả lượt dễ dãi
            return 0.0, [0.0] * 4, min(trong_giay)
        tong += n
        co += ty_le * n
    return co / tong, tung_canh, min(trong_giay)


def _ti_le_chu_vi_ngoai_anh(tu_giac: np.ndarray, rong: int, cao: int) -> float:
    t = np.asarray(tu_giac)
    if t[:, 0].min() >= 0 and t[:, 1].min() >= 0 and t[:, 0].max() <= rong - 1 and t[:, 1].max() <= cao - 1:
        return 0.0  # ảnh là hình lồi: mọi điểm trên cạnh nối hai góc trong ảnh cũng nằm trong ảnh
    diem = np.concatenate([
        tu_giac[i] + (tu_giac[(i + 1) % 4] - tu_giac[i]) * np.linspace(0, 1, 50, endpoint=False)[:, None]
        for i in range(4)
    ])
    ngoai = (diem[:, 0] < 0) | (diem[:, 1] < 0) | (diem[:, 0] > rong - 1) | (diem[:, 1] > cao - 1)
    return float(ngoai.mean())


def _thay_canh_vien_anh(
    tu_giac: np.ndarray,
    bo_duong: tuple,
    vung_tu_giac: np.ndarray,
    mat_na: np.ndarray,
    grad: tuple | None = None,
    to_khac: np.ndarray | None = None,
) -> np.ndarray:
    """Tờ bị cắt ở mép ảnh: cạnh nằm trên viền ảnh KHÔNG phải mép giấy. Dùng nó để nắn sẽ làm chữ xiên
    (viền ảnh thẳng đứng/ngang, còn mép giấy thật nghiêng theo phối cảnh).

    Thay mỗi cạnh viền ảnh bằng:
      1. đoạn mép giấy THẬT còn thấy ở phía đó (vd. mép trái lộ ra gần góc trên-trái rồi mới chạy ra ngoài ảnh),
         nếu có: giữ đúng độ nghiêng thật của mép, không đoán;
      2. nếu không có, cạnh đối diện là mép thật và tờ không phủ gần kín ảnh: đường song song với cạnh đối diện,
         đi qua điểm giấy xa nhất còn nhìn thấy;
      3. còn lại: giữ viền ảnh.
    Góc mới có thể nằm ngoài ảnh; khi nắn, phần ngoài ảnh được bù màu nền.
    bo_duong = (i, k, j, l): i // j và k // l là hai cặp cạnh đối nhau.
    """
    i, k, j, l = bo_duong
    if not any(d[2] for d in bo_duong):
        return tu_giac
    giay = cv2.bitwise_and(vung_tu_giac, mat_na)
    ys, xs = np.nonzero(giay)
    if len(xs) == 0:
        return tu_giac
    diem_giay = np.stack([xs, ys], axis=1).astype(np.float64)
    phu_kin_anh = cv2.countNonZero(vung_tu_giac) >= TI_LE_PHU_KIN_ANH * vung_tu_giac.size

    # mép thật trên đường bao phần giấy nhìn thấy của tờ này
    mep_that: list[tuple[float, float, float]] = []
    if grad is not None:
        cao_, rong_ = mat_na.shape[:2]
        cac_bao, _ = cv2.findContours(
            cv2.morphologyEx(giay, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cac_bao:
            khac = np.zeros((cao_, rong_), bool) if to_khac is None else cv2.dilate(
                to_khac, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))) > 0
            mep_that = _mep_that_tu_duong_bao(max(cac_bao, key=cv2.contourArea), khac, rong_, cao_, grad)

    def _lech(a: float, b: float) -> float:
        d = abs(a - b) % np.pi
        return min(d, np.pi - d)

    def _mep_that_thay_cho(canh: tuple, doi_dien: tuple) -> tuple | None:
        """Mép thật cùng phía với cạnh viền ảnh `canh`, gần hướng cạnh đối diện, giấy nằm trọn về một phía."""
        tot = None
        for m in mep_that:
            if doi_dien[2] or _lech(m[0], doi_dien[0]) > np.radians(25):
                continue
            pm = np.array([-np.sin(m[0]), np.cos(m[0])])
            kc = diem_giay @ pm - m[1]
            if not (np.mean(kc <= 4) > 0.98 or np.mean(kc >= -4) > 0.98):
                continue  # đường này cắt ngang phần giấy: không phải mép ngoài
            # phải nằm về phía cạnh viền ảnh, không phải trùng cạnh đối diện
            pd = np.array([-np.sin(doi_dien[0]), np.cos(doi_dien[0])])
            tam_giay = diem_giay.mean(axis=0)
            mep_tai_tam = tam_giay - (tam_giay @ pm - m[1]) * pm
            canh_tai_tam = tam_giay - (tam_giay @ np.array([-np.sin(canh[0]), np.cos(canh[0])]) - canh[1]) * np.array(
                [-np.sin(canh[0]), np.cos(canh[0])])
            if np.sign((mep_tai_tam - tam_giay) @ pd) != np.sign((canh_tai_tam - tam_giay) @ pd):
                continue
            if tot is None or m[2] > tot[2]:
                tot = m
        return None if tot is None else (tot[0], tot[1], False)

    def _thay(canh: tuple, doi_dien: tuple) -> tuple:
        if not canh[2]:
            return canh
        that = _mep_that_thay_cho(canh, doi_dien)
        if that is not None:
            return that
        # Không có mép thật thì chỉ ngoại suy khi tờ nhỏ so với ảnh và cạnh đối diện là mép thật. Giấy phủ kín bề
        # ngang/dọc (hai cạnh đối đều là viền ảnh) hoặc chiếm gần hết ảnh: phần bị cắt không đoán được, và hướng cạnh
        # đối diện đã méo do phối cảnh nên ngoại suy theo nó làm xoay cả khung. Giữ viền ảnh (độ nghiêng của chữ
        # do bước nắn dòng chữ xử lý sau).
        if doi_dien[2] or phu_kin_anh:
            return canh
        theta = doi_dien[0]
        phap = np.array([-np.sin(theta), np.cos(theta)])
        chieu = diem_giay @ phap
        # cạnh viền ảnh nằm ở phía nào so với cạnh đối diện?
        tam_canh = phap @ np.array([-np.sin(canh[0]), np.cos(canh[0])]) * canh[1]
        tam_doi = doi_dien[1] * float(phap @ np.array([-np.sin(doi_dien[0]), np.cos(doi_dien[0])]))
        rho = float(chieu.max()) if tam_canh >= tam_doi else float(chieu.min())
        return (theta, rho, False)

    i2, j2 = _thay(i, j), _thay(j, i)
    k2, l2 = _thay(k, l), _thay(l, k)
    diem4 = [_giao_diem(i2, k2), _giao_diem(k2, j2), _giao_diem(j2, l2), _giao_diem(l2, i2)]
    if any(p is None for p in diem4):
        return tu_giac
    moi = sap_xep_4_goc(np.array(diem4)).astype(np.float64)
    cao, rong = mat_na.shape[:2]
    if (not cv2.isContourConvex(moi.astype(np.float32).reshape(-1, 1, 2))
            or not all(55.0 <= g <= 125.0 for g in tinh_4_goc_noi(moi))
            or (np.abs(moi) > 3 * max(rong, cao)).any()):
        return tu_giac

    def _meo(q: np.ndarray) -> float:
        d = [float(np.hypot(*(q[(z + 1) % 4] - q[z]))) for z in range(4)]
        return max(max(d[0], d[2]) / max(1.0, min(d[0], d[2])), max(d[1], d[3]) / max(1.0, min(d[1], d[3])))

    # mép thay thế ngắn/nhiễu có thể xòe hẳn ra ngoài ảnh: hai cạnh đối chênh nhau quá nhiều so với khung cũ thì bỏ
    if _meo(moi) > 1.35 and _meo(moi) > 1.25 * _meo(np.asarray(tu_giac, np.float64)):
        return tu_giac
    return moi


def _duong_qua_diem(theta: float, diem: np.ndarray) -> tuple[float, float, bool]:
    return (theta, float(-np.sin(theta) * diem[0] + np.cos(theta) * diem[1]), False)


def _mep_that_tu_duong_bao(
    bao: np.ndarray,
    gan_to_tren: np.ndarray,
    rong: int,
    cao: int,
    grad: tuple,
) -> list[tuple[float, float, float]]:
    """Các mép giấy THẬT trên đường bao phần nhìn thấy: đoạn không nằm trên viền ảnh, không tiếp giáp tờ đè lên.

    Mỗi đoạn liền mạch được tách thành các đoạn thẳng (Douglas-Peucker) rồi khớp đường thẳng bằng fitLine.
    Trả [(theta, rho, do_dai)] với đường biểu diễn như _gom_duong_thang. Đoạn cùng một đường được gộp lại.
    """
    md = min(rong, cao)
    diem = bao.reshape(-1, 2)
    x, y = diem[:, 0], diem[:, 1]
    tu_do = (x > 4) & (y > 4) & (x < rong - 5) & (y < cao - 5) & ~gan_to_tren[y.clip(0, cao - 1), x.clip(0, rong - 1)]
    n = len(diem)
    if n < 10 or tu_do.all() is False and not tu_do.any():
        return []
    # xoay vòng để bắt đầu ở một điểm KHÔNG tự do (nếu có), tránh cắt đôi một đoạn mép
    bat_dau = int(np.argmin(tu_do)) if not tu_do.all() else 0
    diem = np.roll(diem, -bat_dau, axis=0)
    tu_do = np.roll(tu_do, -bat_dau)

    gx1, gy1, gx2, gy2 = grad
    doan: list[tuple[float, float, float]] = []
    i = 0
    while i < n:
        if not tu_do[i]:
            i += 1
            continue
        j = i
        while j < n and tu_do[j]:
            j += 1
        chuoi = diem[i:j]
        i = j
        if len(chuoi) < 0.05 * md:
            continue
        dinh = cv2.approxPolyDP(chuoi.reshape(-1, 1, 2).astype(np.int32), max(3.0, 0.006 * md), False).reshape(-1, 2)
        # chỉ số của các đỉnh trên chuỗi
        chi_so = [int(np.argmin(np.abs(chuoi - d).sum(axis=1))) for d in dinh]
        for a, b in zip(chi_so[:-1], chi_so[1:]):
            if b - a < 0.05 * md:
                continue
            p = chuoi[a:b + 1].astype(np.float32)
            vx, vy, x0, y0 = cv2.fitLine(p, cv2.DIST_HUBER, 0, 0.01, 0.01).flatten()
            theta = float(np.arctan2(vy, vx) % np.pi)
            rho = float(-np.sin(theta) * x0 + np.cos(theta) * y0)
            phap = np.array([-np.sin(theta), np.cos(theta)])
            co_mep = (_diem_co_mep(p.astype(np.float64), phap, gx1, gy1, rong, cao)
                      | _diem_co_mep(p.astype(np.float64), phap, gx2, gy2, rong, cao))
            if co_mep.mean() < 0.6:
                continue  # đường bao đi qua chỗ không có mép rõ (bóng, nếp gấp): không tin
            doan.append((theta, rho, float(len(p))))

    # gộp đoạn cùng đường (cùng hướng, gần nhau)
    gop: list[list[float]] = []
    for theta, rho, dai in sorted(doan, key=lambda d: -d[2]):
        for g in gop:
            lech = abs(theta - g[0])
            cung = lech < np.pi / 2
            lech = min(lech, np.pi - lech)
            if lech < np.radians(4) and abs((rho if cung else -rho) - g[1]) < 0.015 * md:
                g[2] += dai
                break
        else:
            gop.append([theta, rho, dai])
    return [(g[0], g[1], g[2]) for g in gop]


def _hoan_thien_to_bi_che(
    vung: np.ndarray,
    duong: list[tuple[float, float, bool]],
    grad: tuple,
    mat_na: np.ndarray,
    tren_cung: np.ndarray,
    rong: int,
    cao: int,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Dựng khung đầy đủ cho tờ bị tờ khác đè (và/hoặc bị cắt khỏi ảnh) từ phần nhìn thấy `vung`.

    Chỉ dùng mép THẬT của chính tờ đó (không phải mép tờ đè lên, không phải viền ảnh) để lấy hướng;
    phía nào có mép thật thì bám mép thật, phía bị che / bị cắt thì đặt cạnh song song đi qua điểm xa nhất
    của phần nhìn thấy. Trả (tứ giác, đa giác phần nhìn thấy, độ bám mép) hoặc None.
    """
    cac_duong_bao, _ = cv2.findContours(vung, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cac_duong_bao:
        return None
    bao = max(cac_duong_bao, key=cv2.contourArea)
    diem_bao = bao.reshape(-1, 2).astype(np.float64)

    gan_to_tren = cv2.dilate(tren_cung, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))) > 0

    mep_that = _mep_that_tu_duong_bao(bao, gan_to_tren, rong, cao, grad)
    if not mep_that:
        return None

    def _lech(a: float, b: float) -> float:
        d = abs(a - b) % np.pi
        return min(d, np.pi - d)

    # hai nhóm hướng: theo mép dài nhất (A) và gần vuông góc với nó (B). Chụp nghiêng nên cho lệch tới 30 độ.
    mep_that.sort(key=lambda m: -m[2])
    theta_a = mep_that[0][0]
    nhom = {"a": [m for m in mep_that if _lech(m[0], theta_a) <= np.radians(30)],
            "b": [m for m in mep_that if abs(_lech(m[0], theta_a) - np.pi / 2) <= np.radians(30)]}
    theta_b = max(nhom["b"], key=lambda m: m[2])[0] if nhom["b"] else (theta_a + np.pi / 2) % np.pi

    def _hai_canh(theta_nhom: float, ds_mep: list) -> list[tuple]:
        """Hai cạnh đối nhau theo một hướng: phía nào có mép thật thì dùng mép thật, còn lại dựng tiếp tuyến."""
        phap = np.array([-np.sin(theta_nhom), np.cos(theta_nhom)])
        chieu = diem_bao @ phap
        thap, cao_ = float(chieu.min()), float(chieu.max())
        ben_thap, ben_cao = [], []
        for m in ds_mep:
            pm = np.array([-np.sin(m[0]), np.cos(m[0])])
            # phần nhìn thấy nằm phía nào của mép này? Mép ở phía "thấp" theo pháp tuyến nhóm nếu giấy nằm về phía
            # tăng của pháp tuyến nhóm. Không đo vị trí tại tâm: hai mép đối nhau không song song khi chụp nghiêng.
            phia_giay = float(np.median(diem_bao @ pm - m[1]))
            huong = 1.0 if float(pm @ phap) >= 0 else -1.0
            (ben_thap if phia_giay * huong > 0 else ben_cao).append((m, m[2]))
        canh = []
        for ds_ben, cuc, ham in ((ben_thap, thap, min), (ben_cao, cao_, max)):
            if ds_ben:
                m = max(ds_ben, key=lambda t: t[1])[0]  # phía đó có nhiều mép: lấy mép dài nhất (đáng tin nhất)
                canh.append((m[0], m[1], False))
            else:
                p_cuc = diem_bao[int(np.argmin(chieu) if ham is min else np.argmax(chieu))]
                canh.append(_duong_qua_diem(theta_nhom, p_cuc))
        return canh

    a1, a2 = _hai_canh(theta_a, nhom["a"])
    b1, b2 = _hai_canh(theta_b, nhom["b"])
    cac_canh = [a1, a2, b1, b2]
    a1, a2, b1, b2 = cac_canh
    diem4 = [_giao_diem(a1, b1), _giao_diem(b1, a2), _giao_diem(a2, b2), _giao_diem(b2, a1)]
    if any(p is None for p in diem4):
        return None
    tg = sap_xep_4_goc(np.array(diem4)).astype(np.float64)
    if not cv2.isContourConvex(tg.astype(np.float32).reshape(-1, 1, 2)):
        return None
    if not all(55.0 <= g <= 125.0 for g in tinh_4_goc_noi(tg)):
        return None
    if (np.abs(tg) > 3 * max(rong, cao)).any():
        return None

    # tứ giác phải chứa gần trọn phần nhìn thấy, và phần trong ảnh của nó gần như toàn giấy
    # (phần bị che vẫn là giấy của tờ trên; phần ngoài ảnh thì không biết, bỏ qua)
    mn = np.zeros((cao, rong), np.uint8)
    cv2.fillPoly(mn, [np.round(tg).astype(np.int32)], 255)
    dt_vung = max(1, cv2.countNonZero(vung))
    if cv2.countNonZero(cv2.bitwise_and(mn, vung)) / dt_vung < 0.9:
        return None
    dt_tg_trong_anh = max(1, cv2.countNonZero(mn))
    if cv2.countNonZero(cv2.bitwise_and(mn, cv2.bitwise_not(mat_na))) / dt_tg_trong_anh > 0.12:
        return None

    da_giac = cv2.approxPolyDP(bao, 2.0, True).reshape(-1, 2).astype(np.float64)
    do_bam = float(sum(m[2] for m in mep_that) / max(1.0, cv2.arcLength(bao, True)))
    return tg, da_giac, min(1.0, do_bam)


def nan_phoi_canh_to_trang_phan_bi_che(
    anh_da_nan: np.ndarray,
    bon_goc_nguon: Sequence[Sequence[float]] | np.ndarray,
    vung_thay: Sequence[Sequence[float]],
    mau_nen: tuple[int, int, int] = MAU_NEN_MAC_DINH,
    co_vao_px: int = 4,
) -> np.ndarray:
    """Tô màu nền lên phần KHÔNG nhìn thấy của tờ (bị tờ khác che) trên ảnh đã nắn.

    bon_goc_nguon phải là 4 góc đã sắp đúng thứ tự dùng khi nắn (như nan_phoi_canh nhận sau chuẩn hóa).
    Co vào vài px để không giữ lại vệt bóng ở mép tờ đè lên.
    """
    cao, rong = anh_da_nan.shape[:2]
    nguon = np.asarray(bon_goc_nguon, dtype=np.float32).reshape(4, 2)
    dich = np.array([[0, 0], [rong - 1, 0], [rong - 1, cao - 1], [0, cao - 1]], dtype=np.float32)
    ma_tran = cv2.getPerspectiveTransform(nguon, dich)
    da_giac = cv2.perspectiveTransform(np.asarray(vung_thay, dtype=np.float32).reshape(-1, 1, 2), ma_tran)
    mat_na = np.zeros((cao, rong), np.uint8)
    cv2.fillPoly(mat_na, [np.round(da_giac).astype(np.int32)], 255)
    if co_vao_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * co_vao_px + 1,) * 2)
        mat_na = cv2.erode(mat_na, k)
    ket_qua = anh_da_nan.copy()
    gia_tri = mau_nen[0] if ket_qua.ndim == 2 else tuple(int(c) for c in mau_nen[: ket_qua.shape[2]])
    ket_qua[mat_na == 0] = gia_tri
    return ket_qua


def _xep_lop_to_chong(da_chon: list, tg_tren: list, bi_che_ds: list, grad: tuple, k5: np.ndarray,
                      md: float, dien_tich: float) -> None:
    """Hai tờ "nằm trên" chồng lên nhau: tờ nào thật sự ở trên?

    Trong phần giao, mép của tờ trên vẫn nhìn thấy (bám gradient), còn mép của tờ dưới bị che nên không có gì.
    Tờ dưới chuyển sang danh sách tờ bị đè, kèm phần nhìn thấy (khung trừ tờ trên) để tô trắng phần bị che.
    Sửa tại chỗ da_chon, tg_tren, bi_che_ds.
    """
    gx1, gy1, gx2, gy2 = grad
    if len(da_chon) < 2:
        return
    cao, rong = da_chon[0][5].shape

    def _bam_trong(tg: np.ndarray, mn_khac: np.ndarray) -> tuple[float, int]:
        """Độ bám mép của các đoạn cạnh tg nằm SÂU trong vùng mn_khac (cách mép vùng >= 6 px)."""
        sau = cv2.erode(mn_khac, k5, iterations=2)
        tam = tg.mean(axis=0)
        co, tong = 0, 0
        for i in range(4):
            p, r = tg[i], tg[(i + 1) % 4]
            dd = float(np.hypot(*(r - p)))
            if dd < 1:
                continue
            u = (r - p) / dd
            phap = np.array([-u[1], u[0]])
            if np.dot(tam - (p + r) / 2, phap) < 0:
                phap = -phap
            diem = p + (r - p) * np.linspace(0.0, 1.0, max(2, int(dd / 3)))[:, None]
            x, y = np.round(diem[:, 0]).astype(int), np.round(diem[:, 1]).astype(int)
            ok = (x >= 0) & (y >= 0) & (x < rong) & (y < cao)
            ok[ok] = sau[y[ok], x[ok]] > 0
            if not ok.any():
                continue
            d = diem[ok]
            bam = _diem_co_mep(d, phap, gx1, gy1, rong, cao) | _diem_co_mep(d, phap, gx2, gy2, rong, cao)
            co += int(bam.sum())
            tong += len(d)
        return (co / tong if tong else 0.0), tong

    doi = True
    while doi:
        doi = False
        for a in range(len(da_chon)):
            for b in range(len(da_chon)):
                if a == b:
                    continue
                mn_a, mn_b = da_chon[a][5], da_chon[b][5]
                giao = cv2.countNonZero(cv2.bitwise_and(mn_a, mn_b))
                if giao < 0.03 * min(cv2.countNonZero(mn_a), cv2.countNonZero(mn_b)):
                    continue
                bam_a, n_a = _bam_trong(tg_tren[a], mn_b)  # cạnh của a nằm trong b
                bam_b, n_b = _bam_trong(tg_tren[b], mn_a)
                if n_a < 10 or n_b < 10:
                    continue
                # a ở trên b: cạnh a trong b rõ, cạnh b trong a mờ
                if not (bam_a >= 0.35 and bam_b <= 0.6 * bam_a):
                    continue
                tg = tg_tren[b]
                mn = mn_b
                tren = np.zeros((cao, rong), np.uint8)
                for j, muc in enumerate(da_chon):
                    if j != b:
                        tren |= muc[5]
                nhin_thay = cv2.bitwise_and(mn, cv2.bitwise_not(cv2.dilate(tren, k5)))
                cac_bao, _ = cv2.findContours(nhin_thay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cac_bao:
                    continue
                da_giac = cv2.approxPolyDP(max(cac_bao, key=cv2.contourArea), 1.5, True).reshape(-1, 2).astype(np.float64)
                bi_che_ds.append((tg, da_chon[b][2], float(da_chon[b][3]), mn, da_giac, True))
                del da_chon[b]
                del tg_tren[b]
                doi = True
                break
            if doi:
                break


def _ghep_dai_cung_trang(da_chon: list, tg_tren: list, bi_che_ds: list, anh_xam: np.ndarray, md: float,
                         dien_tich: float) -> None:
    """Ghép hai khung kề nhau thật ra là các dải của CÙNG một trang (bị chia theo nếp gấp, dòng kẻ, khối tiêu đề).

    Điều kiện: hai khung chung một cạnh, hai góc ở hai đầu cạnh chung trùng nhau, và chữ nằm sát cạnh chung ở CẢ HAI
    phía (cạnh chung cắt ngang thân văn bản). Hai tờ riêng đặt sát nhau luôn có lề trắng ở mép giấy. Khung thứ hai có
    thể là một "tờ bị đè" (dải dưới của trang gấp hay bị coi là nằm dưới dải trên). Sửa tại chỗ.
    """
    cao, rong = anh_xam.shape[:2]
    muc_chu = cv2.adaptiveThreshold(cv2.GaussianBlur(anh_xam, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 15, 12)
    gan = 0.03 * md

    def _muc_dai(p, r, phap, be_rong):
        t = np.linspace(0.12, 0.88, max(10, int(np.hypot(*(r - p)) / 2)))[:, None]
        o = np.arange(3, 3 + max(4, int(be_rong)))[None, :]
        x = np.round(p[0] + (r - p)[0] * t + phap[0] * o).astype(int)
        y = np.round(p[1] + (r - p)[1] * t + phap[1] * o).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < rong) & (y < cao)
        return float((muc_chu[y[ok], x[ok]] > 0).mean()) if ok.any() else 0.0

    def _thu_ghep(A: np.ndarray, B: np.ndarray) -> np.ndarray | None:
        for sa in range(4):
            pa, ra = A[sa], A[(sa + 1) % 4]
            la = float(np.hypot(*(ra - pa)))
            if la < 1:
                continue
            for sb in range(4):
                pb, rb = B[sb], B[(sb + 1) % 4]
                if not (np.hypot(*(pa - rb)) <= gan and np.hypot(*(ra - pb)) <= gan):
                    continue
                u = (ra - pa) / la
                phap = np.array([-u[1], u[0]])
                if np.dot(A.mean(axis=0) - (pa + ra) / 2, phap) < 0:
                    phap = -phap
                cao_a = float(np.abs((A - pa) @ phap).max())
                cao_b = float(np.abs((B - pa) @ phap).max())
                be = 0.06 * min(cao_a + cao_b, 2.5 * min(cao_a, cao_b))
                hai = np.vstack([A, B]).astype(np.float32)
                if cv2.contourArea(cv2.convexHull(hai)) >= 0.85 * cao * rong:
                    be = 0.06 * (cao_a + cao_b)  # trang phủ kín ảnh: không thể có tờ thứ hai kề bên
                if min(_muc_dai(pa, ra, phap, be), _muc_dai(pa, ra, -phap, be)) < 0.012:
                    continue
                xa = [A[(sa + 2) % 4], A[(sa + 3) % 4], B[(sb + 2) % 4], B[(sb + 3) % 4]]
                bao = cv2.convexHull(np.array(xa, np.float32)).reshape(-1, 2)
                if len(bao) != 4:
                    continue
                moi = sap_xep_4_goc(bao).astype(np.float64)
                dt_moi = cv2.contourArea(moi.astype(np.float32))
                dt_cu = cv2.contourArea(A.astype(np.float32)) + cv2.contourArea(B.astype(np.float32))
                if 0.85 * dt_cu <= dt_moi <= 1.2 * dt_cu:
                    return moi
        return None

    def _cap_nhat(ia: int, moi: np.ndarray, them_diem: float) -> None:
        mn = np.zeros((cao, rong), np.uint8)
        cv2.fillPoly(mn, [np.round(moi).astype(np.int32)], 255)
        a_ = da_chon[ia]
        da_chon[ia] = (a_[0] + them_diem, moi, cv2.contourArea(moi.astype(np.float32)) / dien_tich, a_[3], a_[4],
                       mn, cv2.countNonZero(mn), a_[7])
        tg_tren[ia] = moi

    doi = True
    while doi:
        doi = False
        for ia in range(len(da_chon)):
            for ib in range(len(da_chon)):
                if ib == ia:
                    continue
                moi = _thu_ghep(tg_tren[ia], tg_tren[ib])
                if moi is not None:
                    _cap_nhat(ia, moi, da_chon[ib][0])
                    del da_chon[ib]
                    del tg_tren[ib]
                    doi = True
                    break
            if doi:
                break
            for jb in range(len(bi_che_ds)):
                moi = _thu_ghep(tg_tren[ia], np.asarray(bi_che_ds[jb][0], np.float64))
                if moi is not None:
                    _cap_nhat(ia, moi, 0.0)
                    del bi_che_ds[jb]
                    doi = True
                    break
            if doi:
                break


def _ghep_to_bi_cat_doi(
    da_chon: list, tg_tren: list, bi_che_ds: list,
    da_xoa_chu: np.ndarray, gx1: np.ndarray, gy1: np.ndarray, gx2: np.ndarray, gy2: np.ndarray,
    k5: np.ndarray, md: float, dien_tich: float,
) -> None:
    """Ghép một tờ "nằm trên" A với một tờ "bị đè" B khi thật ra đó là MỘT tờ bị cắt đôi theo một dòng chữ đậm/kẻ bảng.

    Dấu hiệu: B nằm sát A theo một cạnh chung (thẳng hàng, không chồng lên nhau), qua cạnh đó giấy liền một màu và ảnh
    đã xóa chữ không có mép thật, và ít nhất một cặp cạnh bên của A, B nối thẳng hàng với nhau. Tờ bị đè thật thì cạnh
    của tờ trên là mép giấy thật (có bóng/khe) và phần khuất của tờ dưới chui vào dưới tờ trên chứ không dừng ở mép.
    Sửa tại chỗ da_chon, tg_tren, bi_che_ds.
    """
    cao, rong = da_xoa_chu.shape[:2]

    def _canh(tg, i):
        p, r = tg[i], tg[(i + 1) % 4]
        return p, r

    def _goc(v):
        return np.arctan2(v[1], v[0])

    def _lech_goc(a, b):  # góc giữa hai đường (không xét chiều), radian
        d = abs(_goc(a) - _goc(b)) % np.pi
        return min(d, np.pi - d)

    def _kc_den_duong(x, p, r):
        v = r - p
        w = x - p
        return abs(float(v[0] * w[1] - v[1] * w[0])) / (float(np.hypot(*v)) + 1e-9)

    da_ghep = True
    while da_ghep:
        da_ghep = False
        for ia in range(len(da_chon)):
            A = tg_tren[ia]
            for ib in range(len(bi_che_ds)):
                B = bi_che_ds[ib][0]
                giao = cv2.countNonZero(cv2.bitwise_and(da_chon[ia][5], bi_che_ds[ib][3]))
                if giao > 0.03 * min(cv2.countNonZero(da_chon[ia][5]), cv2.countNonZero(bi_che_ds[ib][3])):
                    continue
                for sa in range(4):
                    pa, ra = _canh(A, sa)
                    la = float(np.hypot(*(ra - pa)))
                    for sb in range(4):
                        pb, rb = _canh(B, sb)
                        lb = float(np.hypot(*(rb - pb)))
                        if la < 1 or lb < 1 or _lech_goc(ra - pa, rb - pb) > np.radians(4):
                            continue
                        if max(_kc_den_duong(pb, pa, ra), _kc_den_duong(rb, pa, ra)) > 0.02 * md:
                            continue
                        u = (ra - pa) / la
                        t = sorted([float(np.dot(pb - pa, u)), float(np.dot(rb - pa, u))])
                        if min(la, t[1]) - max(0.0, t[0]) < 0.6 * min(la, lb):
                            continue
                        # qua cạnh chung: giấy liền màu và không có mép thật trên ảnh đã xóa chữ
                        phap = np.array([-u[1], u[0]])
                        diem = pa + (ra - pa) * np.linspace(0.05, 0.95, max(2, int(la / 3)))[:, None]
                        if float(_diem_co_mep(diem, phap, gx1, gy1, rong, cao).mean()) >= 0.1:
                            continue
                        def _sang(off):
                            z = np.round(diem + phap * off).astype(int)
                            z[:, 0] = z[:, 0].clip(0, rong - 1)
                            z[:, 1] = z[:, 1].clip(0, cao - 1)
                            return float(np.median(da_xoa_chu[z[:, 1], z[:, 0]]))
                        if abs(_sang(10) - _sang(-10)) > 12:
                            continue
                        # cạnh bên nối thẳng hàng: cạnh trước/sau cạnh chung của A với cạnh kề tương ứng của B
                        thang_hang = 0
                        for da_a, da_b in (((sa + 1) % 4, (sb + 3) % 4), ((sa + 3) % 4, (sb + 1) % 4)):
                            qa, wa = _canh(A, da_a)
                            qb, wb = _canh(B, da_b)
                            if _lech_goc(wa - qa, wb - qb) <= np.radians(4) and \
                                    max(_kc_den_duong(qb, qa, wa), _kc_den_duong(wb, qa, wa)) <= 0.03 * md:
                                thang_hang += 1
                        if thang_hang == 0:
                            continue
                        # tứ giác ghép dựng từ 4 ĐƯỜNG: cạnh xa của A, cạnh xa của B, và với mỗi bên lấy cạnh bên (của A
                        # hoặc của B) bám mép thật tốt hơn. Cạnh bên của tờ "bị đè" thường chỉ là ước lượng phần bị che,
                        # lấy góc của nó sẽ làm khung lệch.
                        def _bam(p, r):
                            dd = float(np.hypot(*(r - p)))
                            if dd < 1:
                                return 0.0
                            uu = (r - p) / dd
                            ph = np.array([-uu[1], uu[0]])
                            dm = p + (r - p) * np.linspace(0.05, 0.95, max(2, int(dd / 3)))[:, None]
                            return float((_diem_co_mep(dm, ph, gx1, gy1, rong, cao)
                                          | _diem_co_mep(dm, ph, gx2, gy2, rong, cao)).mean())
                        ben = []
                        for da_a, da_b in (((sa + 1) % 4, (sb + 3) % 4), ((sa + 3) % 4, (sb + 1) % 4)):
                            ca, cb = _canh(A, da_a), _canh(B, da_b)
                            ben.append(ca if _bam(*ca) >= _bam(*cb) else cb)
                        xa, xb = _canh(A, (sa + 2) % 4), _canh(B, (sb + 2) % 4)
                        cac_duong = [xa, ben[0], xb, ben[1]]  # đi vòng quanh tứ giác
                        goc4 = []
                        for k in range(4):
                            (p1, r1), (p2, r2) = cac_duong[k], cac_duong[(k + 1) % 4]
                            d1, d2 = r1 - p1, r2 - p2
                            mau = d1[0] * d2[1] - d1[1] * d2[0]
                            if abs(mau) < 1e-6:
                                break
                            tt = ((p2 - p1)[0] * d2[1] - (p2 - p1)[1] * d2[0]) / mau
                            goc4.append(p1 + tt * d1)
                        if len(goc4) != 4:
                            continue
                        bao = cv2.convexHull(np.array(goc4, np.float32)).reshape(-1, 2)
                        if len(bao) != 4:
                            continue
                        moi = sap_xep_4_goc(bao).astype(np.float64)
                        dt_moi = cv2.contourArea(moi.astype(np.float32))
                        dt_cu = cv2.contourArea(A.astype(np.float32)) + cv2.contourArea(B.astype(np.float32))
                        if not 0.8 * dt_cu <= dt_moi <= 1.25 * dt_cu:
                            continue
                        mn = np.zeros((cao, rong), np.uint8)
                        cv2.fillPoly(mn, [np.round(moi).astype(np.int32)], 255)
                        tren_khac = np.zeros((cao, rong), np.uint8)
                        for j, muc in enumerate(da_chon):
                            if j != ia:
                                tren_khac |= muc[5]
                        nhin_thay = cv2.bitwise_and(mn, cv2.bitwise_not(cv2.dilate(tren_khac, k5)))
                        bi_che_that = cv2.countNonZero(nhin_thay) < 0.97 * cv2.countNonZero(mn)
                        cac_bao, _ = cv2.findContours(nhin_thay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        da_giac = (cv2.approxPolyDP(max(cac_bao, key=cv2.contourArea), 1.5, True).reshape(-1, 2)
                                   .astype(np.float64) if cac_bao else moi.copy())
                        bam = max(float(da_chon[ia][3]), float(bi_che_ds[ib][2]))
                        bi_che_ds[ib] = (moi, cv2.contourArea(moi.astype(np.float32)) / dien_tich, bam, mn,
                                         da_giac, bi_che_that)
                        del da_chon[ia]
                        del tg_tren[ia]
                        da_ghep = True
                        break
                    if da_ghep:
                        break
                if da_ghep:
                    break
            if da_ghep:
                break


def _dem_ky_tu_trong_khung(anh_bgr: np.ndarray, bon_goc) -> int:
    """Số thành phần cỡ ký tự (nét mực nhỏ) bên trong khung, đo trên ảnh thu về cạnh dài 900 px."""
    he_so = 900.0 / max(anh_bgr.shape[:2])
    nho = cv2.resize(anh_bgr, None, fx=he_so, fy=he_so, interpolation=cv2.INTER_AREA)
    q = np.asarray(bon_goc, dtype=np.float64) * he_so
    mn = np.zeros(nho.shape[:2], np.uint8)
    cv2.fillPoly(mn, [np.round(q).astype(np.int32)], 255)
    mn = cv2.erode(mn, np.ones((9, 9), np.uint8))
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)
    nb = cv2.adaptiveThreshold(cv2.GaussianBlur(xam, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 15, 12)
    nb = cv2.bitwise_and(nb, mn)
    so, _, tk, _ = cv2.connectedComponentsWithStats(nb, connectivity=8)
    h, w, dt = tk[1:, cv2.CC_STAT_HEIGHT], tk[1:, cv2.CC_STAT_WIDTH], tk[1:, cv2.CC_STAT_AREA]
    return int(((h >= 4) & (h <= 25) & (w <= 40) & (dt >= 6)).sum())


def _dem_ky_tu_trong_mat_na(anh_xam: np.ndarray, mat_na: np.ndarray) -> int:
    """Số thành phần cỡ ký tự trong vùng mat_na (ảnh xám đã thu nhỏ ~900 px)."""
    nb = cv2.adaptiveThreshold(cv2.GaussianBlur(anh_xam, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 15, 12)
    # chữ nằm "trong" giấy: lấy cả lỗ của mặt nạ giấy (chữ đậm làm thủng mặt nạ)
    vung = cv2.morphologyEx(mat_na, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    nb = cv2.bitwise_and(nb, cv2.erode(vung, np.ones((9, 9), np.uint8)))
    so, _, tk, _ = cv2.connectedComponentsWithStats(nb, connectivity=8)
    h, w, dt = tk[1:, cv2.CC_STAT_HEIGHT], tk[1:, cv2.CC_STAT_WIDTH], tk[1:, cv2.CC_STAT_AREA]
    return int(((h >= 4) & (h <= 25) & (w <= 40) & (dt >= 6)).sum())


def _be_mat_khung(anh_bgr: np.ndarray, bon_goc) -> tuple[float, float]:
    """(tỉ lệ điểm phẳng lì - độ lệch chuẩn cục bộ < 6, độ bão hòa trung vị) bên trong khung, ảnh cạnh dài 900 px."""
    he_so = 900.0 / max(anh_bgr.shape[:2])
    nho = cv2.resize(anh_bgr, None, fx=he_so, fy=he_so, interpolation=cv2.INTER_AREA)
    q = np.asarray(bon_goc, dtype=np.float64) * he_so
    mn = np.zeros(nho.shape[:2], np.uint8)
    cv2.fillPoly(mn, [np.round(q).astype(np.int32)], 255)
    chon = cv2.erode(mn, np.ones((9, 9), np.uint8)) > 0
    if chon.sum() < 50:
        return 1.0, 0.0
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tb = cv2.blur(xam, (9, 9))
    lech = np.sqrt(np.maximum(cv2.blur(xam * xam, (9, 9)) - tb * tb, 0))
    bao_hoa = cv2.cvtColor(cv2.medianBlur(nho, 5), cv2.COLOR_BGR2HSV)[:, :, 1]
    return float((lech[chon] < 6).mean()), float(np.median(bao_hoa[chon]))


def _khung_bo_vien_don_sac(anh_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Ảnh chụp màn hình / ảnh chuyển tiếp thường có viền một màu (trắng, đen) bao quanh ảnh thật. Trả (x0, y0, x1, y1)
    của phần ảnh thật nếu viền chiếm >= 4% ảnh, ngược lại None."""
    xam = cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2GRAY)
    cao, rong = xam.shape

    def _dai_dong_mau(lech: np.ndarray, tb: np.ndarray) -> int:
        n = 0
        mau = tb[0]
        for l, m in zip(lech, tb):
            if l < 3.0 and abs(m - mau) < 6:
                n += 1
            else:
                break
        return n

    hang_lech, hang_tb = xam.std(axis=1), xam.mean(axis=1)
    cot_lech, cot_tb = xam.std(axis=0), xam.mean(axis=0)
    y0 = _dai_dong_mau(hang_lech, hang_tb)
    y1 = cao - _dai_dong_mau(hang_lech[::-1], hang_tb[::-1])
    x0 = _dai_dong_mau(cot_lech, cot_tb)
    x1 = rong - _dai_dong_mau(cot_lech[::-1], cot_tb[::-1])
    if x1 - x0 < 0.3 * rong or y1 - y0 < 0.3 * cao:
        return None
    if (x1 - x0) * (y1 - y0) > 0.96 * cao * rong:
        return None
    # lề trắng của trang chụp sát cũng "một màu", nhưng ngay trong lề là chữ xen giấy cùng màu, không phải mép của
    # một tấm ảnh: cắt theo đó sẽ mất lề và chữ sát lề
    mep = [(xam[y0 + 2, x0:x1], hang_tb[0], y0 > 0), (xam[y1 - 3, x0:x1], hang_tb[-1], y1 < cao),
           (xam[y0:y1, x0 + 2], cot_tb[0], x0 > 0), (xam[y0:y1, x1 - 3], cot_tb[-1], x1 < rong)]
    if any(co and np.mean(np.abs(v.astype(np.float32) - m) > 8) < 0.5 for v, m, co in mep):
        return None
    return x0, y0, x1, y1


def _bo_neu_toan_khung_trong(anh_bgr: np.ndarray, ds: list) -> list:
    """Mọi khung tìm được đều gần như không có chữ, trong khi ảnh có nhiều chữ: các khung là mảng trắng/nền,
    tờ chữ thật bị bỏ sót. Trả rỗng để app dùng bộ dò một tài liệu."""
    if not ds:
        return ds
    if max(_dem_ky_tu_trong_khung(anh_bgr, t.bon_goc) for t in ds) >= NGUONG_KHUNG_IT_CHU:
        return ds
    cao, rong = anh_bgr.shape[:2]
    ca_anh = [[0, 0], [rong - 1, 0], [rong - 1, cao - 1], [0, cao - 1]]
    return [] if _dem_ky_tu_trong_khung(anh_bgr, ca_anh) >= NGUONG_KHUNG_NHIEU_CHU else ds


def _ghep_manh_cua_mot_trang(anh_bgr: np.ndarray, ds: list) -> list:
    """Một trang bị chém thành vài khung theo dòng chữ gạch chân / dòng kẻ ngang: thay các mảnh bằng khung cả trang.

    Khung cả trang lấy từ bộ dò một tờ. Chỉ ghép khi mảnh nằm gọn trong khung đó, mọi cạnh nhìn thấy của mảnh
    hoặc nằm sát cạnh khung cả trang, hoặc là cạnh GIẢ (hai bên đều là giấy sáng như nhau và vạch không chạy hết tới mép
    giấy: dòng chữ có lề, còn khe giữa hai tờ thì chạy suốt), và mảnh có ít nhất một cạnh giả. Hai tờ thật
    nằm cạnh hay đè lên nhau không thỏa: cạnh của chúng không trùng khung chung, hoặc có nền / bóng ở giữa.
    """
    if not ds:
        return ds
    k = phat_hien_4_goc(anh_bgr)
    if k.phuong_phap not in ("tu_giac", "ngoai_suy_goc"):
        return ds
    nho, sx, sy = thu_nho_anh_de_tim_goc(anh_bgr, CHIEU_CAO_NHIEU_TL)
    cao, rong = nho.shape[:2]
    md = min(cao, rong)
    trang = np.asarray(k.bon_goc, np.float64) / [sx, sy]
    mat_na = _mat_na_giay_ca_bong(nho, _mat_na_giay(nho))
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)
    co = max(9, md // 60) | 1  # xóa cả nét gạch chân đậm trước khi so độ sáng hai bên
    nen = cv2.GaussianBlur(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, np.ones((co, co), np.uint8)), (5, 5), 0).astype(np.float32)

    def _to(q: np.ndarray) -> np.ndarray:
        m = np.zeros((cao, rong), np.uint8)
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
        return m

    def _kc(x: np.ndarray, p: np.ndarray, r: np.ndarray) -> float:
        v, w = r - p, x - p
        return abs(float(v[0] * w[1] - v[1] * w[0])) / (float(np.hypot(*v)) + 1e-9)

    gan = cv2.GaussianBlur(xam, (3, 3), 0)
    gx, gy = cv2.Sobel(gan, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gan, cv2.CV_32F, 0, 1, ksize=3)

    def _canh_gia(p: np.ndarray, r: np.ndarray) -> bool:
        dai = float(np.hypot(*(r - p)))
        if dai < 1:
            return False
        phap = np.array([-(r - p)[1], (r - p)[0]]) / dai
        d = p + (r - p) * np.linspace(0.05, 0.95, max(10, int(dai / 3)))[:, None]
        lech = 0.02 * md
        a, b = np.round(d + phap * lech).astype(int), np.round(d - phap * lech).astype(int)
        ok = np.ones(len(d), bool)
        for z in (a, b):
            ok &= (z[:, 0] >= 0) & (z[:, 1] >= 0) & (z[:, 0] < rong) & (z[:, 1] < cao)
        if ok.mean() < 0.4:
            return False
        a, b = a[ok], b[ok]
        giay = (mat_na[a[:, 1], a[:, 0]] > 0) & (mat_na[b[:, 1], b[:, 0]] > 0)
        # độ sáng MẶT GIẤY hai bên: lấy mức sáng cao trong một dải rộng, để dòng chữ kề bên không kéo tối một phía
        def _muc_giay(huong: float) -> np.ndarray:
            hang = []
            for o in np.linspace(0.01, 0.045, 8) * md * huong:
                z = np.round(d[ok] + phap * o).astype(int)
                hang.append(nen[z[:, 1].clip(0, cao - 1), z[:, 0].clip(0, rong - 1)])
            return np.percentile(np.array(hang), 75, axis=0)

        g1, g2 = _muc_giay(1.0), _muc_giay(-1.0)
        chenh = np.abs(g1 - g2) / np.maximum(np.maximum(g1, g2), 1.0)
        if not (giay.mean() >= 0.85 and np.median(chenh) < 0.12 and np.percentile(chenh, 80) < 0.3):
            return False
        # đoạn sát hai đầu (lề giấy): dòng chữ thì trống ở ít nhất một đầu, khe/mép giữa hai tờ thì vẫn có vạch
        trong_le = []
        for dau in (np.linspace(0.02, 0.07, 20), np.linspace(0.93, 0.98, 20)):
            z = p + (r - p) * dau[:, None]
            tt = (z[:, 0] > 3) & (z[:, 1] > 3) & (z[:, 0] < rong - 4) & (z[:, 1] < cao - 4)
            if tt.mean() > 0.7:
                trong_le.append(float(_diem_co_mep(z[tt], phap, gx, gy, rong, cao).mean()) < 0.4)
        return any(trong_le)

    def _trong_anh(p: np.ndarray, r: np.ndarray) -> float:
        d = p + (r - p) * np.linspace(0.02, 0.98, 60)[:, None]
        return float(((d[:, 0] > 3) & (d[:, 1] > 3) & (d[:, 0] < rong - 4) & (d[:, 1] < cao - 4)).mean())

    def _sat_canh_trang(p: np.ndarray, r: np.ndarray) -> bool:
        for z in range(4):
            a, b = trang[z], trang[(z + 1) % 4]
            u, v = (r - p) / np.hypot(*(r - p)), (b - a) / np.hypot(*(b - a))
            if abs(float(u @ v)) >= np.cos(np.radians(8)) and max(_kc(p, a, b), _kc(r, a, b)) <= 0.05 * md:
                return True
        return False

    m_trang = _to(trang)
    dt_trang = max(1, int(m_trang.sum()))
    manh = []
    for i, t in enumerate(ds):
        q = np.asarray(t.bon_goc, np.float64) / [sx, sy]
        m = _to(q)
        dt = max(1, int(m.sum()))
        if int((m & m_trang).sum()) < 0.92 * dt or dt > 0.92 * dt_trang:
            continue
        so_trung, so_gia, hong = 0, 0, False
        for j in range(4):
            p, r = q[j], q[(j + 1) % 4]
            if np.hypot(*(r - p)) < 1:
                hong = True
                break
            if _sat_canh_trang(p, r):
                so_trung += 1
            elif _canh_gia(p, r):
                so_gia += 1
            elif _trong_anh(p, r) > 0.15:  # cạnh nằm ngoài ảnh thì không xét được, bỏ qua
                hong = True
                break
        if not hong and so_gia >= 1 and so_trung >= 2:
            manh.append(i)
    if not manh:
        return ds
    # các mảnh của một trang xếp cạnh nhau, không đè lên nhau
    tong = np.zeros((cao, rong), np.uint8)
    for i in manh:
        m = _to(np.asarray(ds[i].bon_goc, np.float64) / [sx, sy])
        if int((m & tong).sum()) > 0.12 * max(1, int(m.sum())):
            return ds
        tong |= m
    # còn tờ khác nằm phần lớn trong khung cả trang mà không phải mảnh: không chắc, giữ nguyên
    for i, t in enumerate(ds):
        if i not in manh:
            m = _to(np.asarray(t.bon_goc, np.float64) / [sx, sy])
            if int((m & m_trang).sum()) > 0.5 * max(1, int(m.sum())):
                return ds
    goc = ds[manh[0]]
    ca_trang = TaiLieuPhatHien(
        bon_goc=[[round(float(x), 2), round(float(y), 2)] for x, y in k.bon_goc],
        ti_le_dien_tich=round(dt_trang / float(cao * rong), 4),
        do_bam_canh=goc.do_bam_canh, do_phu_giay=goc.do_phu_giay,
        do_tin_cay=0.9 if k.so_goc_ngoai_bien else 0.95,
        cham_vien_anh=bool(k.so_goc_ngoai_bien or k.thieu_goc),
    )
    con_lai = [t for i, t in enumerate(ds) if i not in manh]
    return sorted(con_lai + [ca_trang], key=lambda t: (int(np.mean([p[1] for p in t.bon_goc]) // (anh_bgr.shape[0] / 3)),
                                                       np.mean([p[0] for p in t.bon_goc])))


def _to_duoi_cung_mat_phang(
    vung: np.ndarray, tren: np.ndarray, tg_tren: np.ndarray, grad: tuple, rong: int, cao: int
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Khung tờ dưới, dùng phối cảnh của tờ trên: hai tờ nằm trên cùng mặt bàn, nên nắn theo tờ trên (coi là khổ A4)
    thì tờ dưới cũng thành hình chữ nhật. Cạnh bị che vì thế suy ra được đúng hướng, không phải đoán trên ảnh xiên."""
    cac_bao, _ = cv2.findContours(vung, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cac_bao:
        return None
    bao = max(cac_bao, key=cv2.contourArea)
    gan = cv2.dilate(tren, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))) > 0
    mep = _mep_that_tu_duong_bao(bao, gan, rong, cao, grad)
    if not mep:
        return None
    q = sap_xep_4_goc(tg_tren)
    ngang = np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))
    doc = np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))
    w, h = (1000.0, 1414.0) if doc >= ngang else (1414.0, 1000.0)
    H = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))

    def _doi(z: np.ndarray, m: np.ndarray) -> np.ndarray:
        return cv2.perspectiveTransform(np.asarray(z, np.float64).reshape(-1, 1, 2), m).reshape(-1, 2)

    diem_anh = bao.reshape(-1, 2).astype(np.float64)
    diem = _doi(diem_anh, H)
    if not np.isfinite(diem).all() or np.abs(diem).max() > 12000:
        return None
    # hướng tờ dưới trên mặt bàn: trung bình có trọng số các mép thật, gộp hai hướng vuông góc làm một
    tong = 0j
    canh = []
    for th, rho, dai in mep:
        u, n = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
        gan_mep = diem_anh[np.abs(diem_anh @ n - rho) < 3]
        if len(gan_mep) < 5:
            continue
        t = gan_mep @ u
        hai = _doi(np.array([n * rho + u * t.min(), n * rho + u * t.max()]), H)
        v = hai[1] - hai[0]
        tong += dai * np.exp(4j * np.arctan2(v[1], v[0]))
        canh.append((hai, dai))
    if not canh:
        return None
    goc = np.angle(tong) / 4
    cac_mep = []
    for truc in (np.array([np.cos(goc), np.sin(goc)]), np.array([-np.sin(goc), np.cos(goc)])):
        chieu = diem @ truc
        thap, cao_ = float(np.percentile(chieu, 0.3)), float(np.percentile(chieu, 99.7))
        for hai, dai in canh:  # bám mép thật nếu có mép vuông góc với trục này
            v = (hai[1] - hai[0]) / max(1e-6, float(np.hypot(*(hai[1] - hai[0]))))
            if abs(float(v @ truc)) < 0.2:
                vt = float(hai.mean(axis=0) @ truc)
                if abs(vt - thap) < 60:
                    thap = vt
                elif abs(vt - cao_) < 60:
                    cao_ = vt
        cac_mep.append((truc, thap, cao_))
    (t1, a0, a1), (t2, b0, b1) = cac_mep
    # tờ bị cắt ở mép ảnh hoặc bị che mất một đầu: chiều thấy được ngắn hơn khổ A4 thì giữ nguyên, không đoán thêm
    goc4 = np.array([t1 * a + t2 * b for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))])
    tg = _doi(goc4, np.linalg.inv(H))
    if not np.isfinite(tg).all() or (np.abs(tg) > 3 * max(rong, cao)).any():
        return None
    tg = sap_xep_4_goc(tg).astype(np.float64)
    if not cv2.isContourConvex(tg.astype(np.float32).reshape(-1, 1, 2)):
        return None
    m = np.zeros((cao, rong), np.uint8)
    cv2.fillPoly(m, [np.round(tg).astype(np.int32)], 255)
    if cv2.countNonZero(cv2.bitwise_and(m, vung)) < 0.93 * cv2.countNonZero(vung):
        return None
    # phần khung nhìn thấy được phải đúng là phần giấy nhìn thấy, không lấn ra mặt bàn
    ngoai = cv2.bitwise_and(m, cv2.bitwise_not(cv2.dilate(cv2.bitwise_or(vung, tren), np.ones((9, 9), np.uint8))))
    if cv2.countNonZero(ngoai) > 0.10 * cv2.countNonZero(vung):
        return None
    return tg, diem_anh, float(min(1.0, sum(d for _, d in canh) / max(1.0, cv2.arcLength(bao, True))))


def _cat_dai_vai_co_van(anh_bgr: np.ndarray, ds: list) -> list:
    """Khung kéo dài quá mép giấy sang vải sọc / nền có vân mịn (bước xóa chữ làm vân sáng lên như giấy): cắt lại.

    Xét hai lề của khung: lề giấy thật phẳng lì (kể cả khi nằm trong bóng), còn vải thì vân chạy suốt tới lề.
    Gặp một dải ngang mà mọi lề nhìn thấy đều có vân thì chỉ giữ phần giấy dài nhất, rồi ép cạnh mới về mép thật.
    """
    from dataclasses import replace

    if not ds:
        return ds
    nho, sx, sy = thu_nho_anh_de_tim_goc(anh_bgr, CHIEU_CAO_NHIEU_TL)
    cao, rong = nho.shape[:2]
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tb = cv2.blur(xam, (9, 9))
    van = np.sqrt(np.maximum(cv2.blur(xam * xam, (9, 9)) - tb * tb, 0)) / np.maximum(tb, 20.0)
    khung = [np.asarray(t.bon_goc, np.float64) / [sx, sy] for t in ds]
    kq = list(ds)
    N = 160
    for i, t in enumerate(ds):
        q = khung[i].copy()
        che = [khung[j].astype(np.float32).reshape(-1, 1, 2) for j in range(len(ds)) if j != i and t.bi_che and not ds[j].bi_che]
        doi = False
        for truc in (0, 1):  # 0: xét dải ngang (cắt trên/dưới); 1: dải dọc (cắt trái/phải)
            a, b, c, d = (q[0], q[1], q[2], q[3]) if truc == 0 else (q[3], q[0], q[1], q[2])
            # hàng thứ v đi từ (a->d) tới (b->c); lề là hai đầu của hàng
            v = (np.arange(N) + 0.5)[:, None] / N
            trai, phai = a + (d - a) * v, b + (c - b) * v
            le = []
            for goc, xa in ((trai, phai), (phai, trai)):
                cot = np.full((N, 6), np.nan)
                thay = 0
                # đầu hàng bị tờ khác che hoặc nằm ngoài ảnh: lùi vào tới chỗ nhìn thấy
                for z in range(N):
                    for lui in np.linspace(0.02, 0.4, 20):
                        p0 = goc[z] + (xa[z] - goc[z]) * lui
                        if not (3 < p0[0] < rong - 4 and 3 < p0[1] < cao - 4):
                            continue
                        if any(cv2.pointPolygonTest(k, (float(p0[0]), float(p0[1])), True) > -6 for k in che):
                            continue
                        for n, them in enumerate(np.linspace(0.0, 0.05, 6)):
                            p1 = goc[z] + (xa[z] - goc[z]) * (lui + them)
                            cot[z, n] = van[int(np.clip(p1[1], 0, cao - 1)), int(np.clip(p1[0], 0, rong - 1))]
                        thay += 1
                        break
                if thay > 0.5 * N:
                    le.append(np.where(np.isnan(cot).all(axis=1), 0.0, np.nanmedian(np.where(np.isnan(cot), 0.0, cot), axis=1)))
            if len(le) < 2:
                continue
            # và phải có vân gần khắp bề ngang: hàng chữ, bảng biểu luôn chừa khoảng trống nên không bị coi là vải
            ngang = np.linspace(0.04, 0.96, 60)
            khap = np.zeros(N)
            for z in range(N):
                p0 = trai[z] + (phai[z] - trai[z]) * ngang[:, None]
                ok = (p0 > 3).all(1) & (p0 < [rong - 4, cao - 4]).all(1)
                for k in che:
                    ok &= np.array([cv2.pointPolygonTest(k, (float(x), float(y)), False) < 0 for x, y in p0])
                if ok.sum() >= 15:
                    khap[z] = np.percentile(van[p0[ok, 1].astype(int), p0[ok, 0].astype(int)], 20)
            co_van = (np.min(le, axis=0) > 0.07) & (khap > 0.05)
            co_van = cv2.morphologyEx(co_van.astype(np.uint8).reshape(-1, 1), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)).ravel()
            co_van = cv2.morphologyEx(co_van.reshape(-1, 1), cv2.MORPH_OPEN, np.ones((7, 1), np.uint8)).ravel()
            if not co_van.any() or co_van.mean() > 0.6:
                continue
            bien = np.diff(np.r_[1, co_van, 1].astype(int))
            dau, cuoi = np.nonzero(bien == -1)[0], np.nonzero(bien == 1)[0]
            if not len(dau):
                continue
            z = int(np.argmax(cuoi - dau))
            v0, v1 = dau[z] / N, cuoi[z] / N
            if v1 - v0 < 0.35 or v1 - v0 > 0.97:
                continue

            def _mep(vt: float, huong: int) -> tuple[np.ndarray, np.ndarray]:
                """Hai đầu cạnh mới quanh vị trí vt: chỗ phía trong sáng và phẳng, phía ngoài tối/có vân."""
                tot = (-1e9, vt, vt)
                s_ = np.linspace(0.05, 0.95, 60)[:, None]
                for e0 in np.arange(-0.07, 0.071, 0.01):
                    for e1 in np.arange(-0.07, 0.071, 0.01):
                        p, r = a + (d - a) * (vt + e0), b + (c - b) * (vt + e1)
                        dt = p + (r - p) * s_
                        ph = (d - a) / max(1e-6, float(np.hypot(*(d - a)))) * huong  # hướng ra ngoài
                        trong, ngoai = dt - ph * 5, dt + ph * 5
                        ok = (np.minimum(trong, ngoai) > 3).all(1) & (np.maximum(trong, ngoai) < [rong - 4, cao - 4]).all(1)
                        ok &= np.array([all(cv2.pointPolygonTest(k, (float(x), float(y)), False) < 0 for k in che) for x, y in dt])
                        if ok.sum() < 15:
                            continue
                        g = lambda m, w: m[w[ok, 1].astype(int), w[ok, 0].astype(int)]  # noqa: E731
                        diem = float(np.clip(g(tb, trong) - g(tb, ngoai), -20, 40).mean()
                                     + 200 * np.clip(g(van, ngoai) - g(van, trong), -0.1, 0.1).mean())
                        diem -= 10 * (abs(e0) + abs(e1))
                        if diem > tot[0]:
                            tot = (diem, vt + e0, vt + e1)
                return a + (d - a) * tot[1], b + (c - b) * tot[2]

            a2, b2 = _mep(v0, -1) if v0 > 0.03 else (a, b)
            d2, c2 = _mep(v1, 1) if v1 < 0.97 else (d, c)
            q = np.array([a2, b2, c2, d2]) if truc == 0 else np.array([b2, c2, d2, a2])
            doi = True
        if not doi or not cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)):
            continue
        m = np.zeros((cao, rong), np.uint8)
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 255)
        for k in che:
            cv2.fillPoly(m, [np.round(k).astype(np.int32)], 0)
        cac_bao, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thay_dg = t.vung_thay
        if t.bi_che and cac_bao:
            dg = cv2.approxPolyDP(max(cac_bao, key=cv2.contourArea), 1.5, True).reshape(-1, 2)
            thay_dg = [[round(float(x * sx), 2), round(float(y * sy), 2)] for x, y in dg]
        kq[i] = replace(t, bon_goc=[[round(float(x * sx), 2), round(float(y * sy), 2)] for x, y in q], vung_thay=thay_dg,
                        ti_le_dien_tich=round(cv2.contourArea(q.astype(np.float32)) / float(cao * rong), 4))
    return kq


def _sua_canh_khuat(anh_bgr: np.ndarray, ds: list) -> list:
    """Tờ dưới có một cạnh chui dưới tờ trên: cạnh đó không nhìn thấy nên hay bị đặt chéo, cắt mất chữ. Đặt lại theo
    phối cảnh của tờ trên (hai tờ cùng nằm trên mặt bàn): vuông góc với hai cạnh kề, vừa đủ để ôm hết phần nhìn thấy."""
    if len(ds) < 2:
        return ds
    from dataclasses import replace

    nho, sx, sy = thu_nho_anh_de_tim_goc(anh_bgr, CHIEU_CAO_NHIEU_TL)
    cao, rong = nho.shape[:2]
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)
    grad: list[np.ndarray] = []
    for a in (cv2.GaussianBlur(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), (5, 5), 0),
              cv2.GaussianBlur(xam, (3, 3), 0)):
        grad += [cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)]

    def _bam(p: np.ndarray, r: np.ndarray) -> float:
        dai = float(np.hypot(*(r - p)))
        if dai < 5:
            return 0.0
        phap = np.array([-(r - p)[1], (r - p)[0]]) / dai
        d = p + (r - p) * np.linspace(0.05, 0.95, max(10, int(dai / 3)))[:, None]
        d = d[(d[:, 0] > 4) & (d[:, 1] > 4) & (d[:, 0] < rong - 5) & (d[:, 1] < cao - 5)]
        if len(d) < 8:
            return 1.0  # cạnh ngoài ảnh: không xét
        return float((_diem_co_mep(d, phap, grad[0], grad[1], rong, cao)
                      | _diem_co_mep(d, phap, grad[2], grad[3], rong, cao)).mean())

    def _duong(p: np.ndarray, r: np.ndarray) -> tuple:
        return _duong_qua_diem(float(np.arctan2(*(r - p)[::-1]) % np.pi), p)

    def _doi(z, m) -> np.ndarray:
        return cv2.perspectiveTransform(np.asarray(z, np.float64).reshape(-1, 1, 2), m).reshape(-1, 2)

    kq = list(ds)
    khung = [np.asarray(t.bon_goc, np.float64) / [sx, sy] for t in ds]
    for iu in range(len(ds)):
        u = khung[iu]
        bam = [_bam(u[j], u[(j + 1) % 4]) for j in range(4)]
        j = int(np.argmin(bam))
        if bam[j] >= 0.5 or min(bam[z] for z in range(4) if z != j) < 0.6:
            continue
        for it in range(len(ds)):
            t = khung[it]
            if it == iu or ds[it].bi_che:
                continue
            # tờ trên: mọi cạnh đều thấy mép; riêng cạnh nằm trên tờ kia (trắng trên trắng) được phép mờ hơn
            bam_t = sorted(_bam(t[z], t[(z + 1) % 4]) for z in range(4))
            if bam_t[1] < 0.6 or bam_t[0] < max(0.3, bam[j] + 0.1):
                continue
            # hai cạnh kề của cạnh khuất phải đâm vào tờ trên
            dau, cuoi = u[j], u[(j + 1) % 4]
            xa_dau, xa_cuoi = u[(j - 1) % 4], u[(j + 2) % 4]
            cham = []
            for goc_gan, goc_xa in ((dau, xa_dau), (cuoi, xa_cuoi)):
                v = goc_gan - goc_xa
                for he in np.linspace(0.3, 2.0, 171):
                    x = goc_xa + v * he
                    if cv2.pointPolygonTest(t.astype(np.float32).reshape(-1, 1, 2), (float(x[0]), float(x[1])), False) >= 0:
                        cham.append(x)
                        break
            if len(cham) < 2:
                continue
            ngang = np.hypot(*(t[1] - t[0])) + np.hypot(*(t[2] - t[3]))
            doc = np.hypot(*(t[3] - t[0])) + np.hypot(*(t[2] - t[1]))
            w, h = (1000.0, 1414.0) if doc >= ngang else (1414.0, 1000.0)
            H = cv2.getPerspectiveTransform(t.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
            f = _doi([xa_dau, xa_cuoi, cham[0], cham[1]], H)
            if not np.isfinite(f).all() or np.abs(f).max() > 12000:
                continue
            truc = (f[2] - f[0]) / max(1e-6, np.hypot(*(f[2] - f[0]))) + (f[3] - f[1]) / max(1e-6, np.hypot(*(f[3] - f[1])))
            truc /= max(1e-6, float(np.hypot(*truc)))
            vt = max(float(f[2] @ truc), float(f[3] @ truc)) + 15.0
            vuong = np.array([-truc[1], truc[0]])
            hai = _doi([truc * vt, truc * vt + vuong * 300.0], np.linalg.inv(H))
            moi_canh = _duong(hai[0], hai[1])
            x1, x2 = _giao_diem(moi_canh, _duong(xa_dau, dau)), _giao_diem(moi_canh, _duong(xa_cuoi, cuoi))
            if x1 is None or x2 is None:
                continue
            moi = u.copy()
            moi[j], moi[(j + 1) % 4] = x1, x2
            ty = cv2.contourArea(moi.astype(np.float32)) / max(1.0, cv2.contourArea(u.astype(np.float32)))
            if not cv2.isContourConvex(moi.astype(np.float32).reshape(-1, 1, 2)) or not 0.7 <= ty <= 1.8 \
                    or not all(50.0 <= g <= 130.0 for g in tinh_4_goc_noi(moi)):
                continue
            m = np.zeros((cao, rong), np.uint8)
            cv2.fillPoly(m, [np.round(moi).astype(np.int32)], 255)
            cv2.fillPoly(m, [np.round(t).astype(np.int32)], 0)
            cac_bao, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cac_bao:
                continue
            thay = cv2.approxPolyDP(max(cac_bao, key=cv2.contourArea), 1.5, True).reshape(-1, 2)
            kq[iu] = replace(
                ds[iu], bon_goc=[[round(float(x * sx), 2), round(float(y * sy), 2)] for x, y in moi],
                bi_che=True, chong_tai_lieu_khac=True, do_tin_cay=min(ds[iu].do_tin_cay, 0.7),
                vung_thay=[[round(float(x * sx), 2), round(float(y * sy), 2)] for x, y in thay])
            kq[it] = replace(kq[it], chong_tai_lieu_khac=True)
            break
    return kq


NGUONG_VET_MEP_CHUNG = 2.0  # mức xám trung bình: tờ trên sáng hơn vệt bóng sát mép nó ít nhất chừng này


def _tach_hai_to_dinh_nhau(anh_bgr: np.ndarray) -> list:
    """Hai tờ trắng đè lên nhau, mép chung gần như không có độ chênh sáng: tách dựa vào đường bao của cả khối.

    Chỗ mép hai tờ cắt nhau, đường bao khối bị LÕM vào. Mép chung là một đường thẳng đi qua điểm lõm đó; hướng của nó
    dò theo vệt bóng mảnh (phía tờ trên sáng hơn). Ba cạnh còn lại của tờ trên và các cạnh của tờ dưới là mép thật
    trên đường bao. Trả [tờ trên, tờ dưới], hoặc [] nếu không đủ chắc.
    """
    nho, sx, sy = thu_nho_anh_de_tim_goc(anh_bgr, CHIEU_CAO_NHIEU_TL)
    cao, rong = nho.shape[:2]
    md, dien_tich = min(cao, rong), float(cao * rong)
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)
    k5 = np.ones((5, 5), np.uint8)
    gan = cv2.GaussianBlur(xam, (3, 3), 0).astype(np.float32)
    grad: list[np.ndarray] = []
    for a in (cv2.GaussianBlur(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, k5), (5, 5), 0).astype(np.float32), gan):
        grad += [cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)]
    khong_co = np.zeros((cao, rong), bool)

    def _lech(a: float, b: float) -> float:
        d = abs(a - b) % np.pi
        return min(d, np.pi - d)

    def _phap(th: float) -> np.ndarray:
        return np.array([-np.sin(th), np.cos(th)])

    def _vet(p: np.ndarray, r: np.ndarray, tam: np.ndarray) -> float:
        """Độ rõ của vệt mép chung trên đoạn p-r (chỉ phần trong ảnh): phía tờ trên sáng hơn phía ngoài, đều suốt đoạn."""
        dai = float(np.hypot(*(r - p)))
        phap = np.array([-(r - p)[1], (r - p)[0]]) / max(dai, 1e-6)
        if np.dot(tam - (p + r) / 2, phap) < 0:
            phap = -phap
        d = p + (r - p) * np.linspace(0.03, 0.97, max(20, int(dai / 2)))[:, None]
        d = d[(d[:, 0] > 5) & (d[:, 1] > 5) & (d[:, 0] < rong - 6) & (d[:, 1] < cao - 6)]
        if len(d) * 2 < 0.12 * md:
            return -1.0

        def _lay(o: float) -> np.ndarray:
            z = np.round(d + phap * o).astype(int)
            return gan[z[:, 1], z[:, 0]]

        chenh = np.clip(np.maximum(_lay(2), _lay(3)) - np.minimum(_lay(-1), _lay(0)), -8.0, 8.0)
        # lấy phần tư đoạn kém nhất làm trọng số: vệt thật chạy suốt, còn chữ chỉ tối từng chỗ
        return float(0.5 * chenh.mean() + 0.5 * min(x.mean() for x in np.array_split(chenh, 4)))

    tot: tuple | None = None
    for mat_na in _cac_mat_na_tach_nen(nho):
        k = max(5, int(0.012 * md)) | 1
        dem = cv2.copyMakeBorder(mat_na, k, k, k, k, cv2.BORDER_REPLICATE)
        sach = cv2.morphologyEx(dem, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))[k:-k, k:-k]
        cac_bao, _ = cv2.findContours(sach, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cac_bao:
            continue
        bao = max(cac_bao, key=cv2.contourArea)
        if cv2.contourArea(bao) < 0.2 * dien_tich:
            continue
        khoi = np.zeros((cao, rong), np.uint8)
        cv2.drawContours(khoi, [bao], -1, 255, -1)
        mep = _mep_that_tu_duong_bao(bao, khong_co, rong, cao, tuple(grad))
        mep = sorted(mep, key=lambda m: -m[2])[:8]
        if len(mep) < 4:
            continue
        # điểm lõm của đường bao (không nằm trên viền ảnh)
        dg = cv2.approxPolyDP(bao, max(2.5, 0.005 * md), True).reshape(-1, 2).astype(np.float64)
        chieu = np.sign(cv2.contourArea(dg.astype(np.float32), True))
        lom = []
        for i in range(len(dg)):
            u, v = dg[i] - dg[i - 1], dg[(i + 1) % len(dg)] - dg[i]
            xoay = float(np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v))) * chieu
            x, y = dg[i]
            if xoay < -12 and 6 < x < rong - 7 and 6 < y < cao - 7:
                lom.append(dg[i])
        if not lom:
            continue

        for a in mep:
            for b in mep:
                if a is b or _lech(a[0], b[0]) > np.radians(GOC_LECH_CAP_DOI_DIEN):
                    continue
                for d in mep:
                    if d is a or d is b or _lech(d[0], a[0]) < np.radians(55) or _lech(d[0], b[0]) < np.radians(55):
                        continue
                    for n in lom:
                        if abs(float(_phap(a[0]) @ n) - a[1]) > 0.03 * md:
                            continue  # điểm lõm phải nằm ở đầu một cạnh của tờ trên
                        if abs(float(_phap(d[0]) @ n) - d[1]) < 0.15 * md:
                            continue
                        x1, x2 = _giao_diem(a, d), _giao_diem(b, d)
                        if x1 is None or x2 is None or np.hypot(*(x1 - x2)) < 0.15 * md:
                            continue
                        for goc in np.radians(np.arange(-30, 30.1, 1.0)):
                            chung = _duong_qua_diem((d[0] + goc) % np.pi, n)
                            y1, y2 = _giao_diem(a, chung), _giao_diem(b, chung)
                            if y1 is None or y2 is None:
                                continue
                            tg = np.array([x1, y1, y2, x2])
                            if (np.abs(tg - [rong / 2, cao / 2]) > [0.9 * rong, 0.9 * cao]).any() \
                                    or not cv2.isContourConvex(tg.astype(np.float32).reshape(-1, 1, 2)):
                                continue
                            if not all(60.0 <= g <= 120.0 for g in tinh_4_goc_noi(tg)):
                                continue
                            vet = _vet(y1, y2, tg.mean(axis=0))
                            if vet < NGUONG_VET_MEP_CHUNG or (tot is not None and vet <= tot[0]):
                                continue
                            tren = np.zeros((cao, rong), np.uint8)
                            cv2.fillPoly(tren, [np.round(tg).astype(np.int32)], 255)
                            dt_tren = cv2.countNonZero(tren)
                            # tờ trên phải toàn là giấy, và phần còn lại của khối phải đủ lớn để là một tờ
                            if dt_tren < 0.08 * dien_tich or cv2.countNonZero(cv2.bitwise_and(tren, khoi)) < 0.96 * dt_tren:
                                continue
                            _, canh, trong = _do_bam_canh_chi_tiet(tg, tuple(grad), khoi, rong, cao)
                            if sorted(canh)[1] < 0.6:
                                continue  # ba cạnh kia phải là mép thật
                            con = cv2.bitwise_and(khoi, cv2.bitwise_not(cv2.dilate(tren, k5, iterations=2)))
                            con = cv2.morphologyEx(con, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
                            so, nhan, tk, _ = cv2.connectedComponentsWithStats(con, connectivity=8)
                            if so < 2:
                                continue
                            i = 1 + int(np.argmax(tk[1:, cv2.CC_STAT_AREA]))
                            if tk[i, cv2.CC_STAT_AREA] < 0.05 * dien_tich:
                                continue
                            tot = (vet, sap_xep_4_goc(tg).astype(np.float64), tren, (nhan == i).astype(np.uint8) * 255, khoi, canh)
        if tot is not None:
            break
    if tot is None:
        return []
    vet, tg, tren, vung, khoi, canh = tot
    duoi = _to_duoi_cung_mat_phang(vung, tren, tg, tuple(grad), rong, cao) \
        or _hoan_thien_to_bi_che(vung, [], tuple(grad), khoi, tren, rong, cao)
    if duoi is None:
        return []
    tg_d, _, bam_d = duoi
    m_duoi = np.zeros((cao, rong), np.uint8)
    cv2.fillPoly(m_duoi, [np.round(tg_d).astype(np.int32)], 255)
    # hai khung phải giải thích gần trọn khối giấy
    if cv2.countNonZero(cv2.bitwise_and(khoi, cv2.bitwise_or(tren, m_duoi))) < 0.94 * cv2.countNonZero(khoi):
        return []
    thay = cv2.bitwise_and(m_duoi, cv2.bitwise_not(tren))
    cac_bao, _ = cv2.findContours(thay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cac_bao:
        return []
    vung_thay = cv2.approxPolyDP(max(cac_bao, key=cv2.contourArea), 1.5, True).reshape(-1, 2).astype(np.float64)

    def _goc(q: np.ndarray) -> list[list[float]]:
        return [[round(float(x * sx), 2), round(float(y * sy), 2)] for x, y in q]

    def _cham(q: np.ndarray) -> bool:
        return bool(((q <= 3) | (q >= np.array([rong - 4, cao - 4]))).any())

    kq = [
        TaiLieuPhatHien(_goc(tg), round(cv2.contourArea(tg.astype(np.float32)) / dien_tich, 4),
                        round(float(np.mean(canh)), 3), 0.95, 0.7, _cham(tg), chong_tai_lieu_khac=True),
        TaiLieuPhatHien(_goc(tg_d), round(cv2.contourArea(tg_d.astype(np.float32)) / dien_tich, 4),
                        round(float(bam_d), 3), 1.0, 0.6, _cham(tg_d), chong_tai_lieu_khac=True, bi_che=True,
                        vung_thay=_goc(vung_thay)),
    ]
    return sorted(kq, key=lambda t: np.mean([p[1] for p in t.bon_goc]))


def _dac_trung_mep(nho):
    """Ảnh Lab (đơn vị thật) và độ lệch chuẩn cục bộ, dùng để kiểm hai bên một cạnh."""
    lab = cv2.cvtColor(cv2.GaussianBlur(nho, (3, 3), 0).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)
    # lớp 0: ảnh gốc; lớp 1: đã xóa nét mảnh, để dòng kẻ vở chạy ra tận mép không làm mặt giấy bị coi là "có vân"
    lop = []
    for x in (xam, cv2.morphologyEx(xam, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))):
        x = x.astype(np.float32)
        tb = cv2.blur(x, (5, 5))
        lop.append(np.sqrt(np.maximum(cv2.blur(x * x, (5, 5)) - tb * tb, 0)))
    return lab, np.dstack(lop)


def _bang_chung_mep(diem, phap, lab, lech, nguong=5.0):
    """Bằng chứng "đây là mép giấy, giấy nằm phía +phap" tại từng điểm, 0..1.

    Mép giấy khác dòng chữ, đường kẻ bảng, vân gỗ ở chỗ: màu hai bên KHÁC nhau ngay sát đường và phía giấy phẳng.
    Khe giữa hai tờ trắng chồng nhau (hai bên cùng màu, giữa là vệt tối) chỉ được tính một nửa, vì đường kẻ cũng vậy.
    """
    cao, rong = lech.shape[:2]

    def lay(o, m):
        p = np.round(diem + phap * o).astype(int)
        return m[np.clip(p[:, 1], 0, cao - 1), np.clip(p[:, 0], 0, rong - 1)]

    trong = np.median([lay(o, lab) for o in (4, 6, 8, 10)], axis=0)
    ngoai = np.median([lay(-o, lab) for o in (4, 6, 8, 10)], axis=0)
    buoc = np.linalg.norm(trong - ngoai, axis=1)
    sat = np.linalg.norm(np.median([lay(o, lab) for o in (2, 3)], axis=0)
                         - np.median([lay(-o, lab) for o in (2, 3)], axis=0), axis=1)
    phang, phang_xoa_net = (np.median([lay(o, lech) for o in (5, 8)], axis=0) < 6).T
    # giấy hầu như luôn sáng hơn nền; phía "giấy" mà tối hơn thì nhiều khả năng đang đứng ngoài tờ giấy nhìn vào
    co_buoc = np.where(trong[:, 0] < ngoai[:, 0] - 6, 0.85, 1.0)
    vet = np.min([lay(o, lab)[:, 0] for o in (-2, -1, 0, 1, 2)], axis=0)
    khe = np.minimum(trong[:, 0], ngoai[:, 0]) - vet
    diem_buoc = np.where((phang | (phang_xoa_net & (buoc > 5))) & (buoc > nguong) & (sat > 0.45 * buoc), co_buoc, 0.0)
    diem_khe = np.where(phang & (khe > 0.4 * nguong) & (buoc < 8), 0.5 if nguong > 4 else 0.8, 0.0)
    return np.maximum(diem_buoc, diem_khe)


def _duong_ung_vien(nho, toi_da=44):
    """Các đường thẳng (theta, rho) có thể là mép giấy, gom từ đoạn LSD trên vài phiên bản của ảnh."""
    cao, rong = nho.shape[:2]
    md = min(cao, rong)
    xam = cv2.cvtColor(nho, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(nho, cv2.COLOR_BGR2LAB)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    nguon = [xam, cv2.medianBlur(cv2.morphologyEx(xam, cv2.MORPH_CLOSE, k), 5),
             cv2.medianBlur(cv2.convertScaleAbs(lab[..., 2], alpha=2, beta=-128), 5)]
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    doan = []
    for a in nguon:
        s = lsd.detect(a)[0]
        if s is not None:
            s = s.reshape(-1, 4)
            doan.append(s[np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]) > 0.045 * md])
    if not doan or not sum(map(len, doan)):
        return []
    s = np.concatenate(doan).astype(np.float64)
    dai = np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1])
    tt = np.argsort(-dai)[:900]
    s, dai = s[tt], dai[tt]
    goc = np.arctan2(s[:, 3] - s[:, 1], s[:, 2] - s[:, 0])
    con = np.ones(len(s), bool)
    ra = []
    for i in range(len(s)):
        if not con[i]:
            continue
        g, p = goc[i], s[i, :2]
        chon = np.zeros(len(s), bool)
        for _ in range(3):
            n = np.array([-np.sin(g), np.cos(g)])
            lg = np.abs((goc - g + np.pi / 2) % np.pi - np.pi / 2)
            kc = np.maximum(np.abs((s[:, :2] - p) @ n), np.abs((s[:, 2:] - p) @ n))
            chon = con & (lg < np.radians(2.5)) & (kc < 3.0)
            chon[i] = True
            pts, tr = np.concatenate([s[chon, :2], s[chon, 2:]]), np.tile(dai[chon], 2)
            p = np.average(pts, axis=0, weights=tr)
            u, _, _ = np.linalg.svd(((pts - p) * tr[:, None]).T @ (pts - p))
            g = np.arctan2(u[1, 0], u[0, 0])
        con &= ~chon
        ra.append((g % np.pi, p, float(dai[chon].sum())))
    ra.sort(key=lambda d: -d[2])
    return ra[:4 * toi_da]


def _bang_chung_mep_cong(diem, phap, lab, lech, nguong=5.0):
    """Như _bang_chung_mep nhưng mép được lượn vài điểm ảnh quanh đường thẳng (giấy cong, quăn mép)."""
    ra = _bang_chung_mep(diem, phap, lab, lech, nguong)
    for o, he in ((3, 0.95), (6, 0.85)):
        for dau in (1, -1):
            thieu = ra < he
            if thieu.any():
                ra[thieu] = np.maximum(ra[thieu], he * _bang_chung_mep(diem[thieu] + phap * o * dau, phap, lab, lech, nguong))
    return ra


def _ho_so_duong(g, p, lab, lech, nguong=5.0, buoc=4.0):
    """Lấy mẫu dọc cả đường trong ảnh; trả gốc p, hướng u, pháp n, mốc t, bằng chứng phía +n và phía -n."""
    cao, rong = lech.shape[:2]
    u, n = np.array([np.cos(g), np.sin(g)]), np.array([-np.sin(g), np.cos(g)])
    p = np.asarray(p) - u * (np.asarray(p) @ u)  # chân đường vuông góc từ gốc tọa độ
    t = np.arange(-2 * max(cao, rong), 2 * max(cao, rong), buoc)
    d = p + u * t[:, None]
    ok = ((d > 6) & (d < [rong - 7, cao - 7])).all(axis=1)
    t, d = t[ok], d[ok]
    if len(t) < 8:
        return None
    return p, u, n, t, d, _bang_chung_mep(d, n, lab, lech, nguong), _bang_chung_mep(d, -n, lab, lech, nguong)


def _ghep_tu_giac(hs, che, rong, cao, md, nguong_tb, nguong_nho):
    """Ghép 4 đường thành tứ giác, chấm mỗi cạnh = tỉ lệ bằng chứng trên phần cạnh nằm trong ảnh và không bị che."""
    N = len(hs)
    P = np.array([h[0] for h in hs]); U = np.array([h[1] for h in hs]); NN = np.array([h[2] for h in hs])
    R = np.einsum('ij,ij->i', P, NN)
    goc = np.arctan2(U[:, 1], U[:, 0])
    ao = np.array([h[3] is None for h in hs])
    tam = np.array([rong / 2, cao / 2])
    # cặp cạnh đối: phía +n của đường này hướng về đường kia
    cap = []
    for i in range(N):
        for j in range(i + 1, N):
            lg = abs((goc[i] - goc[j] + np.pi / 2) % np.pi - np.pi / 2)
            if lg > np.radians(24) or (ao[i] and ao[j]):
                continue
            # khoảng cách đo tại điểm gần tâm ảnh nhất của đường i
            q = tam - NN[i] * (tam @ NN[i] - R[i])
            d = q @ NN[j] - R[j]
            if abs(d) < 0.14 * md:
                continue
            q2 = tam - NN[j] * (tam @ NN[j] - R[j])
            cap.append((i, j, 1 if q2 @ NN[i] - R[i] > 0 else -1, 1 if d > 0 else -1, goc[i]))
    if len(cap) < 2:
        return []
    cap = np.array(cap)
    A, B = np.triu_indices(len(cap), 1)
    lg = np.abs((cap[A, 4] - cap[B, 4] + np.pi / 2) % np.pi - np.pi / 2)
    ok = lg > np.radians(58)
    A, B = A[ok], B[ok]
    if len(A) == 0:
        return []
    i, j, k, l = [cap[x, y].astype(int) for x, y in ((A, 0), (A, 1), (B, 0), (B, 1))]
    si, sj, sk, sl = [cap[x, y].astype(int) for x, y in ((A, 2), (A, 3), (B, 2), (B, 3))]
    ok = (ao[i].astype(int) + ao[j] + ao[k] + ao[l]) <= 2
    ok &= (i != k) & (i != l) & (j != k) & (j != l)
    i, j, k, l, si, sj, sk, sl = [v[ok] for v in (i, j, k, l, si, sj, sk, sl)]

    def giao(a, b):
        det = NN[a, 0] * NN[b, 1] - NN[a, 1] * NN[b, 0]
        return np.stack([(R[a] * NN[b, 1] - R[b] * NN[a, 1]) / det, (NN[a, 0] * R[b] - NN[b, 0] * R[a]) / det], 1)

    Q = np.stack([giao(i, k), giao(k, j), giao(j, l), giao(l, i)], 1)  # cạnh: i(3,0) k(0,1) j(1,2) l(2,3)
    m = 0.6 * max(rong, cao)
    ok = ((Q > -m) & (Q < [rong + m, cao + m])).all(axis=(1, 2))
    e = np.roll(Q, -1, 1) - Q
    ch = e[:, :, 0] * np.roll(e, -1, 1)[:, :, 1] - e[:, :, 1] * np.roll(e, -1, 1)[:, :, 0]
    ok &= (ch > 0).all(1) | (ch < 0).all(1)
    L = np.linalg.norm(e, axis=2)
    ok &= L.min(1) > 0.13 * md
    # hai cạnh đối không chênh nhau quá mức phối cảnh thường gặp; tỉ lệ khung hợp lý
    ok &= (np.maximum(L[:, 0], L[:, 2]) < 1.7 * np.minimum(L[:, 0], L[:, 2])) & (np.maximum(L[:, 1], L[:, 3]) < 1.7 * np.minimum(L[:, 1], L[:, 3]))
    tl = (L[:, 0] + L[:, 2]) / (L[:, 1] + L[:, 3])
    ok &= (tl < 3.2) & (tl > 1 / 3.2)
    i, j, k, l, si, sj, sk, sl, Q, L = [v[ok] for v in (i, j, k, l, si, sj, sk, sl, Q, L)]
    if len(i) == 0:
        return []
    # tích lũy bằng chứng dọc từng đường rồi tra theo hai đầu cạnh
    cut = np.zeros(len(i), int)
    T = np.zeros((len(i), 4)); C = np.zeros((len(i), 4)); CA = np.zeros((len(i), 4))
    moc = {}
    for c, h in enumerate(hs):
        if ao[c]:
            continue
        thay = ~che[c]
        moc[c] = (h[3], np.r_[0, np.cumsum(h[5] * thay)], np.r_[0, np.cumsum(h[6] * thay)], np.r_[0, np.cumsum(thay)],
                  np.arange(len(thay) + 1))
    for cot, (dg, dau, a, b) in enumerate(((i, si, 3, 0), (k, sk, 0, 1), (j, sj, 1, 2), (l, sl, 2, 3))):
        for c in np.unique(dg):
            if ao[c]:
                continue
            w = np.where(dg == c)[0]
            t, c1, c2, cn, ca = moc[c]
            x, y = (Q[w, a] - P[c]) @ U[c], (Q[w, b] - P[c]) @ U[c]
            le = 0.02 * np.abs(x - y)
            x, y = np.searchsorted(t, np.minimum(x, y) + le), np.searchsorted(t, np.maximum(x, y) - le)
            T[w, cot] = np.where(dau[w] > 0, c1[y] - c1[x], c2[y] - c2[x])
            C[w, cot] = cn[y] - cn[x]
            CA[w, cot] = ca[y] - ca[x]
            # mép thật thì rõ tới tận góc; đường kéo dài quá góc giấy thì đoạn cuối chỉ còn nền
            cs = np.where(dau[w] > 0, 0, 1)
            cc = np.stack([c1, c2])
            v = np.maximum(3, ((y - x) * 0.12).astype(int))
            for s, e in ((x, np.minimum(x + v, y)), (np.maximum(y - v, x), y)):
                nd = cn[e] - cn[s]
                cut[w] += (nd >= 3) & ((cc[cs, e] - cc[cs, s]) < 0.4 * nd)
    dem = np.maximum(C, 1)
    ti = T / dem
    co = C >= 8
    # ít nhất 2 cạnh kề (hoặc 3 cạnh) thật sự nhìn thấy; cạnh nhìn thấy nào cũng phải đạt
    du = (co & (C * 4 > 0.25 * L)).sum(1) >= 2
    tb = T.sum(1) / np.maximum(C.sum(1), 1)
    # một cạnh được phép bị che khoảng nửa (tay, điện thoại đè lên) nếu ba cạnh kia đều rõ
    tix = np.sort(np.where(co, ti, 1), axis=1)
    ok = du & ((tix[:, 0] >= nguong_nho) | ((tix[:, 0] >= 0.5) & (tix[:, 1] >= 0.88))) & (tb >= nguong_tb) & (C.sum(1) * 4 > 0.3 * L.sum(1))
    so_ao = ao[i].astype(int) + ao[j] + ao[k] + ao[l]
    # cạnh đối lệch nhau nhiều (khung xiên) thường là ghép nhầm một cạnh với bóng đổ hoặc mép vật khác
    e = np.roll(Q, -1, 1) - Q
    huong = np.arctan2(e[:, :, 1], e[:, :, 0])
    lech_song = np.degrees(np.max(np.abs((huong[:, :2] - huong[:, 2:] + np.pi / 2) % np.pi - np.pi / 2), axis=1))
    he_dang = np.clip(1 - np.maximum(0, lech_song - 6) / 25, 0.3, 1) * np.where(tix[:, 0] < nguong_nho, 0.75, 1.0)
    return [(Q[w], tb[w], 0.65 ** int(so_ao[w]), 0.7 ** int(cut[w]) * he_dang[w], C[w], CA[w]) for w in np.where(ok)[0]]


def _dien_tich_trong_anh(q, rong, cao):
    dt, _ = cv2.intersectConvexConvex(np.float32(q), np.float32([[0, 0], [rong, 0], [rong, cao], [0, cao]]))
    return float(dt)


def _doan_tot_nhat(bc: np.ndarray, moc: float = 0.45) -> float:
    """Đoạn liên tục có nhiều bằng chứng nhất trên một đường (cạnh ngắn mà rõ hơn đường dài mà lác đác)."""
    c = np.r_[0.0, np.cumsum(bc - moc)]
    return float((c - np.minimum.accumulate(c)).max())


def _ban_do_giay_trang(nho: np.ndarray, lap_hinh: bool = True) -> np.ndarray:
    """Mỗi điểm ảnh giống GIẤY TRẮNG tới đâu: 1 = đúng màu giấy, giảm dần nếu tối hơn (trong bóng), 0 = không phải.

    "Màu giấy" lấy từ chính ảnh: vùng phẳng, sáng nhất và ít màu nhất. Nền gỗ, chăn, túi, bìa vở màu khác màu này;
    sàn xi măng cùng màu xám nhưng tối hơn hẳn."""
    dong = cv2.morphologyEx(nho, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # xóa nét chữ
    lab = cv2.cvtColor(cv2.GaussianBlur(dong, (5, 5), 0).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    x = cv2.cvtColor(dong, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tb = cv2.blur(x, (7, 7))
    phang = np.sqrt(np.maximum(cv2.blur(x * x, (7, 7)) - tb * tb, 0)) < 5
    dam = np.hypot(lab[..., 1], lab[..., 2])
    chuan = phang & (dam < 30)
    if chuan.mean() < 0.03:
        return np.ones(nho.shape[:2], np.float32)
    diem = lab[..., 0] - 0.8 * dam
    # tách nhóm sáng (giấy) khỏi nhóm tối (nền xám phẳng) thay vì lấy theo tỉ lệ cố định: tờ giấy có thể rất nhỏ
    v = np.clip(diem[chuan] * 2.5, 0, 255).astype(np.uint8).reshape(-1, 1)
    nguong, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nguon = chuan & (diem * 2.5 > nguong)
    if nguon.mean() < 0.02:
        nguon = chuan
    giay = np.median(lab[nguon], axis=0)
    ti_le = lab[..., 0] / max(1.0, float(giay[0]))
    lech_mau = np.hypot(lab[..., 1] - giay[1], lab[..., 2] - giay[2])
    cung_mau = (lech_mau < 11) & (cv2.blur(phang.astype(np.float32), (9, 9)) > 0.45)
    # vải sọc, lưới: xóa nét xong trông như giấy; trên giấy thật thì nét chữ chỉ chiếm phần nhỏ
    goc = cv2.cvtColor(cv2.GaussianBlur(nho, (3, 3), 0), cv2.COLOR_BGR2GRAY).astype(np.float32)
    nen = np.maximum(x, 1.0)
    cung_mau &= cv2.blur((goc > 0.8 * nen).astype(np.float32), (31, 31)) > 0.6
    ra = np.where(cung_mau, np.clip((ti_le - 0.45) / 0.35, 0.0, 1.0), 0.0).astype(np.float32)
    if not lap_hinh:
        return ra
    # hình in trong trang: lỗ được giấy bao kín và nhỏ so với trang (bìa vở in kín hình thì lỗ chiếm gần hết)
    m = cv2.morphologyEx((ra > 0.5).astype(np.uint8) * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    bao, cap = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for i, c in enumerate(bao):
        cha = cap[0][i][3]
        if cha >= 0 and cv2.contourArea(c) < 0.38 * cv2.contourArea(bao[cha]):
            lo = np.zeros(m.shape, np.uint8)
            cv2.drawContours(lo, [c], -1, 255, -1)
            ra[(lo > 0) & (ra < 0.9)] = 0.9
    return ra


def _duong_tu_goc_lo_ra(ds_duong: list, che_rong: np.ndarray, lab, lech, nguong: float, toi_da: int = 10) -> list:
    """Cạnh bên của tờ dưới có khi chỉ ló ra vài milimét, không đủ dài để dò được đường. Nhưng cạnh kề của nó kết thúc
    đúng ở góc giấy: dựng đường qua điểm kết thúc đó, theo hướng của các cạnh khác."""
    thay = []
    for h in ds_duong[:toi_da]:
        p = np.round(h[4]).astype(int)
        th = che_rong[p[:, 1], p[:, 0]] == 0
        for bc in (h[5], h[6]):
            c = np.r_[0.0, np.cumsum(np.where(th, bc, 0.45) - 0.45)]
            sau = int(np.argmax(c - np.minimum.accumulate(c)))
            truoc = int(np.argmin(c[:sau + 1]))
            if c[sau] - c[truoc] > 8:
                thay.append((h, h[4][truoc], h[4][min(sau, len(h[4]) - 1)]))
    ra, da_co = [], []
    for h, a, b in thay:
        for h2, _, _ in thay:
            if abs(float(h[1] @ h2[1])) > 0.5:
                continue
            g = np.arctan2(h2[1][1], h2[1][0]) % np.pi
            for d in (a, b):
                if any(abs((g - g0 + np.pi / 2) % np.pi - np.pi / 2) < 0.03 and abs((d - d0) @ n0) < 5 for g0, d0, n0 in da_co):
                    continue
                da_co.append((g, d, np.array([-np.sin(g), np.cos(g)])))
                hs = _ho_so_duong(g, d, lab, lech, nguong)
                if hs is not None:
                    ra.append(hs)
    return ra[:36]


def _tim_to_bang_mep(anh, cao_nho=900, nguong=5.0, can_giay=True, cong=False):
    """Tìm các tờ giấy bằng cách kiểm từng cạnh. Trả [(tứ giác theo ảnh gốc, điểm, bi_che)], tờ nằm trên đứng trước."""
    H, W = anh.shape[:2]
    he = cao_nho / max(H, W)
    nho = cv2.resize(anh, (int(round(W * he)), int(round(H * he))), interpolation=cv2.INTER_AREA if he < 1 else cv2.INTER_CUBIC)
    cao, rong = nho.shape[:2]
    md = min(cao, rong)
    lab, lech = _dac_trung_mep(nho)
    hs = []
    for g, p, _ in _duong_ung_vien(nho):
        h = _ho_so_duong(g, p, lab, lech, nguong)
        if h is None:
            continue
        diem = max(_doan_tot_nhat(h[5]), _doan_tot_nhat(h[6])) * 4
        if diem > 0.02 * md:
            hs.append((diem, h))
    hs.sort(key=lambda x: -x[0])
    tat_ca = [h for _, h in hs]
    if cong:  # chỉ tính lại các đường đáng kể (tốn thời gian)
        tat_ca = [(*h[:5], _bang_chung_mep_cong(h[4], h[2], lab, lech, nguong), _bang_chung_mep_cong(h[4], -h[2], lab, lech, nguong))
                  for h in tat_ca[:60]]
    hs = tat_ca[:40]
    if len(hs) < 2:
        return []
    # cạnh "ảo": tờ bị mép ảnh cắt thì cạnh nằm ngoài ảnh, dựng song song với các cạnh thấy được
    goc_ao = []
    for h in hs[:14]:
        g = np.arctan2(h[1][1], h[1][0]) % np.pi
        if all(abs((g - x + np.pi / 2) % np.pi - np.pi / 2) > np.radians(4) for x in goc_ao):
            goc_ao.append(g)
    dinh = np.float64([[0, 0], [rong, 0], [rong, cao], [0, cao]])
    for g in goc_ao[:6]:
        u, n = np.array([np.cos(g), np.sin(g)]), np.array([-np.sin(g), np.cos(g)])
        for r in ((dinh @ n).min(), (dinh @ n).max()):
            hs.append((n * r, u, n, None))
    duong_ao = hs[min(40, len(tat_ca)):]
    chon = []
    mat = np.zeros((cao, rong), np.uint8)

    def ngoai_sang_hon(q, trong_sang):
        """Hình in trên trang: quanh khung vẫn là giấy, sáng hơn cả phần sáng bên trong khung."""
        t = q.mean(0)
        e = np.roll(q, -1, 0) - q
        dem = tong = 0
        for i in range(4):
            n = np.array([-e[i][1], e[i][0]]) / max(1.0, np.linalg.norm(e[i]))
            n = -n if n @ (t - q[i]) > 0 else n
            d = q[i] + e[i] * np.linspace(0.05, 0.95, 40)[:, None] + n * 12
            d = d[((d > 2) & (d < [rong - 3, cao - 3])).all(1)].astype(int)
            if len(d) >= 10:
                v = lab[d[:, 1], d[:, 0]]
                tong += 1
                dem += np.median(v[:, 0]) > trong_sang + 4 and np.median(np.hypot(v[:, 1], v[:, 2])) < 20
        return tong >= 2 and dem >= max(2, tong - 1)

    def mau(q):
        m = np.zeros((cao, rong), np.uint8)
        cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 255)
        m = cv2.bitwise_and(m, cv2.bitwise_not(mat))
        if cv2.countNonZero(m) < 50:
            return None
        v = lab[m > 0][::7]
        return np.percentile(v[:, 0], 70), np.median(np.hypot(v[:, 1], v[:, 2])), cv2.countNonZero(m)

    sang_nhat = np.percentile(lab[..., 0], 95)
    thu = 0.33
    giay_trang = cv2.resize(_ban_do_giay_trang(nho), None, fx=thu, fy=thu, interpolation=cv2.INTER_AREA) if can_giay else None

    def do_phu_giay(q, mat_nho):  # phần khung đang nhìn thấy là giấy trắng bao nhiêu
        m = np.zeros(giay_trang.shape, np.uint8)
        cv2.fillConvexPoly(m, np.round(q * thu).astype(np.int32), 255)
        m[mat_nho > 0] = 0
        return cv2.mean(giay_trang, m)[0] if cv2.countNonZero(m) > 20 else 0.0

    for lan in range(8):
        che_rong = cv2.dilate(mat, np.ones((13, 13), np.uint8))  # mép của tờ trên không phải mép của tờ dưới
        if chon:  # tờ dưới: bỏ phần đã thuộc tờ trên rồi chọn lại đường, để cạnh ngắn còn ló ra cũng được xét
            diem = []
            for h in tat_ca:
                p = np.round(h[4]).astype(int)
                th = che_rong[p[:, 1], p[:, 0]] == 0
                diem.append(max(_doan_tot_nhat(h[5][th]), _doan_tot_nhat(h[6][th])) if th.any() else 0.0)
            hs = [tat_ca[c] for c in np.argsort(diem)[::-1][:40] if diem[c] * 4 > 0.03 * md]
            hs = hs + _duong_tu_goc_lo_ra(hs, che_rong, lab, lech, nguong) + duong_ao
        che = [None if h[3] is None else che_rong[np.round(h[4]).astype(int)[:, 1], np.round(h[4]).astype(int)[:, 0]] > 0 for h in hs]
        uv = _ghep_tu_giac(hs, che, rong, cao, md, 0.8 if nguong > 3 else 0.68, 0.68 if nguong > 3 else 0.55)
        if lan and not uv:
            break
        ds = []
        for q, tb, he_ao, he_goc, C, CA in uv:
            dt = _dien_tich_trong_anh(q, rong, cao)
            if dt < 0.04 * cao * rong:
                continue
            ds.append((dt ** 0.5 * (1.0 if chon else he_ao) * he_goc * tb ** 8 * min(1, C.sum() * 4 / np.linalg.norm(np.roll(q, -1, 0) - q, axis=1).sum()), q, tb, C, CA, dt))
        ds.sort(key=lambda x: -x[0])
        if can_giay:
            mat_nho = cv2.resize(mat, (giay_trang.shape[1], giay_trang.shape[0]), interpolation=cv2.INTER_NEAREST)
            co_phu = [(d, do_phu_giay(d[1], mat_nho)) for d in ds[:500]]
            ds = sorted([(d[0] * min(1.0, p / 0.92) ** 8, *d[1:]) for d, p in co_phu if p > 0.68], key=lambda x: -x[0])
        duoc = None
        for d in ds[:400]:
            q = d[1]
            giao = [cv2.intersectConvexConvex(np.float32(q), np.float32(c[0]))[0] for c in chon]
            if any(g > 0.6 * min(_dien_tich_trong_anh(c[0], rong, cao), d[5]) for g, c in zip(giao, chon)):
                continue
            m = mau(q)
            if m is None or m[2] < 0.35 * d[5] or m[0] < 0.55 * sang_nhat or m[1] > 70 or ngoai_sang_hon(q, m[0]):
                continue
            # tờ bị che: phải khuất thật (phần che nằm trong tờ trên), còn lại coi là tờ rời
            khuat = bool(((d[4] - d[3]) > 0.4 * np.maximum(d[4], 1)).any())  # có cạnh chui dưới / nấp sát tờ trên
            duoc = (q, d[2], bool(chon and (khuat or max(giao, default=0) > 0.01 * d[5])), d)
            break
        if duoc is None:
            break
        chon.append(duoc)
        cv2.fillConvexPoly(mat, np.round(duoc[0]).astype(np.int32), 255)
    if not chon and nguong > 3:  # giấy trắng trên bàn trắng: chênh lệch rất nhỏ, thử lại với ngưỡng thấp
        return _tim_to_bang_mep(anh, cao_nho, 1.8, can_giay, cong)
    ti = np.array([W / rong, H / cao])
    return [(c[0] * ti, c[1], c[2]) for c in chon]


def _be_mat_giay(anh_bgr: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    """(độ sáng phần giấy, tỉ lệ diện tích phẳng lì sau khi xóa nét chữ) bên trong khung."""
    he = 900 / max(anh_bgr.shape[:2])
    nho = cv2.resize(anh_bgr, None, fx=he, fy=he, interpolation=cv2.INTER_AREA if he < 1 else cv2.INTER_CUBIC)
    lab, lech = _dac_trung_mep(nho)
    m = np.zeros(nho.shape[:2], np.uint8)
    q = np.asarray(q, np.float64) * he
    cv2.fillConvexPoly(m, np.round(q.mean(0) + (q - q.mean(0)) * 0.93).astype(np.int32), 255)
    if not m.any():
        return 0.0, 0.0
    return float(np.percentile(lab[..., 0][m > 0], 70)), float((lech[..., 1][m > 0] < 3).mean())


def _mau_giua_khung(anh_bgr: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Sắc màu (a, b của Lab) ở phần giữa khung."""
    cao, rong = anh_bgr.shape[:2]
    m = np.zeros((cao, rong), np.uint8)
    cv2.fillConvexPoly(m, np.round(q.mean(0) + (q - q.mean(0)) * 0.7).astype(np.int32), 255)
    x, y, w, h = cv2.boundingRect(m)
    if w == 0:
        return np.zeros(2)
    lab = cv2.cvtColor(anh_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2LAB)
    return np.median(lab[m[y:y + h, x:x + w] > 0][:, 1:], axis=0).astype(np.float64)


def _thu_canh_khuat(q: np.ndarray, thay: np.ndarray, du: float) -> np.ndarray:
    """Cạnh của tờ dưới nằm khuất hẳn thì không biết ở đâu: kéo về sát phần nhìn thấy, tránh khung phủ trùm tờ trên."""
    bao, _ = cv2.findContours(thay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not bao:
        return q
    p = max(bao, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    q = q.copy()
    for i in range(4):
        a, b, sau, truoc = i, (i + 1) % 4, (i + 2) % 4, (i + 3) % 4
        n = np.array([-(q[b] - q[a])[1], (q[b] - q[a])[0]])
        n /= max(1e-6, np.linalg.norm(n))
        n = -n if n @ (q.mean(0) - q[a]) < 0 else n  # hướng vào trong
        ho = float(((p - q[a]) @ n).min()) - du
        if ho < 2 * du:
            continue
        for g, kia in ((a, truoc), (b, sau)):
            v = q[kia] - q[g]
            q[g] = q[g] + v * min(0.8, ho / max(1e-6, v @ n))
    return q


def _dai_mau_hai_ben(lab: np.ndarray, a: np.ndarray, b: np.ndarray, tam: np.ndarray):
    """Màu giấy (phần sáng, bỏ qua nét chữ) ở dải trong và dải ngoài một cạnh, tại các điểm nằm trong ảnh."""
    cao, rong = lab.shape[:2]
    n = np.array([-(b - a)[1], (b - a)[0]]) / max(1e-6, np.linalg.norm(b - a))
    n = -n if n @ (tam - a) < 0 else n
    d = a + (b - a) * np.linspace(0.04, 0.96, 50)[:, None]
    d = d[((d > 8) & (d < [rong - 9, cao - 9])).all(1)]
    ra = []
    for phia in (1, -1):
        v = np.stack([lab[np.clip(p[:, 1], 0, cao - 1), np.clip(p[:, 0], 0, rong - 1)]
                      for p in (np.round(d + n * phia * o).astype(int) for o in range(6, 31, 4))])
        sang = np.argsort(v[..., 0], axis=0)[-2]
        ra.append(np.take_along_axis(v, sang[None, :, None], axis=0)[0])
    return ra


def _la_khung_trong_trang(anh_bgr: np.ndarray, q: np.ndarray, cac_to: list) -> bool:
    """Ô bảng, khung kẻ trong trang chụp sát: hai bên cạnh cùng một màu giấy và ngoài khung còn nhiều chữ
    không thuộc tờ nào khác."""
    cao, rong = anh_bgr.shape[:2]
    if _dien_tich_trong_anh(q, rong, cao) > 0.35 * rong * cao:
        return False
    he = 900 / max(cao, rong)
    lab, _ = _dac_trung_mep(cv2.resize(anh_bgr, None, fx=he, fy=he, interpolation=cv2.INTER_AREA if he < 1 else cv2.INTER_CUBIC))
    giong = 0
    for i in range(4):
        trong, ngoai = _dai_mau_hai_ben(lab, q[i] * he, q[(i + 1) % 4] * he, q.mean(0) * he)
        giong += len(trong) >= 10 and np.median(np.linalg.norm(trong - ngoai, axis=1)) < 2.5
    if giong < 3:
        return False
    ca = [[0.0, 0.0], [rong - 1.0, 0.0], [rong - 1.0, cao - 1.0], [0.0, cao - 1.0]]
    trong = sum(_dem_ky_tu_trong_khung(anh_bgr, c[0].tolist()) for c in cac_to)
    return _dem_ky_tu_trong_khung(anh_bgr, ca) > 2 * trong + 40


def _day_canh_ra_mep(anh_bgr: np.ndarray, r: list) -> list:
    """Cạnh khung mà bên ngoài vẫn cùng màu giấy là cạnh nằm giữa trang (dòng chữ, đường kẻ, mép hình): mép thật hơi cong
    nên thua điểm. Đẩy cạnh đó ra ngoài, cho xoay nhẹ, tới chỗ màu hai bên khác hẳn nhau."""
    he = 900 / max(anh_bgr.shape[:2])
    nho = cv2.resize(anh_bgr, None, fx=he, fy=he, interpolation=cv2.INTER_AREA if he < 1 else cv2.INTER_CUBIC)
    cao, rong = nho.shape[:2]
    lab, lech = _dac_trung_mep(nho)
    k13 = np.ones((13, 13), np.uint8)

    def mau_giay(d, n, phia):  # phần sáng nhất của dải cạnh đường, để nét chữ không tính vào màu giấy
        p = np.round(d[None] + n * phia * np.arange(6, 27, 4)[:, None, None]).astype(int)
        v = lab[np.clip(p[..., 1], 0, cao - 1), np.clip(p[..., 0], 0, rong - 1)]
        return np.take_along_axis(v, np.argsort(v[..., 0], axis=0)[-2][None, :, None], axis=0)[0]

    ra = []
    for chi_so, (q0, diem, che) in enumerate(r):
        q = np.asarray(q0, np.float64) * he
        khac_to = np.zeros((cao, rong), np.uint8)
        for j, c in enumerate(r):
            if j != chi_so:  # chỗ giáp tờ khác thì hai bên đều là giấy, không kết luận được gì
                cv2.fillConvexPoly(khac_to, np.round(np.asarray(c[0]) * he).astype(np.int32), 255)
        khac_to = cv2.dilate(khac_to, k13)

        def diem_thay(a, b):
            d = a + (b - a) * np.linspace(0.03, 0.97, max(12, int(np.linalg.norm(b - a) / 6)))[:, None]
            d = d[((d > 8) & (d < [rong - 9, cao - 9])).all(1)]
            return d[khac_to[d[:, 1].astype(int), d[:, 0].astype(int)] == 0] if len(d) else d

        doi = False
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            truoc, sau = q[(i + 3) % 4], q[(i + 2) % 4]
            u = (b - a) / max(1e-6, np.linalg.norm(b - a))
            n = np.array([-u[1], u[0]])
            n = -n if n @ (q.mean(0) - a) < 0 else n
            d = diem_thay(a, b)
            if len(d) < 10:
                continue
            trong = mau_giay(d, n, 1)
            if np.median(np.linalg.norm(trong - mau_giay(d, n, -1), axis=1)) > 3.0:
                continue
            # khe giữa hai tờ trắng cũng cùng màu hai bên, nhưng vệt tối chạy liền suốt cạnh; dòng chữ thì đứt quãng
            if not che and np.max([_bang_chung_mep(d + n * s, n, lab, lech, 1.8) for s in (-2, 0, 2)], axis=0).mean() > 0.68:
                continue
            giay = np.median(trong, axis=0)
            tot = None
            for o in range(6, int(0.45 * max(cao, rong)), 4):
                giua = diem_thay(a - n * o, b - n * o)
                if len(giua) < 8:
                    break
                # vừa đi qua mép rồi thì thôi: dải bên trong không còn là giấy
                if np.median(np.linalg.norm(mau_giay(giua + n * 12, n, 1) - giay, axis=1)) > 14:
                    break
                for g in np.radians(np.arange(-5, 5.1, 1)):
                    u2 = np.array([u[0] * np.cos(g) - u[1] * np.sin(g), u[0] * np.sin(g) + u[1] * np.cos(g)])
                    n2 = np.array([n[0] * np.cos(g) - n[1] * np.sin(g), n[0] * np.sin(g) + n[1] * np.cos(g)])
                    tam = (a + b) / 2 - n * o
                    dau = []
                    for goc, kia in ((a, truoc), (b, sau)):  # giao với hai cạnh kề kéo dài
                        v = goc - kia
                        mau_so = v @ n2
                        dau.append(kia + v * (((tam - kia) @ n2) / mau_so) if abs(mau_so) > 1e-6 else goc)
                    dd = diem_thay(dau[0], dau[1])
                    if len(dd) < 10:
                        continue
                    bc = np.max([_bang_chung_mep(dd + n2 * s, n2, lab, lech, 5.0) for s in (-3, 0, 3)], axis=0).mean()
                    if bc < 0.7 or (tot is not None and bc <= tot[0]):
                        continue
                    if np.median(np.linalg.norm(mau_giay(dd, n2, 1) - mau_giay(dd, n2, -1), axis=1)) > 8:
                        tot = (bc, dau)
            if tot is not None:
                q[i], q[(i + 1) % 4] = tot[1]
                doi = True
        if doi:  # không được đẩy trùm sang tờ khác
            def chong(z):
                return sum(cv2.intersectConvexConvex(np.float32(z), np.float32(np.asarray(c[0]) * he))[0]
                           for j, c in enumerate(r) if j != chi_so)
            doi = cv2.isContourConvex(np.float32(q)) and \
                chong(q) - chong(np.asarray(q0) * he) < 0.05 * cv2.contourArea(np.float32(np.asarray(q0) * he))
        ra.append((q / he if doi else q0, diem, che))
    return ra


def _xep_tren_duoi(anh_bgr: np.ndarray, r: list) -> list:
    """Hai khung chồng nhau: tờ nào còn thấy mép ngay trong vùng chồng là tờ nằm trên; tờ kia đánh dấu bị che."""
    if len(r) < 2:
        return r
    he = 900 / max(anh_bgr.shape[:2])
    lab, lech = _dac_trung_mep(cv2.resize(anh_bgr, None, fx=he, fy=he, interpolation=cv2.INTER_AREA if he < 1 else cv2.INTER_CUBIC))

    def ro_trong(q, kia):
        q, kia = q * he, np.float32(kia * he)
        tong = []
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            n = np.array([-(b - a)[1], (b - a)[0]]) / max(1e-6, np.linalg.norm(b - a))
            n = -n if n @ (q.mean(0) - a) < 0 else n
            d = a + (b - a) * np.linspace(0, 1, max(8, int(np.linalg.norm(b - a) / 4)))[:, None]
            d = d[[cv2.pointPolygonTest(kia, (float(x), float(y)), True) > 8 for x, y in d]]
            if len(d):
                tong.append(_bang_chung_mep(d, n, lab, lech, 1.8))
        tong = np.concatenate(tong) if tong else np.zeros(0)
        return float(tong.mean()) if len(tong) >= 6 else None

    ds = [list(c) for c in r]
    for i in range(len(ds)):
        for j in range(i + 1, len(ds)):
            giao = cv2.intersectConvexConvex(np.float32(ds[i][0]), np.float32(ds[j][0]))[0]
            if giao < 0.02 * min(cv2.contourArea(np.float32(c[0])) for c in (ds[i], ds[j])):
                continue
            a, b = ro_trong(ds[i][0], ds[j][0]), ro_trong(ds[j][0], ds[i][0])
            if a is None or b is None:
                continue
            if b > a + 0.25:
                ds[i], ds[j] = [*ds[j][:2], False], [*ds[i][:2], True]
            elif a > b + 0.25:
                ds[j][2] = True
    return [tuple(c) for c in ds]


def _to_theo_mep(anh_bgr: np.ndarray, diem_can: float = 0.88, da_tinh: dict | None = None, cong: bool = False) -> list:
    """Bộ dò chính: các tờ có đủ bốn cạnh đều kiểm được là mép giấy. Trả [] khi không chắc (để bộ dò cũ làm).

    Ảnh nhòe/lấy nét hụt thì mép rộng mấy điểm ảnh, nhìn ở cỡ nhỏ mới rõ, nên thử lại ở cỡ nhỏ khi cỡ lớn chưa chắc."""
    cao, rong = anh_bgr.shape[:2]
    da_tinh = {} if da_tinh is None else da_tinh  # kết quả từng cỡ ảnh, để lượt sau khỏi tính lại

    def tim(c, nguong):
        if (c, nguong) not in da_tinh:
            da_tinh[c, nguong] = _tim_to_bang_mep(anh_bgr, c, nguong, cong=cong)
        return da_tinh[c, nguong]

    r, co = [], 900
    for c, nguong in ((900, 5.0), (900, 1.8), (640, 5.0), (450, 5.0)):
        thu = tim(c, nguong)
        if thu and (not r or thu[0][1] > r[0][1] + 0.03):
            r, co = thu, c
        if r and r[0][1] >= 0.96:
            break
    if not r and not cong:  # mặt nạ giấy trắng loại hết (giấy màu đậm, giấy in kín hình): chỉ dựa vào mép
        r = _tim_to_bang_mep(anh_bgr, 900, 5.0, can_giay=False)
        da_tinh[900, 1.8] = []
    if r and r[0][1] < diem_can:
        return []
    r = [x for x in r if x[1] >= min(diem_can, 0.85) or (x[1] >= 0.75 and _dem_ky_tu_trong_khung(anh_bgr, x[0].tolist()) >= 20)]
    if not r:
        return []

    def trung(q, c):
        q, c = np.float32(q), np.float32(c)
        return cv2.intersectConvexConvex(q, c)[0] / max(1.0, min(cv2.contourArea(q), cv2.contourArea(c)))

    # tờ thứ hai có thể tương phản kém hẳn tờ đầu: dò lại với ngưỡng thấp, nhưng phải có chữ mới nhận
    for q, diem, _ in tim(co, 1.8):
        if max(trung(q, c[0]) for c in r) < 0.5 and _dem_ky_tu_trong_khung(anh_bgr, q.tolist()) >= 20:
            r.append((q, diem, False))
    r = _day_canh_ra_mep(anh_bgr, r)
    r = _xep_tren_duoi(anh_bgr, [c for c in r if c[1] >= 0.88 or not _la_khung_trong_trang(anh_bgr, c[0], r)])
    if not r:
        return []
    if len(r) > 1:  # mảng màu, hộp, khăn hình chữ nhật cạnh tờ giấy: không có chữ thì không phải tài liệu
        so_chu = [_dem_ky_tu_trong_khung(anh_bgr, c[0].tolist()) for c in r]
        if max(so_chu) >= 20:
            be_mat = [_be_mat_giay(anh_bgr, c[0]) for c in r]
            sang = be_mat[int(np.argmax(so_chu))][0]

            def _giong_giay(n, bm):  # vân vải, vân gỗ cũng bị đếm thành "chữ": xét thêm độ sáng và độ phẳng
                toi = bm[0] < 0.75 * sang
                return n >= 15 and not (toi and (bm[1] < 0.7 or n < 20)) and not (bm[1] < 0.65 and n < 20)

            r = [c for c, n, bm in zip(r, so_chu, be_mat) if _giong_giay(n, bm)]
        else:  # giấy trắng tinh cạnh vật có màu: giữ các tờ cùng màu với tờ lớn nhất
            mau = [_mau_giua_khung(anh_bgr, c[0]) for c in r]
            to = int(np.argmax([_dien_tich_trong_anh(c[0], rong, cao) for c in r]))
            r = [c for c, m in zip(r, mau) if np.linalg.norm(m - mau[to]) < 14]
    if len(r) == 1 and _dien_tich_trong_anh(r[0][0], rong, cao) < 0.12 * rong * cao and diem_can > 0.8 \
            and _dem_ky_tu_trong_khung(anh_bgr, r[0][0].tolist()) < 8:
        return []  # chỉ thấy một mảnh nhỏ không có chữ: chưa chắc là tài liệu, để bộ dò kia thử
    ds, tren = [], np.zeros((cao, rong), np.uint8)
    for q, diem, che in r:
        q = np.asarray(sap_xep_4_goc(q), np.float64)
        m = np.zeros((cao, rong), np.uint8)
        cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 255)
        vung = None
        if che:
            thay = cv2.bitwise_and(m, cv2.bitwise_not(tren))
            q = _thu_canh_khuat(q, thay, 0.02 * min(cao, rong))
            m = np.zeros((cao, rong), np.uint8)
            cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 255)
            thay = cv2.bitwise_and(m, thay)
            bao, _ = cv2.findContours(thay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if bao:
                vung = cv2.approxPolyDP(max(bao, key=cv2.contourArea), 0.003 * max(cao, rong), True).reshape(-1, 2).astype(float).tolist()
        tren = cv2.bitwise_or(tren, m)
        ds.append(TaiLieuPhatHien(
            bon_goc=[[round(float(x), 2), round(float(y), 2)] for x, y in q],
            ti_le_dien_tich=round(_dien_tich_trong_anh(q, rong, cao) / (rong * cao), 4),
            do_bam_canh=round(float(diem), 3), do_phu_giay=1.0, do_tin_cay=round(min(0.98, float(diem)), 3),
            cham_vien_anh=bool(((q < 0) | (q > [rong - 1, cao - 1])).any()),
            chong_tai_lieu_khac=False, bi_che=bool(che and vung), vung_thay=vung))
    for i, a in enumerate(ds):
        a.chong_tai_lieu_khac = any(j != i and trung(a.bon_goc, b.bon_goc) > 0.01 for j, b in enumerate(ds))
    return sorted(ds, key=lambda t: (round(float(np.mean([p[1] for p in t.bon_goc])) / (0.25 * cao)),
                                     float(np.mean([p[0] for p in t.bon_goc]))))


def _khung_co_mep(anh_bgr: np.ndarray, bon_goc) -> bool:
    """Khung của bộ dò cũ có nằm trên mép thật không (dung sai rộng vì giấy có thể cong): ít nhất 3 cạnh đạt một nửa."""
    he = 900 / max(anh_bgr.shape[:2])
    nho = cv2.resize(anh_bgr, None, fx=he, fy=he, interpolation=cv2.INTER_AREA if he < 1 else cv2.INTER_CUBIC)
    cao, rong = nho.shape[:2]
    lab, lech = _dac_trung_mep(nho)
    q = np.asarray(bon_goc, np.float64) * he
    dat = xet = 0
    ro_nhat = 0.0
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        dai = np.linalg.norm(b - a)
        if dai < 10:
            return False
        n = np.array([-(b - a)[1], (b - a)[0]]) / dai
        n = -n if n @ (q.mean(0) - a) < 0 else n
        d = a + (b - a) * np.linspace(0.04, 0.96, max(12, int(dai / 5)))[:, None]
        d = d[((d > 8) & (d < [rong - 9, cao - 9])).all(1)]
        if len(d) < 10:
            continue
        xet += 1
        bc = np.max([_bang_chung_mep(d + n * o, n, lab, lech, 2.5) for o in range(-9, 10, 3)], axis=0)
        # quanh khối chữ trong trang thì hai bên đều là giấy: so màu giấy (phần sáng, bỏ qua nét chữ) hai phía
        mau = []
        for phia in (1, -1):
            v = np.stack([lab[np.clip(p[:, 1], 0, cao - 1), np.clip(p[:, 0], 0, rong - 1)]
                          for p in (np.round(d + n * phia * o).astype(int) for o in range(8, 33, 4))])
            sang = np.argsort(v[..., 0], axis=0)[-2]
            mau.append(np.take_along_axis(v, sang[None, :, None], axis=0)[0])
        khac = np.linalg.norm(mau[0] - mau[1], axis=1)
        if np.median(khac) > 2.0:
            dat += bc.mean() >= 0.5
            ro_nhat = max(ro_nhat, float(bc.mean()))
    return bool(dat >= max(2, xet - 1) or (xet == 1 and ro_nhat >= 0.85))


def giay_trang_con_sot(anh_bgr: np.ndarray, cac_khung: Sequence) -> list[np.ndarray]:
    """Các mảng GIẤY TRẮNG CÓ CHỮ còn nằm ngoài mọi khung (đường bao theo tọa độ ảnh gốc): tờ bị sót hoặc khung cắt hụt.

    Màu giấy lấy từ chính các khung đã tìm được, nên đèn vàng hay ảnh tối vẫn đúng. Mặt bàn sáng màu bị loại vì không có chữ.
    """
    anh = chuan_hoa_sang_mau(anh_bgr)
    he = 900 / max(anh.shape[:2])
    nho = cv2.resize(anh, None, fx=he, fy=he, interpolation=cv2.INTER_AREA if he < 1 else cv2.INTER_CUBIC)
    cao, rong = nho.shape[:2]
    dong = cv2.morphologyEx(nho, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # xóa chữ, còn lại nền giấy
    lab = cv2.cvtColor(cv2.GaussianBlur(dong, (5, 5), 0).astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    trong = np.zeros((cao, rong), np.uint8)
    for q in cac_khung:
        cv2.fillConvexPoly(trong, np.round(np.asarray(q, np.float64) * he).astype(np.int32), 255)
    if not trong.any():
        return []
    giay = np.median(lab[trong > 0], axis=0)
    x = cv2.cvtColor(dong, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tb = cv2.blur(x, (7, 7))
    phang = np.sqrt(np.maximum(cv2.blur(x * x, (7, 7)) - tb * tb, 0)) < 5
    giong = (np.abs(lab[..., 0] - giay[0]) < 16) & (np.hypot(lab[..., 1] - giay[1], lab[..., 2] - giay[2]) < 9) & phang
    m = giong.astype(np.uint8) * 255
    m[cv2.dilate(trong, np.ones((11, 11), np.uint8)) > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m[cv2.dilate(trong, np.ones((7, 7), np.uint8)) > 0] = 0
    bao, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    giay_trang = _ban_do_giay_trang(nho)
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY)
    ra = []
    for c in bao:
        if cv2.contourArea(c) < 0.02 * cao * rong:
            continue
        to = (c / he).astype(np.float32)
        mn = np.zeros((cao, rong), np.uint8)
        cv2.drawContours(mn, [c], -1, 255, -1)
        if giay_trang[mn > 0].mean() < 0.6:
            continue
        mn = np.zeros(xam.shape, np.uint8)
        cv2.fillPoly(mn, [np.round(to).astype(np.int32)], 255)
        if _dem_ky_tu_trong_mat_na(xam, mn) >= 20:
            ra.append(to)
    return ra


def _them_to_sot(anh_bgr: np.ndarray, ds: list) -> list:
    """Mảng giấy trắng có chữ còn sót mà có dạng một tờ (hoặc phần ló ra của một tờ): thêm thành tờ."""
    if not ds:
        return ds
    cao, rong = anh_bgr.shape[:2]
    tren = np.zeros((cao, rong), np.uint8)
    for t in ds:
        cv2.fillConvexPoly(tren, np.round(np.asarray(t.bon_goc)).astype(np.int32), 255)
    them = []
    for c in giay_trang_con_sot(anh_bgr, [t.bon_goc for t in ds]):
        q = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float64)
        xap = cv2.approxPolyDP(cv2.convexHull(c), 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2)
        if len(xap) == 4 and cv2.contourArea(xap) > 0.9 * cv2.contourArea(cv2.convexHull(c)) \
                and all(68 <= g <= 112 for g in tinh_4_goc_noi(sap_xep_4_goc(xap))):  # góc nhọn: mép tờ trên cắt ngang
            q = xap.astype(np.float64)
        q = np.asarray(sap_xep_4_goc(q), np.float64)
        m = np.zeros((cao, rong), np.uint8)
        cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 255)
        thay = cv2.bitwise_and(m, cv2.bitwise_not(tren))
        mc = np.zeros((cao, rong), np.uint8)
        cv2.fillPoly(mc, [np.round(c).astype(np.int32)], 255)
        if cv2.countNonZero(mc) < 0.8 * cv2.countNonZero(thay) or cv2.countNonZero(thay) < 0.35 * cv2.countNonZero(m):
            continue
        canh = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
        if min(canh) < 0.12 * min(cao, rong):
            continue
        cham = cv2.countNonZero(cv2.bitwise_and(cv2.dilate(mc, np.ones((31, 31), np.uint8)), tren)) > 0.02 * cv2.countNonZero(mc)
        bao, _ = cv2.findContours(thay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        vung = cv2.approxPolyDP(max(bao, key=cv2.contourArea), 0.003 * max(cao, rong), True).reshape(-1, 2).astype(float).tolist()
        them.append(TaiLieuPhatHien(
            bon_goc=[[round(float(x), 2), round(float(y), 2)] for x, y in q],
            ti_le_dien_tich=round(_dien_tich_trong_anh(q, rong, cao) / (rong * cao), 4), do_bam_canh=0.8, do_phu_giay=1.0,
            do_tin_cay=0.8, cham_vien_anh=bool(((q < 3) | (q > [rong - 4, cao - 4])).any()), chong_tai_lieu_khac=bool(cham),
            bi_che=bool(cham), vung_thay=vung if cham else None))
        cv2.fillConvexPoly(tren, np.round(q).astype(np.int32), 255)
    if not them:
        return ds
    return sorted(ds + them, key=lambda t: (round(float(np.mean([p[1] for p in t.bon_goc])) / (0.25 * cao)),
                                            float(np.mean([p[0] for p in t.bon_goc]))))


def _bo_vat_in_mau(anh_bgr: np.ndarray, ds: list) -> list:
    """Bìa vở, hộp in màu nằm cạnh tờ giấy trắng: phần giấy trắng trong khung ít hơn hẳn thì không phải tài liệu.
    Mảnh chỉ ló ra rất ít bên cạnh tờ khác cũng bỏ."""
    if len(ds) < 2:
        return ds
    he = 900 / max(anh_bgr.shape[:2])
    nho = cv2.resize(anh_bgr, None, fx=he, fy=he, interpolation=cv2.INTER_AREA if he < 1 else cv2.INTER_CUBIC)
    giay = _ban_do_giay_trang(nho, lap_hinh=False)
    mat = [cv2.fillConvexPoly(np.zeros(giay.shape, np.uint8), np.round(np.asarray(t.bon_goc) * he).astype(np.int32), 1) for t in ds]
    phan = []
    for i, t in enumerate(ds):
        m = mat[i].copy()
        for j in range(len(ds)):
            if j != i and t.bi_che and not ds[j].bi_che:
                m[mat[j] > 0] = 0
        phan.append((float(giay[m > 0].mean()) if m.any() else 0.0, float(m.mean())))
    nhat = max(p for p, _ in phan)
    return [t for t, (p, s) in zip(ds, phan) if not (nhat >= 0.85 and p < 0.72) and s > 0.012] or ds


def phat_hien_nhieu_tai_lieu(anh_bgr: np.ndarray, *args, **kwargs) -> list[TaiLieuPhatHien]:
    """Tìm mọi tờ tài liệu trong ảnh (xem _phat_hien_nhieu_da_chuan_hoa), trên ảnh đã chuẩn hóa sáng và màu."""
    anh = chuan_hoa_sang_mau(anh_bgr)
    thang = _phat_hien_nhieu_da_chuan_hoa(anh, *args, **kwargs)
    diem = diem_khop_giay(anh, [t.bon_goc for t in thang])
    if diem["tong"] >= 3.3:
        return thang
    # chưa thật khớp: thử lại, cho mép giấy được cong/quăn, rồi lấy kết quả khớp mảng giấy trắng hơn
    cong = _phat_hien_nhieu_da_chuan_hoa(anh, *args, cong=True, **kwargs)
    if cong and (not thang or diem_khop_giay(anh, [t.bon_goc for t in cong])["tong"] > diem["tong"] + 0.02):
        return cong
    return thang


def diem_khop_giay(anh_da_chuan_hoa: np.ndarray, cac_khung: Sequence) -> dict[str, float]:
    """Các khung khớp với giấy trắng trong ảnh tới đâu (mọi số 0..1, riêng tong = 2*trong + 0,5*phu + mep):

    trong: phần diện tích trong khung là giấy trắng; phu: phần giấy trắng của ảnh được khung bao;
    mep: phần cạnh khung (không bị tờ khác đè) nằm đúng trên mép giấy; mep_kem: cạnh kém nhất.
    """
    if not len(cac_khung):
        return {"trong": 0.0, "phu": 0.0, "mep": 0.0, "mep_kem": 0.0, "tong": 0.0}
    he = 900 / max(anh_da_chuan_hoa.shape[:2])
    nho = cv2.resize(anh_da_chuan_hoa, None, fx=he, fy=he, interpolation=cv2.INTER_AREA if he < 1 else cv2.INTER_CUBIC)
    cao, rong = nho.shape[:2]
    giay = _ban_do_giay_trang(nho) > 0.55
    lab, lech = _dac_trung_mep(nho)
    khung = [np.asarray(q, np.float64) * he for q in cac_khung]
    mat = [cv2.fillConvexPoly(np.zeros((cao, rong), np.uint8), np.round(q).astype(np.int32), 1) for q in khung]
    dem = np.sum(mat, axis=0)
    trong_khung = dem > 0
    chung = float((giay & trong_khung).sum())
    cac, kem = [], 1.0
    for q, m in zip(khung, mat):
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            n = np.array([-(b - a)[1], (b - a)[0]]) / max(1e-6, np.linalg.norm(b - a))
            n = -n if n @ (q.mean(0) - a) < 0 else n
            d = a + (b - a) * np.linspace(0.02, 0.98, max(12, int(np.linalg.norm(b - a) / 6)))[:, None]
            d = d[((d > 7) & (d < [rong - 8, cao - 8])).all(1)]
            if len(d):
                p = d.astype(int)
                d = d[(dem - m)[p[:, 1], p[:, 0]] == 0]
            if not len(d):
                continue
            bc = np.maximum(_bang_chung_mep(d, n, lab, lech), 0.9 * np.maximum(
                _bang_chung_mep(d - n * 3, n, lab, lech), _bang_chung_mep(d + n * 3, n, lab, lech)))
            cac.append(bc)
            if len(bc) >= 10:
                kem = min(kem, float(bc.mean()))
    ra = {"trong": chung / max(1.0, float(trong_khung.sum())), "phu": chung / max(1.0, float(giay.sum())),
          "mep": float(np.concatenate(cac).mean()) if cac else 0.0, "mep_kem": kem}
    ra["tong"] = 2 * ra["trong"] + 0.5 * ra["phu"] + ra["mep"]
    return ra


def _phat_hien_nhieu_da_chuan_hoa(anh_bgr: np.ndarray, *args, cong: bool = False, **kwargs) -> list[TaiLieuPhatHien]:
    """Tìm mọi tờ tài liệu trong ảnh (xem _phat_hien_nhieu_tai_lieu_co_ban); bỏ viền một màu của ảnh chụp màn hình."""
    khung = _khung_bo_vien_don_sac(anh_bgr)
    x0, y0, x1, y1 = khung or (0, 0, anh_bgr.shape[1], anh_bgr.shape[0])
    da_tinh: dict = {}
    ds = _to_theo_mep(anh_bgr[y0:y1, x0:x1], da_tinh=da_tinh, cong=cong)
    if ds:
        ds = _sua_canh_khuat(anh_bgr[y0:y1, x0:x1], ds)
        ds = _bo_vat_in_mau(anh_bgr[y0:y1, x0:x1], _them_to_sot(anh_bgr[y0:y1, x0:x1], ds))
        for t in ds:
            t.bon_goc = [[float(x) + x0, float(y) + y0] for x, y in t.bon_goc]
            t.vung_thay = [[float(x) + x0, float(y) + y0] for x, y in t.vung_thay] if t.vung_thay else None
        return ds
    if cong:  # bộ dò dự phòng không phụ thuộc cách này, đã chạy ở lượt trước
        return []
    # không tờ nào đủ bốn cạnh kiểm được (giấy cong, nhàu, mép quá mờ): bộ dò theo mảng sáng, chỉ giữ khung có mép thật
    ds = _phat_hien_nhieu_theo_mang(anh_bgr, khung, *args, **kwargs)
    if ds and all(t.bi_che or _khung_co_mep(anh_bgr, t.bon_goc) for t in ds):
        return ds
    return _to_theo_mep(anh_bgr, 0.8, da_tinh) if khung is None else []


def _phat_hien_nhieu_theo_mang(anh_bgr: np.ndarray, khung, *args, **kwargs) -> list[TaiLieuPhatHien]:
    """Bộ dò dự phòng: tìm tờ từ mặt nạ vùng giấy sáng."""
    if khung is None:
        ds = _phat_hien_nhieu_tai_lieu_co_ban(anh_bgr, *args, **kwargs)
        # một khung duy nhất mà ngoài khung vẫn là giấy có chữ: khung lọt vào giữa trang (trang phủ kín ảnh).
        # Trả rỗng để app dùng bộ dò một tài liệu (bộ đó lấy cả khung ảnh trong trường hợp này).
        if len(ds) == 1 and _ngoai_khung_van_la_trang_giay(anh_bgr, ds[0].bon_goc):
            return []
        ds = _ghep_manh_cua_mot_trang(anh_bgr, _bo_neu_toan_khung_trong(anh_bgr, ds))
        if not ds and phat_hien_4_goc(anh_bgr).phuong_phap == "toan_bo_anh":
            return _tach_hai_to_dinh_nhau(anh_bgr)  # cả hai bộ dò đều bó tay
        return _sua_canh_khuat(anh_bgr, _cat_dai_vai_co_van(anh_bgr, ds))
    x0, y0, x1, y1 = khung
    ds = _bo_neu_toan_khung_trong(anh_bgr[y0:y1, x0:x1],
                                  _phat_hien_nhieu_tai_lieu_co_ban(anh_bgr[y0:y1, x0:x1], *args, **kwargs))
    ds = _ghep_manh_cua_mot_trang(anh_bgr[y0:y1, x0:x1], ds)
    for t in ds:
        t.bon_goc = [[float(x) + x0, float(y) + y0] for x, y in t.bon_goc]
        if t.vung_thay:
            t.vung_thay = [[float(x) + x0, float(y) + y0] for x, y in t.vung_thay]
    return ds


def _phat_hien_nhieu_tai_lieu_co_ban(
    anh_bgr: np.ndarray,
    chieu_cao_muc_tieu: int = CHIEU_CAO_NHIEU_TL,
    ti_le_dien_tich_toi_thieu: float = TI_LE_DIEN_TICH_TL_NHO_NHAT,
    so_luong_toi_da: int = 8,
) -> list[TaiLieuPhatHien]:
    """Tìm mọi tài liệu (tờ giấy) trong ảnh. Trả [] nếu không chắc chắn tờ nào; khi đó dùng phat_hien_4_goc.

    Kết quả sắp theo thứ tự đọc (từng hàng từ trên xuống, trong hàng từ trái sang phải).
    """
    anh_nho, ti_le_x, ti_le_y = thu_nho_anh_de_tim_goc(anh_bgr, chieu_cao_muc_tieu)
    cao, rong = anh_nho.shape[:2]
    dien_tich = float(cao * rong)
    md = min(cao, rong)
    anh_xam = cv2.cvtColor(anh_nho, cv2.COLOR_BGR2GRAY)

    mat_na = _mat_na_giay(anh_nho)
    mat_na_rong = _mat_na_giay_ca_bong(anh_nho, mat_na)
    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    # gradient trên ảnh đã xóa chữ, để nét chữ không được tính là mép giấy
    da_xoa_chu = cv2.GaussianBlur(cv2.morphologyEx(anh_xam, cv2.MORPH_CLOSE, k5), (5, 5), 0).astype(np.float32)
    gan_goc = cv2.GaussianBlur(anh_xam, (3, 3), 0).astype(np.float32)
    # hai nguồn gradient: ảnh đã xóa chữ (mép giấy/nền) và ảnh gần gốc (khe tối mảnh giữa hai tờ sát nhau,
    # bị phép đóng xóa mất). Lấy nguồn mạnh hơn tại từng điểm.
    gx1, gy1 = cv2.Sobel(da_xoa_chu, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(da_xoa_chu, cv2.CV_32F, 0, 1, ksize=3)
    gx2, gy2 = cv2.Sobel(gan_goc, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gan_goc, cv2.CV_32F, 0, 1, ksize=3)
    grad = (gx1, gy1, gx2, gy2)
    duong = _gom_duong_thang(_doan_thang_dai(anh_xam, 0.08 * md), rong, cao)

    khung_bao: dict = {}  # id(mặt nạ) -> khung bao (x0, y0, x1, y1), chỉ để tăng tốc

    def _mot_luot(goc_lech_cap: float, cho_canh_yeu: bool, vung_chua: np.ndarray | None) -> None:
        """Một lượt tìm tờ nằm trên: ghép cặp đường, chấm điểm, chọn tham lam (thêm vào da_chon)."""
        # 1) cặp đường gần song song, cách nhau đủ xa
        cap = []
        for i in range(len(duong)):
            for j in range(i + 1, len(duong)):
                a, b = duong[i], duong[j]
                lech = abs(a[0] - b[0])
                cung_chieu = lech < np.pi / 2
                lech = min(lech, np.pi - lech)
                # cạnh là viền ảnh (tờ bị cắt ở mép ảnh) không phải mép thật, nên không cần song song với cạnh đối
                if lech > np.radians(max(goc_lech_cap, 30.0) if (cho_canh_yeu and (a[2] or b[2])) else goc_lech_cap):
                    continue
                if abs(a[1] - (b[1] if cung_chieu else -b[1])) < 0.12 * md:
                    continue
                cap.append((i, j, a[0]))
        # Nền nhiều vân thẳng (sàn gỗ ghép, vải sọc) sinh hàng nghìn cặp, số tứ giác tăng theo bình phương và có
        # ảnh chạy vài phút. Giữ các cặp dùng đường dài nhất (đường đã xếp theo độ dài giảm dần; viền ảnh luôn giữ).
        if len(cap) > SO_CAP_TOI_DA:
            def _hang(ch: int) -> int:
                return -1 if duong[ch][2] else ch
            cap.sort(key=lambda c: max(_hang(c[0]), _hang(c[1])))
            cap = cap[:SO_CAP_TOI_DA]

        # 2) ghép 2 cặp gần vuông góc thành tứ giác, lọc theo hình học và độ bám cạnh
        ung_vien = []
        bo_nho_giao: dict = {}
        bo_nho_canh: dict = {}

        def _gd(x: int, y: int):
            khoa = (x, y) if x < y else (y, x)
            if khoa not in bo_nho_giao:
                bo_nho_giao[khoa] = _giao_diem(duong[x], duong[y])
            return bo_nho_giao[khoa]

        for u in range(len(cap)):
            i, j, t1 = cap[u]
            for v in range(u + 1, len(cap)):
                k, l, t2 = cap[v]
                if len({i, j, k, l}) < 4:
                    continue
                lech = abs(t1 - t2)
                if min(lech, np.pi - lech) < np.radians(60):
                    continue
                diem = [_gd(i, k), _gd(k, j), _gd(j, l), _gd(l, i)]
                if any(p is None for p in diem):
                    continue
                tg = np.array(diem)
                # tờ bị cắt ở mép ảnh có góc nằm NGOÀI ảnh: cho phép tới 25% kích thước ảnh, giữ nguyên góc (không ép
                # vào trong ảnh, ép vào là sai hình tờ giấy). Phần chu vi nằm ngoài ảnh không được quá 35%.
                if (tg[:, 0] < -GIOI_HAN_NGOAI_ANH * rong).any() or (tg[:, 0] > (1 + GIOI_HAN_NGOAI_ANH) * rong).any() \
                        or (tg[:, 1] < -GIOI_HAN_NGOAI_ANH * cao).any() or (tg[:, 1] > (1 + GIOI_HAN_NGOAI_ANH) * cao).any():
                    continue
                tg = sap_xep_4_goc(tg).astype(np.float64)
                if not cv2.isContourConvex(tg.astype(np.float32).reshape(-1, 1, 2)):
                    continue
                if _ti_le_chu_vi_ngoai_anh(tg, rong, cao) > (0.12 if cho_canh_yeu else 0.35):
                    continue  # lượt 2 (dễ dãi) không nhận khung thò nhiều ra ngoài ảnh: dễ là khung ghép bừa
                if cho_canh_yeu and sum(dong[2] for dong in (duong[i], duong[j], duong[k], duong[l])) > 1:
                    continue  # lượt 2: không dùng viền ảnh làm cạnh (viền ảnh luôn "bám", dễ ghép khung bừa)
                if not all(55.0 <= g <= 125.0 for g in tinh_4_goc_noi(tg)):
                    continue
                diem_nguyen = np.round(tg).astype(np.int32)
                mn_tam, (x0, y0, x1, y1) = _mat_na_cat(diem_nguyen, rong, cao)
                n_tam = cv2.countNonZero(mn_tam) if mn_tam is not None else 0
                ti_le_dt = n_tam / dien_tich  # chỉ tính phần nằm trong ảnh
                if ti_le_dt < ti_le_dien_tich_toi_thieu:
                    continue
                if vung_chua is not None and cv2.countNonZero(
                        cv2.bitwise_and(mn_tam, vung_chua[y0:y1, x0:x1])) < 0.6 * n_tam:
                    continue  # lượt 2 chỉ tìm trong phần giấy chưa thuộc tờ nào
                bam, tung_canh, trong_min = _do_bam_canh_chi_tiet(tg, grad, mat_na_rong, rong, cao, dung_som=True,
                                                                  bo_nho=bo_nho_canh)
                if trong_min < NGUONG_TRONG_LA_GIAY:
                    continue
                sap = sorted(tung_canh)
                dat = bam >= NGUONG_BAM_CANH and sap[0] >= NGUONG_BAM_CANH_TUNG_CANH
                if not dat and cho_canh_yeu:
                    # tờ trên đè lên giấy trắng: một cạnh gần như không có độ chênh sáng; nhận nếu 3 cạnh kia rõ
                    dat = bam >= 0.65 and sap[1] >= 0.7 and sap[0] >= 0.15
                if not dat:
                    continue
                ung_vien.append((tg, ti_le_dt, bam, (duong[i], duong[k], duong[j], duong[l])))

        # 3) độ phủ giấy và điểm; độ phủ có trọng số lớn để không chọn tứ giác lấn ra ngoài tờ
        co_diem = []
        for tg, ti_le_dt, bam, bo_duong in ung_vien:
            diem_nguyen = np.round(tg).astype(np.int32)
            mn_cat, (x0, y0, x1, y1) = _mat_na_cat(diem_nguyen, rong, cao)
            n = max(1, cv2.countNonZero(mn_cat) if mn_cat is not None else 0)
            phu = (cv2.countNonZero(cv2.bitwise_and(mn_cat, mat_na[y0:y1, x0:x1])) if mn_cat is not None else 0) / n
            if phu < NGUONG_PHU_GIAY:
                continue
            mn = np.zeros((cao, rong), np.uint8)
            cv2.fillPoly(mn, [diem_nguyen], 255)
            khung_bao[id(mn)] = (x0, y0, x1, y1)
            if vung_chua is not None:
                # lượt 2 dễ dãi về hình học nên đòi hỏi chặt về chất liệu: gần như toàn giấy trắng, ít mảng màu
                if phu < 0.93 or float(np.mean(bao_hoa_tho[mn > 0] < NGUONG_BAO_HOA_GIAY)) < 0.85:
                    continue
            if _ti_le_loang_mau(mn) > NGUONG_LOANG_MAU:
                continue  # có sọc/mảng màu xen kẽ (bìa vở, mép tập giấy màu...), không phải một tờ giấy
            co_diem.append((bam ** 3 * phu ** 4 * np.sqrt(ti_le_dt), tg, ti_le_dt, bam, phu, mn, n, bo_duong))
        co_diem.sort(key=lambda x: -x[0])

        # 4) chọn tham lam, bỏ trùng / nằm gọn trong tờ đã chọn
        for muc in co_diem:
            _, tg, ti_le_dt, bam, phu, mn, n, _bo = muc
            bo = False
            for cu in da_chon:
                a0, b0, a1, b1 = khung_bao.get(id(mn), (0, 0, rong, cao))
                c0, d0, c1, d1 = khung_bao.get(id(cu[5]), (0, 0, rong, cao))
                gx0, gy0, gx1_, gy1_ = max(a0, c0), max(b0, d0), min(a1, c1), min(b1, d1)
                giao = 0 if gx1_ <= gx0 or gy1_ <= gy0 else cv2.countNonZero(
                    cv2.bitwise_and(mn[gy0:gy1_, gx0:gx1_], cu[5][gy0:gy1_, gx0:gx1_]))
                if giao / n > 0.6 or giao / cu[6] > 0.8:
                    bo = True
                    break
            if not bo:
                da_chon.append(muc)
                if len(da_chon) >= so_luong_toi_da:
                    break


    bao_hoa_tho = cv2.cvtColor(cv2.medianBlur(anh_nho, 3), cv2.COLOR_BGR2HSV)[:, :, 1]
    # Loang màu cục bộ: sắc độ (a, b trong Lab) lệch khỏi sắc độ trung bình của vùng lân cận. Ánh đèn ám màu
    # thay đổi từ từ nên không tính; sọc hồng/xanh của bìa vở, mép tập giấy màu thì tính. Bỏ qua nét mực.
    _lab = cv2.cvtColor(cv2.medianBlur(anh_nho, 5), cv2.COLOR_BGR2LAB).astype(np.float32)
    _a, _b = _lab[:, :, 1] - 128.0, _lab[:, :, 2] - 128.0
    _khong_muc = (_lab[:, :, 0] >= 0.6 * float(np.percentile(_lab[:, :, 0][mat_na > 0], 90)) if mat_na.any()
                  else _lab[:, :, 0] >= 100).astype(np.float32)
    _sg = max(10.0, 0.037 * md)
    _w = cv2.GaussianBlur(_khong_muc, (0, 0), _sg) + 1e-3
    _a0 = cv2.GaussianBlur(_a * _khong_muc, (0, 0), _sg) / _w
    _b0 = cv2.GaussianBlur(_b * _khong_muc, (0, 0), _sg) / _w
    loang_mau = ((np.hypot(_a - _a0, _b - _b0) > 5) & (_khong_muc > 0)).astype(np.uint8)
    khong_muc_u8 = _khong_muc.astype(np.uint8)

    def _ti_le_loang_mau(mn: np.ndarray) -> float:
        trong = cv2.erode(mn, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
        # chỉ xét vành ngoài của khung: trang có hình màu vẫn có lề trắng, còn bìa vở / bao bì thì màu ra tới mép
        be = max(9, int(0.07 * np.sqrt(max(1, cv2.countNonZero(mn))))) | 1
        loi = cv2.erode(trong, np.ones((be, be), np.uint8), iterations=2, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        trong = cv2.subtract(trong, loi)
        n_giay = cv2.countNonZero(cv2.bitwise_and(khong_muc_u8, trong))
        return cv2.countNonZero(cv2.bitwise_and(loang_mau, trong)) / max(1, n_giay)

    da_chon: list[tuple] = []
    _mot_luot(12.0, False, None)

    bi_che_ds: list[tuple] = []

    def _lop_duoi() -> None:
        """Dựng khung các tờ bị đè từ phần giấy còn lại sát cạnh các tờ đã có (thêm vào bi_che_ds)."""
        # 5) tờ bị đè: phần giấy còn lại sau khi trừ các tờ đã chọn
        if da_chon:
            tren_cung = np.zeros((cao, rong), np.uint8)
            for muc in da_chon:
                tren_cung |= muc[5]
            for muc in bi_che_ds:  # tờ bị đè đã dựng ở lần trước cũng tính là đã giải thích
                tren_cung |= muc[3]
            con_lai = cv2.bitwise_and(mat_na, cv2.bitwise_not(cv2.dilate(tren_cung, k5, iterations=2)))
            con_lai = cv2.morphologyEx(con_lai, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
            so_tp, nhan, thong_ke, _ = cv2.connectedComponentsWithStats(con_lai, connectivity=8)
            ke_ben = cv2.dilate(tren_cung, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 31)))
            # độ bão hòa từng điểm (chưa làm mờ mạnh): giấy in gần như trắng đều, bìa vở / bao bì có mảng màu
            bao_hoa = cv2.cvtColor(cv2.medianBlur(anh_nho, 3), cv2.COLOR_BGR2HSV)[:, :, 1]
            # độ sáng đã xóa chữ: để tách mặt giấy khỏi nền bàn xám nhạt (vân đá) còn dính vào vùng
            do_sang_nen = cv2.morphologyEx(cv2.cvtColor(anh_nho, cv2.COLOR_BGR2HSV)[:, :, 2], cv2.MORPH_CLOSE,
                                           cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
            for i in np.argsort(-thong_ke[1:, cv2.CC_STAT_AREA]) + 1:
                if thong_ke[i, cv2.CC_STAT_AREA] < TI_LE_DIEN_TICH_BI_CHE_NHO_NHAT * dien_tich:
                    break
                vung = (nhan == i).astype(np.uint8) * 255
                if cv2.countNonZero(cv2.bitwise_and(vung, ke_ben)) == 0:
                    continue  # không nằm cạnh tờ nào: không phải tờ bị đè
                # (giấy nằm trong bóng bị ám màu nhẹ: chấp nhận nếu gần như toàn bộ dưới mức 60)
                if float(np.mean(bao_hoa[vung > 0] < NGUONG_BAO_HOA_GIAY)) < 0.85 \
                        and float(np.mean(bao_hoa[vung > 0] < 60)) < 0.92:
                    continue  # nhiều mảng màu: bìa vở, bao bì... không phải tờ giấy
                # chỉ giữ điểm sáng gần bằng mặt giấy, rồi lấy khối lớn nhất (bỏ mảnh nền bàn xám nhạt dính vào)
                # so với độ sáng giấy CỤC BỘ (trung bình có trọng số trong vùng lân cận) chứ không một ngưỡng chung:
                # giấy bị bóng/đèn tối dần vẫn được giữ, mảng đá xám tối hẳn so với giấy ngay cạnh thì bị bỏ
                sigma = max(8.0, 0.05 * md)
                trong_so = cv2.GaussianBlur((vung > 0).astype(np.float32), (0, 0), sigma)
                sang_cuc_bo = cv2.GaussianBlur(do_sang_nen.astype(np.float32) * (vung > 0), (0, 0), sigma) / np.maximum(trong_so, 1e-3)
                vung = cv2.bitwise_and(vung, ((do_sang_nen >= 0.85 * sang_cuc_bo) * 255).astype(np.uint8))
                vung = cv2.morphologyEx(vung, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
                so_k, nhan_k, tk_k, _ = cv2.connectedComponentsWithStats(vung, connectivity=8)
                if so_k < 2:
                    continue
                vung = ((nhan_k == 1 + int(np.argmax(tk_k[1:, cv2.CC_STAT_AREA]))) * 255).astype(np.uint8)
                if cv2.countNonZero(vung) < TI_LE_DIEN_TICH_BI_CHE_NHO_NHAT * dien_tich:
                    continue
                kq = _hoan_thien_to_bi_che(vung, duong, grad, mat_na, tren_cung, rong, cao)
                if kq is None:
                    continue
                tg, da_giac, bam = kq
                mn = np.zeros((cao, rong), np.uint8)
                cv2.fillPoly(mn, [np.round(tg).astype(np.int32)], 255)
                # tránh trùng tờ đã chọn (vd. phần còn lại chỉ là mép của chính tờ đó)
                # (so bằng IoU: tờ bị đè có thể nằm phần lớn dưới tờ trên, phần giao lớn là bình thường)
                def _iou(x, y):
                    return cv2.countNonZero(cv2.bitwise_and(x, y)) / max(1, cv2.countNonZero(cv2.bitwise_or(x, y)))
                if any(_iou(mn, c[5]) > 0.6 for c in da_chon) or any(_iou(mn, c[3]) > 0.6 for c in bi_che_ds):
                    continue
                # phần nhìn thấy = khung tờ trừ đi các tờ đè lên nó (chính xác hơn mặt nạ màu giấy: chỗ giấy bị bóng
                # tối vẫn là phần nhìn thấy, không bị tô trắng oan)
                nhin_thay = cv2.bitwise_and(mn, cv2.bitwise_not(cv2.dilate(tren_cung, k5)))
                cac_bao_nt, _ = cv2.findContours(nhin_thay, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cac_bao_nt:
                    da_giac = cv2.approxPolyDP(max(cac_bao_nt, key=cv2.contourArea), 1.5, True).reshape(-1, 2).astype(np.float64)
                if _ti_le_loang_mau(nhin_thay) > NGUONG_LOANG_MAU:
                    continue
                bi_che_ds.append((tg, cv2.contourArea(tg.astype(np.float32)) / dien_tich, bam, mn, da_giac))
                tren_cung |= mn
                if len(da_chon) + len(bi_che_ds) >= so_luong_toi_da:
                    break


    _lop_duoi()

    # 5b) lượt 2, khi lượt 1 không ra tờ nào mà ảnh vẫn có một vùng giấy lớn: chịu phối cảnh mạnh
    #     (mép đối lệch tới 28 độ) và một cạnh yếu (tờ trên đè lên giấy trắng). Ảnh đã giải thích hết thì bỏ qua.
    # Chỉ khi lượt 1 không tìm được tờ nào (thường do chụp nghiêng mạnh): nếu đã có tờ thì phần còn lại đã được
    # bước "tờ bị đè" xử lý, chạy thêm lượt dễ dãi này chỉ sinh khung giả trên các chồng giấy rối.
    if True:
        da_phu = np.zeros((cao, rong), np.uint8)
        for muc in da_chon:
            da_phu |= muc[5]
        for muc in bi_che_ds:
            da_phu |= muc[3]
        vung_chua = cv2.bitwise_and(mat_na, cv2.bitwise_not(cv2.dilate(da_phu, k5, iterations=3)))
        vung_chua = cv2.morphologyEx(vung_chua, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))
        # Chạy khi lượt 1 không ra tờ nào, HOẶC phần giấy chưa thuộc tờ nào còn lớn và có nhiều chữ (một tờ có chữ bị
        # bỏ sót, thường vì chụp xiên làm hai mép đối lệch nhau quá 12 độ).
        if cv2.countNonZero(vung_chua) >= 0.10 * dien_tich and (
                not da_chon or _dem_ky_tu_trong_mat_na(anh_xam, vung_chua) >= NGUONG_KHUNG_NHIEU_CHU):
            so_truoc = len(da_chon)
            _mot_luot(GOC_LECH_CAP_DOI_DIEN, True, vung_chua)
            if len(da_chon) > so_truoc:
                _lop_duoi()

    # 6) thay cạnh viền ảnh cho các tờ nằm trên, rồi ghép lại những tờ bị cắt đôi oan
    tat_ca_mn = [m[5] for m in da_chon] + [b[3] for b in bi_che_ds]
    tg_tren: list[np.ndarray] = []
    for idx, muc in enumerate(da_chon):
        to_khac = np.zeros((cao, rong), np.uint8)
        for jdx, khac in enumerate(tat_ca_mn):
            if jdx != idx:
                to_khac |= khac
        moi = _thay_canh_vien_anh(muc[1], muc[7], muc[5], mat_na, grad, to_khac)
        # cạnh thay thế phải còn giấy ở phía trong; không thì khung mới lệch khỏi tờ, giữ khung cũ
        if moi is not muc[1] and _do_bam_canh_chi_tiet(moi, grad, mat_na, rong, cao)[2] < NGUONG_TRONG_LA_GIAY:
            moi = muc[1]
        tg_tren.append(moi)
    _xep_lop_to_chong(da_chon, tg_tren, bi_che_ds, grad, k5, md, dien_tich)
    _ghep_to_bi_cat_doi(da_chon, tg_tren, bi_che_ds, da_xoa_chu, gx1, gy1, gx2, gy2, k5, md, dien_tich)
    _ghep_dai_cung_trang(da_chon, tg_tren, bi_che_ds, anh_xam, md, dien_tich)

    tat_ca_mn = [m[5] for m in da_chon] + [b[3] for b in bi_che_ds]

    def _chong(mn: np.ndarray, idx: int) -> bool:
        n_mn = max(1, cv2.countNonZero(mn))
        return any(
            cv2.countNonZero(cv2.bitwise_and(mn, khac)) > 0.05 * min(n_mn, cv2.countNonZero(khac))
            for j, khac in enumerate(tat_ca_mn) if j != idx
        )

    ket_qua: list[TaiLieuPhatHien] = []
    for j, (tg, ti_le_dt, bam, mn, da_giac, *thuc_bi_che) in enumerate(bi_che_ds):
        bi_che_that = thuc_bi_che[0] if thuc_bi_che else True
        goc = tg.copy()
        goc[:, 0] *= ti_le_x
        goc[:, 1] *= ti_le_y
        vung_goc = da_giac.copy()
        vung_goc[:, 0] *= ti_le_x
        vung_goc[:, 1] *= ti_le_y
        cham_vien = bool(((da_giac[:, 0] <= 3) | (da_giac[:, 1] <= 3) | (da_giac[:, 0] >= rong - 4)
                          | (da_giac[:, 1] >= cao - 4)).any())
        ket_qua.append(TaiLieuPhatHien(
            bon_goc=[[round(float(x), 2), round(float(y), 2)] for x, y in goc],
            ti_le_dien_tich=round(float(ti_le_dt), 4),
            do_bam_canh=round(float(bam), 3),
            do_phu_giay=1.0,
            do_tin_cay=round(float(np.clip(0.45 + 0.3 * bam, 0.0, 0.75)), 3),
            cham_vien_anh=cham_vien,
            chong_tai_lieu_khac=_chong(mn, len(da_chon) + j),
            bi_che=bi_che_that,
            vung_thay=[[round(float(x), 2), round(float(y), 2)] for x, y in vung_goc] if bi_che_that else None,
        ))

    for idx, (_, _, ti_le_dt, bam, phu, mn, n, bo_duong) in enumerate(da_chon):
        tg = tg_tren[idx]
        chong = _chong(mn, idx)
        cham_vien = bool(((tg[:, 0] <= 3) | (tg[:, 1] <= 3) | (tg[:, 0] >= rong - 4) | (tg[:, 1] >= cao - 4)).any())
        goc = tg.copy()
        goc[:, 0] *= ti_le_x
        goc[:, 1] *= ti_le_y
        ket_qua.append(TaiLieuPhatHien(
            bon_goc=[[round(float(x), 2), round(float(y), 2)] for x, y in goc],
            ti_le_dien_tich=round(float(ti_le_dt), 4),
            do_bam_canh=round(float(bam), 3),
            do_phu_giay=round(float(phu), 3),
            do_tin_cay=round(float(np.clip(bam * phu - (0.1 if cham_vien else 0.0), 0.0, 0.99)), 3),
            cham_vien_anh=cham_vien,
            chong_tai_lieu_khac=chong,
        ))

    # Khung gần như không có chữ (mảng sàn, sọc vải, chuột, bóng...) bị bỏ khi trong ảnh đã có tờ nhiều chữ:
    # tờ tài liệu thật thì có chữ. Ảnh chỉ toàn khung trắng (giấy trắng) thì giữ nguyên.
    # Thêm: khung phụ ít chữ mà bề mặt lổn nhổn (vân vải, bàn phím, sàn) hoặc màu khác hẳn tờ chính cũng bị bỏ.
    if len(ket_qua) >= 2:
        so_chu = [_dem_ky_tu_trong_khung(anh_bgr, t.bon_goc) for t in ket_qua]
        if max(so_chu) >= NGUONG_KHUNG_NHIEU_CHU:
            chinh = int(np.argmax(so_chu))
            be_mat = [_be_mat_khung(anh_bgr, t.bon_goc) for t in ket_qua]
            giu = []
            for i, (t, n) in enumerate(zip(ket_qua, so_chu)):
                if i != chinh:
                    phang, bao_hoa = be_mat[i]
                    if n < NGUONG_KHUNG_IT_CHU or (phang < 0.45 and n < 100) \
                            or (bao_hoa - be_mat[chinh][1] >= 30 and n < 40):
                        continue
                giu.append(t)
            ket_qua = giu

    # thứ tự đọc: chia hàng theo tâm, trong hàng xét từ trái sang phải
    chieu_cao_goc = anh_bgr.shape[0]
    ket_qua.sort(key=lambda t: (int(np.mean([p[1] for p in t.bon_goc]) // (chieu_cao_goc / 3)),
                                np.mean([p[0] for p in t.bon_goc])))
    return ket_qua