"""Module phát hiện 4 góc tài liệu và nắn phẳng phối cảnh.

Quy trình xử lý ảnh 5 bước:
1. Resize ảnh về chiều cao khoảng 700px, lưu tỉ lệ để quy tọa độ về ảnh gốc.
2. Chuyển xám, Gaussian Blur, Canny Edge, Morphological Close.
3. Tìm contour lớn nhất, dùng approxPolyDP ra tứ giác và sắp xếp 4 góc.
4. Kiểm tra độ tin cậy (diện tích > 20-30% ảnh, góc 60°-120°). Nếu không đạt thì
   fallback dùng deskew bằng minAreaRect hoặc trả về 4 góc của ảnh gốc.
5. Nắn phẳng phối cảnh bằng getPerspectiveTransform và warpPerspective.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps


CHIEU_CAO_CHUAN = 700
TI_LE_DIEN_TICH_TOI_THIEU = 0.25
GOC_NOI_NHO_NHAT = 60.0
GOC_NOI_LON_NHAT = 120.0


@dataclass
class KetQuaPhatHien:
    """Kết quả phát hiện 4 góc tài liệu theo hệ tọa độ ảnh gốc."""

    bon_goc: list[list[float]]
    kich_thuoc_goc: dict[str, int]
    ti_le_quy_doi: dict[str, float]
    phuong_phap: str  # "tu_giac" | "min_area_rect" | "toan_bo_anh"
    do_tin_cay: float
    ti_le_dien_tich: float
    cac_goc_noi: list[float]
    goc_nghieng_deskew: float | None = None
    thong_bao: str = ""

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
) -> list[list[float]]:
    """Quy tọa độ từ ảnh resize về ảnh gốc và kẹp trong phạm vi ảnh gốc."""
    diem_goc = diem_resize.astype(np.float64).copy()
    diem_goc[:, 0] = np.clip(diem_goc[:, 0] * ti_le_x, 0.0, float(chieu_rong_goc - 1))
    diem_goc[:, 1] = np.clip(diem_goc[:, 1] * ti_le_y, 0.0, float(chieu_cao_goc - 1))
    return [[round(float(x), 2), round(float(y), 2)] for x, y in diem_goc]


def _lay_4_goc_toan_anh(chieu_rong_goc: int, chieu_cao_goc: int) -> list[list[float]]:
    """Trả về 4 góc của toàn bộ ảnh gốc theo thứ tự [Trên-Trái, Trên-Phải, Dưới-Phải, Dưới-Trái]."""
    return [
        [0.0, 0.0],
        [float(chieu_rong_goc - 1), 0.0],
        [float(chieu_rong_goc - 1), float(chieu_cao_goc - 1)],
        [0.0, float(chieu_cao_goc - 1)],
    ]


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
) -> KetQuaPhatHien:
    """Chạy trọn bộ pipeline phát hiện 4 góc tài liệu (Bước 1 -> Bước 4)."""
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
        )

    cau_hinh_canny: list[tuple[int | None, int | None]] = [(nguong_canny_duoi, nguong_canny_tren)]
    if nguong_canny_duoi is None and nguong_canny_tren is None:
        cau_hinh_canny.extend([(50, 150), (30, 100)])

    duong_bao_tot_nhat: np.ndarray | None = None
    dien_tich_tot_nhat = 0.0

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
            bon_goc_anh_goc = _quy_doi_va_kep_bien(tu_giac, ti_le_x, ti_le_y, chieu_rong_goc, chieu_cao_goc)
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
            )

    # Fallback 1: Dùng deskew bằng minAreaRect trên contour lớn nhất
    if duong_bao_tot_nhat is not None and dien_tich_tot_nhat >= dien_tich_resize * ti_le_dien_tich_toi_thieu:
        hinh_chu_nhat_min = cv2.minAreaRect(duong_bao_tot_nhat)
        bon_diem_hop = cv2.boxPoints(hinh_chu_nhat_min)
        bon_diem_hop[:, 0] = np.clip(bon_diem_hop[:, 0], 0.0, float(chieu_rong_resize - 1))
        bon_diem_hop[:, 1] = np.clip(bon_diem_hop[:, 1], 0.0, float(chieu_cao_resize - 1))
        hop_da_sap_xep = sap_xep_4_goc(bon_diem_hop)
        da_giac_hop = hop_da_sap_xep.reshape(-1, 1, 2)
        dien_tich_hop = float(cv2.contourArea(da_giac_hop))
        ti_le_dien_tich_hop = dien_tich_hop / dien_tich_resize

        if cv2.isContourConvex(da_giac_hop) and ti_le_dien_tich_hop >= ti_le_dien_tich_toi_thieu:
            bon_goc_anh_goc = _quy_doi_va_kep_bien(
                hop_da_sap_xep, ti_le_x, ti_le_y, chieu_rong_goc, chieu_cao_goc
            )
            goc_nghieng = _chuan_hoa_goc_deskew(hinh_chu_nhat_min)
            return _dong_goi_ket_qua(
                bon_goc=bon_goc_anh_goc,
                phuong_phap="min_area_rect",
                do_tin_cay=0.55,
                ti_le_dien_tich=ti_le_dien_tich_hop,
                cac_goc_noi=tinh_4_goc_noi(hop_da_sap_xep),
                goc_nghieng_deskew=goc_nghieng,
                thong_bao=f"Không tìm thấy tứ giác chuẩn; đã dùng minAreaRect (góc nghiêng {goc_nghieng}°).",
            )

    # Fallback 2: Trả về 4 góc toàn bộ ảnh
    return _dong_goi_ket_qua(
        bon_goc=_lay_4_goc_toan_anh(chieu_rong_goc, chieu_cao_goc),
        phuong_phap="toan_bo_anh",
        do_tin_cay=0.2,
        ti_le_dien_tich=1.0,
        cac_goc_noi=[90.0, 90.0, 90.0, 90.0],
        goc_nghieng_deskew=0.0,
        thong_bao="Không phát hiện được biên tài liệu rõ ràng; trả về 4 góc toàn bộ ảnh.",
    )


def nan_phoi_canh(
    anh_bgr: np.ndarray,
    bon_goc: Iterable[Sequence[float]],
    tu_dong_sap_xep: bool = True,
) -> np.ndarray:
    """Bước 5: Nắn phẳng phối cảnh bằng getPerspectiveTransform và warpPerspective."""
    if anh_bgr is None or anh_bgr.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")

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

    chieu_cao, chieu_rong = anh_bgr.shape[:2]
    mang_diem[:, 0] = np.clip(mang_diem[:, 0], 0.0, float(chieu_rong - 1))
    mang_diem[:, 1] = np.clip(mang_diem[:, 1], 0.0, float(chieu_cao - 1))

    tu_giac_nguon = sap_xep_4_goc(mang_diem) if tu_dong_sap_xep else mang_diem
    da_giac_kiem_tra = tu_giac_nguon.reshape(-1, 1, 2)
    if not cv2.isContourConvex(da_giac_kiem_tra) or cv2.contourArea(da_giac_kiem_tra) < 16.0:
        raise ValueError("4 điểm góc không tạo thành tứ giác lồi hợp lệ.")

    tren_trai, tren_phai, duoi_phai, duoi_trai = tu_giac_nguon
    chieu_rong_duoi = float(np.linalg.norm(duoi_phai - duoi_trai))
    chieu_rong_tren = float(np.linalg.norm(tren_phai - tren_trai))
    chieu_rong_moi = max(int(round(max(chieu_rong_duoi, chieu_rong_tren))) + 1, 2)

    chieu_cao_phai = float(np.linalg.norm(duoi_phai - tren_phai))
    chieu_cao_trai = float(np.linalg.norm(duoi_trai - tren_trai))
    chieu_cao_moi = max(int(round(max(chieu_cao_phai, chieu_cao_trai))) + 1, 2)

    tu_giac_dich = np.array(
        [
            [0.0, 0.0],
            [float(chieu_rong_moi - 1), 0.0],
            [float(chieu_rong_moi - 1), float(chieu_cao_moi - 1)],
            [0.0, float(chieu_cao_moi - 1)],
        ],
        dtype=np.float32,
    )

    ma_tran_bien_doi = cv2.getPerspectiveTransform(tu_giac_nguon, tu_giac_dich)
    anh_da_nan = cv2.warpPerspective(
        anh_bgr,
        ma_tran_bien_doi,
        (chieu_rong_moi, chieu_cao_moi),
        flags=cv2.INTER_CUBIC,
    )
    return anh_da_nan
