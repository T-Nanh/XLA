"""Nắn thẳng dòng chữ sau khi đã nắn phối cảnh 4 góc (giấy cong, gợn, còn lệch nhẹ).

Nắn 4 góc chỉ đúng khi tờ giấy phẳng tuyệt đối. Giấy thật thường cong võng, nên dòng chữ còn lượn.
Cách làm (không cần học máy):
1. Tìm các dòng chữ: nhị phân thích nghi, nối chữ theo chiều ngang thành từng dải dòng.
2. Lấy đường giữa của mỗi dòng (trung vị tọa độ y của nét chữ theo từng đoạn cột).
3. Khớp MỘT mặt cong mượt cho cả trang: y_nguồn = v + P(x, v), với v là hàng ở ảnh kết quả và P là đa thức
   bậc thấp (bậc 1..3 theo x, 0..2 theo v; P = 0 ở cột giữa). Mỗi dòng chữ có một v riêng (ẩn), giải xen kẽ.
   Một mặt chung cho cả trang nên bền với dòng ngắn, dòng lỗi, công thức.
4. remap: mỗi cột kéo lên/xuống theo P để các dòng nằm ngang (đồng thời sửa nghiêng nhẹ còn sót).

Không đủ dòng chữ (ảnh, bảng trống, trang gần như trắng) hoặc mặt cong khớp kém thì trả nguyên ảnh.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

RONG_PHAN_TICH = 1400        # px; phân tích dòng chữ trên ảnh thu nhỏ về bề rộng này
SO_DONG_TOI_THIEU = 6
BAC_X = (1, 2, 3)
BAC_V = (0, 1, 2)
NGUONG_LAT_180 = 0.25  # điểm tổng hợp (đã chuẩn hóa) phải âm hơn mức này mới lật 180 độ
DO_TOA_HUONG_TOI_DA = 6.0    # độ; dòng chữ một trang (kể cả giấy cong) lệch nhau ít hơn mức này
LECH_TOI_DA = 0.12           # độ kéo lớn nhất cho phép, theo tỉ lệ chiều cao ảnh


@dataclass
class KetQuaNanDong:
    anh: np.ndarray
    da_nan: bool
    so_dong: int
    lech_lon_nhat_px: float
    sai_so_px: float
    ly_do: str = ""
    goc_xoay_do: float = 0.0
    xoay_chieu: int = 0          # đã xoay 0/90/180/270 độ (theo chiều kim đồng hồ) để chữ đúng chiều đọc


def _goc_nghieng(cac_dong: list[np.ndarray]) -> float | None:
    """Độ nghiêng (độ) trung vị của các dòng chữ, có trọng số theo chiều dài dòng."""
    goc, trong_so = [], []
    for d in cac_dong:
        a, _ = np.polyfit(d[:, 0], d[:, 1], 1)
        goc.append(np.degrees(np.arctan(a)))
        trong_so.append(d[-1, 0] - d[0, 0])
    if not goc:
        return None
    thu_tu = np.argsort(goc)
    tich_luy = np.cumsum(np.asarray(trong_so)[thu_tu])
    return float(np.asarray(goc)[thu_tu][np.searchsorted(tich_luy, tich_luy[-1] / 2)])


def _do_toa_huong(cac_dong: list[np.ndarray]) -> float:
    """Độ tỏa hướng (độ) của các dòng chữ: khoảng giữa phân vị 20% và 80% góc nghiêng, có trọng số theo chiều dài."""
    if len(cac_dong) < 4:
        return 0.0
    goc, ts = [], []
    for d in cac_dong:
        a, _ = np.polyfit(d[:, 0], d[:, 1], 1)
        goc.append(np.degrees(np.arctan(a)))
        ts.append(d[-1, 0] - d[0, 0])
    thu_tu = np.argsort(goc)
    g = np.asarray(goc)[thu_tu]
    tl = np.cumsum(np.asarray(ts)[thu_tu])
    tl = tl / tl[-1]
    return float(g[np.searchsorted(tl, 0.8)] - g[np.searchsorted(tl, 0.2)])


def _xoay_mo_rong(anh: np.ndarray, goc_do: float) -> np.ndarray:
    """Xoay quanh tâm, mở rộng khung để không cắt mất góc, nền trắng."""
    cao, rong = anh.shape[:2]
    M = cv2.getRotationMatrix2D((rong / 2.0, cao / 2.0), goc_do, 1.0)
    c, s_ = abs(M[0, 0]), abs(M[0, 1])
    rong_moi, cao_moi = int(round(cao * s_ + rong * c)), int(round(cao * c + rong * s_))
    M[0, 2] += rong_moi / 2.0 - rong / 2.0
    M[1, 2] += cao_moi / 2.0 - cao / 2.0
    vien = 255 if anh.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(anh, M, (rong_moi, cao_moi), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=vien)


def _cac_dong_chu(xam: np.ndarray) -> tuple[list[np.ndarray], float]:
    """Trả danh sách điểm (x, y) theo đường giữa từng dòng chữ và chiều cao chữ ước lượng."""
    cao, rong = xam.shape
    nhi_phan = cv2.adaptiveThreshold(
        cv2.GaussianBlur(xam, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    so, nhan, tk, _ = cv2.connectedComponentsWithStats(nhi_phan, connectivity=8)
    if so < 20:
        return [], 0.0
    h = tk[1:, cv2.CC_STAT_HEIGHT]
    w = tk[1:, cv2.CC_STAT_WIDTH]
    dt = tk[1:, cv2.CC_STAT_AREA]
    hop_le = (h >= 4) & (h <= cao * 0.05) & (w <= rong * 0.2) & (dt >= 6)
    if hop_le.sum() < 20:
        return [], 0.0
    cao_chu = float(np.median(h[hop_le]))
    # bỏ khung, đường kẻ, ảnh lớn, chấm nhiễu: chỉ giữ thành phần cỡ chữ
    giu = np.zeros(so, bool)
    giu[1:] = hop_le & (h <= 3.0 * cao_chu)
    chu = (giu[nhan]).astype(np.uint8) * 255

    k_ngang = max(9, int(round(1.6 * cao_chu)))
    dai = cv2.morphologyEx(chu, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_ngang, 1)))
    dai = cv2.morphologyEx(dai, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, k_ngang // 2), 1)))
    so_d, nhan_d, tk_d, _ = cv2.connectedComponentsWithStats(dai, connectivity=8)

    buoc = max(4, int(round(cao_chu)))
    cac_dong: list[np.ndarray] = []
    for i in range(1, so_d):
        x, y, w_d, h_d, dt_d = tk_d[i]
        # dòng nghiêng thành dải chéo: khung bao cao nhưng dải vẫn mỏng -> xét độ dày = diện tích / chiều dài
        do_day = dt_d / float(max(w_d, 1))
        if w_d < max(8 * cao_chu, 0.12 * rong) or do_day > 2.2 * cao_chu or do_day < 0.4 * cao_chu:
            continue
        if h_d > 0.35 * w_d + 2.6 * cao_chu:
            continue  # nghiêng hơn ~19 độ hoặc nhiều dòng dính nhau
        vung = (nhan_d[y:y + h_d, x:x + w_d] == i) & (chu[y:y + h_d, x:x + w_d] > 0)
        diem = []
        for c0 in range(0, w_d - buoc + 1, buoc):
            ys, _ = np.nonzero(vung[:, c0:c0 + buoc])
            if len(ys) >= 3:
                diem.append((x + c0 + buoc / 2.0, y + float(np.median(ys))))
        if len(diem) >= 6:
            cac_dong.append(np.array(diem, dtype=np.float64))
    return cac_dong, cao_chu


def _diem_chieu_xuoi(xam: np.ndarray) -> tuple[float, int]:
    """>0: chữ xuôi, <0: chữ lộn ngược. Dựa vào đường chân chữ: chân các chữ cái thẳng hàng, còn đầu chữ
    lởm chởm (chữ cao b d h k l t, dấu tiếng Việt). Trả (điểm, số dòng dùng để chấm)."""
    cao, rong = xam.shape
    nhi_phan = cv2.adaptiveThreshold(
        cv2.GaussianBlur(xam, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    so, nhan, tk, tam = cv2.connectedComponentsWithStats(nhi_phan, connectivity=8)
    if so < 30:
        return 0.0, 0
    h = tk[1:, cv2.CC_STAT_HEIGHT].astype(float)
    w = tk[1:, cv2.CC_STAT_WIDTH].astype(float)
    hop_le = (h >= 5) & (h <= cao * 0.05) & (w <= rong * 0.1)
    if hop_le.sum() < 30:
        return 0.0, 0
    cao_chu = float(np.median(h[hop_le]))
    # chỉ xét thành phần cỡ chữ cái (bỏ dấu rời, chấm, gạch, khung)
    chon = hop_le & (h >= 0.6 * cao_chu) & (h <= 2.2 * cao_chu) & (w <= 3 * cao_chu)
    idx = np.nonzero(chon)[0] + 1
    if len(idx) < 30:
        return 0.0, 0
    tren = tk[idx, cv2.CC_STAT_TOP].astype(float)
    duoi = tren + tk[idx, cv2.CC_STAT_HEIGHT]
    cx = tam[idx, 0]
    cy = tam[idx, 1]
    # gom thành dòng: sắp theo tâm y, cắt khi khoảng cách tâm > 0.6 chiều cao chữ (trang đã gần thẳng)
    thu_tu = np.argsort(cy)
    nhom, hien = [], [thu_tu[0]]
    for a, b in zip(thu_tu[:-1], thu_tu[1:]):
        if cy[b] - cy[a] > 0.6 * cao_chu:
            nhom.append(hien)
            hien = []
        hien.append(b)
    nhom.append(hien)
    diem, so_dong = 0.0, 0
    for g in nhom:
        if len(g) < 8:
            continue
        g = np.asarray(g)
        # bỏ độ nghiêng nhẹ của dòng trước khi đo độ thẳng hàng
        a, b = np.polyfit(cx[g], cy[g], 1)
        nen = a * cx[g] + b
        lech_dau = np.median(np.abs((tren[g] - nen) - np.median(tren[g] - nen)))
        lech_chan = np.median(np.abs((duoi[g] - nen) - np.median(duoi[g] - nen)))
        diem += (lech_dau - lech_chan) / (cao_chu + 1e-6)
        so_dong += 1
    return (diem / so_dong if so_dong else 0.0), so_dong


def _diem_muc_tren_duoi(xam: np.ndarray, so_dai: int = 4) -> tuple[float, int]:
    """>0: chữ xuôi. Theo từng dải dọc, tìm phần thân chữ của mỗi dòng (hàng có nhiều mực) rồi so lượng mực ngay
    phía trên và phía dưới: tiếng Việt có dấu và chữ cao ở trên nhiều hơn hẳn chữ có đuôi ở dưới. Trả (điểm, số dải dòng)."""
    nhi_phan = cv2.adaptiveThreshold(
        cv2.GaussianBlur(xam, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    cao, rong = nhi_phan.shape
    tong, dem = 0.0, 0
    for k in range(so_dai):
        p = nhi_phan[:, k * rong // so_dai:(k + 1) * rong // so_dai].sum(1).astype(float) / 255.0
        p = np.convolve(p, np.ones(3) / 3.0, "same")
        nguong = 0.4 * np.percentile(p, 95)
        if nguong <= 2:
            continue
        bien = np.diff(np.r_[0, (p > nguong).astype(int), 0])
        dau, cuoi = np.nonzero(bien == 1)[0], np.nonzero(bien == -1)[0]
        for i, (a, b) in enumerate(zip(dau, cuoi)):
            h = b - a
            if h < 3:
                continue
            lo = max(a - h, cuoi[i - 1] if i > 0 else 0)
            hi = min(b + h, dau[i + 1] if i + 1 < len(dau) else cao)
            tren, duoi = p[lo:a].sum(), p[b:hi].sum()
            if tren + duoi < 0.05 * p[a:b].sum():
                continue
            tong += (tren - duoi) / (tren + duoi)
            dem += 1
    return (tong / dem if dem else 0.0), dem


def _xoay_dung_chieu(anh: np.ndarray) -> tuple[np.ndarray, int]:
    """Đưa trang về đúng chiều đọc (0/90/180/270 độ) theo chữ. Trả (ảnh, góc đã xoay theo chiều kim đồng hồ)."""
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY) if anh.ndim == 3 else anh
    he_so = min(1.0, RONG_PHAN_TICH / float(max(xam.shape)))
    nho = cv2.resize(xam, None, fx=he_so, fy=he_so, interpolation=cv2.INTER_AREA) if he_so < 1 else xam
    n0 = len(_cac_dong_chu(nho)[0])
    n90 = len(_cac_dong_chu(cv2.rotate(nho, cv2.ROTATE_90_CLOCKWISE))[0])
    goc = 0
    # chỉ xoay 90 khi hướng kia rõ ràng nhiều dòng ngang hơn hẳn (trang ít chữ / toàn bảng thì không đoán)
    if n90 >= SO_DONG_TOI_THIEU and n90 > 2 * n0 + 2:
        goc = 90
        nho = cv2.rotate(nho, cv2.ROTATE_90_CLOCKWISE)
    elif max(n0, n90) < SO_DONG_TOI_THIEU:
        return anh, 0  # quá ít chữ: không đoán chiều
    # chấm xuôi/ngược trên bản đã khử nghiêng (dòng nghiêng vài độ làm gom dòng sai), và so với chính nó lộn 180 độ
    # thay vì so với một ngưỡng cố định: chữ nghiêng, nhỏ, ảnh chụp xiên cho điểm tuyệt đối thấp nhưng chênh lệch
    # giữa hai chiều vẫn rõ.
    dong = _cac_dong_chu(nho)[0]
    nghieng = _goc_nghieng(dong) if len(dong) >= SO_DONG_TOI_THIEU else None
    cham = _xoay_mo_rong(nho, nghieng) if nghieng is not None and 0.3 <= abs(nghieng) <= 20 else nho
    diem, so_dong = _diem_chieu_xuoi(cham)
    if so_dong >= 5:
        tong_hop = diem / 0.04
        # trang nhiều chữ: thêm phép đo mực trên/dưới phần thân chữ (dấu tiếng Việt và chữ cao nằm phía trên), ổn định
        # hơn với chữ nhỏ, nghiêng, ảnh chụp xiên. Trang thưa/chữ to thì phép này dễ sai nên bỏ qua.
        diem_muc, so_dai = _diem_muc_tren_duoi(cham)
        if so_dai >= 50:
            tong_hop += diem_muc / 0.06
        if tong_hop < -NGUONG_LAT_180:
            goc = (goc + 180) % 360
    ma = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    return (cv2.rotate(anh, ma[goc]) if goc else anh), goc


def _ma_tran(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.stack([x ** a * v ** b for a in BAC_X for b in BAC_V], axis=1)


def _khop_mat_cong(cac_dong: list[np.ndarray], tam_x: float, ti_le: float) -> tuple[np.ndarray, list[float], float]:
    """Giải xen kẽ: hệ số đa thức P và hàng đích v_i của từng dòng. Tọa độ đã chuẩn hóa theo ti_le."""
    xs = [(d[:, 0] - tam_x) / ti_le for d in cac_dong]
    ys = [d[:, 1] / ti_le for d in cac_dong]
    v = [float(np.median(y)) for y in ys]
    trong_so = [np.ones(len(y)) for y in ys]
    he_so = np.zeros(len(BAC_X) * len(BAC_V))
    for _ in range(8):
        A = np.vstack([_ma_tran(x, np.full_like(x, vi)) for x, vi in zip(xs, v)])
        b = np.concatenate([y - vi for y, vi in zip(ys, v)])
        w = np.concatenate(trong_so)
        he_so, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        v = [float(np.median(y - _ma_tran(x, np.full_like(x, vi)) @ he_so)) for x, y, vi in zip(xs, ys, v)]
        # giảm trọng số điểm lệch xa (dấu thanh, chữ có đuôi, công thức)
        du = [y - vi - _ma_tran(x, np.full_like(x, vi)) @ he_so for x, y, vi in zip(xs, ys, v)]
        s = float(np.median(np.abs(np.concatenate(du)))) * 1.4826 + 1e-6
        trong_so = [1.0 / (1.0 + (r / (2.5 * s)) ** 2) for r in du]
    du = np.concatenate([y - vi - _ma_tran(x, np.full_like(x, vi)) @ he_so for x, y, vi in zip(xs, ys, v)])
    return he_so, v, float(np.median(np.abs(du)) * ti_le)


def nan_thang_dong_chu(anh: np.ndarray, tu_xoay_chieu: bool = True) -> KetQuaNanDong:
    """Nắn thẳng dòng chữ của một trang đã nắn 4 góc. Ảnh BGR hoặc xám.

    Bước 0 (tu_xoay_chieu): đưa trang về đúng chiều đọc 0/90/180/270 độ theo chữ. Cần vì thứ tự 4 góc chỉ đoán
        theo vị trí: tờ nằm chéo ~45 độ dễ bị coi góc dưới-trái là trên-trái, ra trang nằm ngang hay lộn ngược.
    Bước 1: xoay theo độ nghiêng trung vị của các dòng (khung ảnh có thể rộng ra, phần thêm để trắng).
    Bước 2: khớp mặt cong cho phần cong/gợn còn lại.
    """
    xoay_chieu = 0
    anh_goc = anh
    if tu_xoay_chieu:
        anh, xoay_chieu = _xoay_dung_chieu(anh)
    xam0 = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY) if anh.ndim == 3 else anh
    he_so0 = min(1.0, RONG_PHAN_TICH / float(anh.shape[1]))
    xam0_nho = cv2.resize(xam0, None, fx=he_so0, fy=he_so0, interpolation=cv2.INTER_AREA) if he_so0 < 1 else xam0
    dong0, _ = _cac_dong_chu(xam0_nho)
    do_toa = _do_toa_huong(dong0)
    if len(dong0) >= SO_DONG_TOI_THIEU and do_toa > DO_TOA_HUONG_TOI_DA:
        # dòng chữ chạy nhiều hướng: trong khung có nhiều tờ (hoặc khung sai). Xoay/nắn theo "trung bình" chỉ làm
        # rối thêm, nên giữ nguyên và báo để người dùng tách tờ / chỉnh góc.
        # (kể cả việc xoay chiều ở bước 0: đoán chiều trên nhiều tờ lẫn lộn cũng không tin được)
        return KetQuaNanDong(anh_goc, False, len(dong0), 0.0, 0.0,
                             f"dòng chữ nhiều hướng (lệch {do_toa:.0f}°), có thể có nhiều tờ trong khung")
    goc = _goc_nghieng(dong0) if len(dong0) >= SO_DONG_TOI_THIEU else None
    if goc is not None and 0.3 <= abs(goc) <= 20.0:
        anh = _xoay_mo_rong(anh, goc)  # góc dương của OpenCV = xoay ngược kim đồng hồ, bù đúng độ nghiêng xuống
    else:
        goc = 0.0
    kq = _nan_cong(anh)
    kq.goc_xoay_do = round(float(goc), 2)
    kq.xoay_chieu = xoay_chieu
    if (goc or xoay_chieu) and not kq.da_nan:
        kq.da_nan, kq.ly_do = True, f"chỉ xoay ({kq.ly_do})"
    return kq


def _nan_cong(anh: np.ndarray) -> KetQuaNanDong:
    cao, rong = anh.shape[:2]
    xam = cv2.cvtColor(anh, cv2.COLOR_BGR2GRAY) if anh.ndim == 3 else anh
    he_so_nho = min(1.0, RONG_PHAN_TICH / float(rong))
    xam_nho = cv2.resize(xam, None, fx=he_so_nho, fy=he_so_nho, interpolation=cv2.INTER_AREA) if he_so_nho < 1 else xam

    cac_dong, cao_chu = _cac_dong_chu(xam_nho)
    if len(cac_dong) < SO_DONG_TOI_THIEU:
        return KetQuaNanDong(anh, False, len(cac_dong), 0.0, 0.0, "không đủ dòng chữ")

    # đổi điểm về tọa độ ảnh gốc
    cac_dong = [d / he_so_nho for d in cac_dong]
    tam_x = rong / 2.0
    ti_le = float(max(rong, cao))
    he_so, cac_v, sai_so = _khop_mat_cong(cac_dong, tam_x, ti_le)
    if sai_so > 0.35 * cao_chu / he_so_nho:
        return KetQuaNanDong(anh, False, len(cac_dong), 0.0, sai_so, "dòng chữ không theo một mặt cong mượt")

    # bản đồ kéo cho toàn ảnh (tính trên lưới thưa rồi phóng to cho nhanh)
    buoc = 8
    gx = np.arange(0, rong + buoc, buoc, dtype=np.float64)
    gv = np.arange(0, cao + buoc, buoc, dtype=np.float64)
    X, V = np.meshgrid((gx - tam_x) / ti_le, gv / ti_le)
    # chỉ tin mặt cong trong vùng có chữ; ra ngoài thì giữ độ kéo ở biên (đa thức ngoại suy xa rất dễ "bay")
    tat_ca_x = np.concatenate([d[:, 0] for d in cac_dong])
    le = 2.0 * cao_chu / he_so_nho
    X = np.clip(X, (tat_ca_x.min() - le - tam_x) / ti_le, (tat_ca_x.max() + le - tam_x) / ti_le)
    V = np.clip(V, min(cac_v) - le / ti_le, max(cac_v) + le / ti_le)
    keo = (_ma_tran(X.ravel(), V.ravel()) @ he_so).reshape(X.shape) * ti_le
    lech = float(np.abs(keo).max())
    if lech > LECH_TOI_DA * cao:
        return KetQuaNanDong(anh, False, len(cac_dong), lech, sai_so, "độ kéo quá lớn, nghi khớp sai")
    keo_day_du = cv2.resize(keo.astype(np.float32), (len(gx) * buoc, len(gv) * buoc), interpolation=cv2.INTER_LINEAR)
    keo_day_du = keo_day_du[:cao, :rong]
    map_x, map_y = np.meshgrid(np.arange(rong, dtype=np.float32), np.arange(cao, dtype=np.float32))
    map_y = map_y + keo_day_du
    gia_tri_vien = 255 if anh.ndim == 2 else (255, 255, 255)
    ket_qua = cv2.remap(anh, map_x, map_y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=gia_tri_vien)
    return KetQuaNanDong(ket_qua, True, len(cac_dong), lech, sai_so)