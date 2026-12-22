"""Kiểm thử tổng hợp: trộn ngẫu nhiên nền x bố cục x nội dung x ánh sáng, chấm khung tìm được, thống kê theo từng yếu tố.

    python kiem_thu_tong_hop.py --so 200                    # 200 ảnh giả lập
    python kiem_thu_tong_hop.py --so 200 --luu-sai thu_muc  # lưu ảnh sai (có vẽ khung) để xem
    python kiem_thu_tong_hop.py --so 240 --kho              # thêm tình huống khó: giấy cong, tay che, vở kẻ...

Chạy trước và sau mỗi lần sửa bộ dò góc rồi so hai bảng. Ảnh giả lập không thay được ảnh chụp thật (xem hang_loat.py).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np

import hang_loat as hl
import kiem_thu_anh_sang as kt

W, H = 1500, 2000
NEN = ("gỗ", "đá", "vải sọc", "chăn", "xám", "tối", "giấy báo", "trắng")
BO_CUC = ("một tờ", "xoay nhiều", "cắt 1 mép", "cắt góc", "hai tờ rời", "đè cạnh", "đè góc", "chụp sát")
NOI_DUNG = ("văn bản", "gạch chân", "bảng", "thưa", "có hình", "chữ nhỏ")
SANG = ("đều", "bóng xiên", "lệch", "tối", "vàng", "mờ")

KHO = ("giấy cong", "ngón tay", "vật đè", "giấy màu", "vở kẻ", "nếp gấp", "tờ ngang", "hóa đơn", "ba tờ", "trang trắng",
       "chói đèn", "ảnh nhỏ")


def _nhieu(r, o_rong, o_cao, sigma=0.0):
    a = cv2.resize(r.normal(0, 1, (max(2, o_cao), max(2, o_rong))).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(a, (0, 0), sigma) if sigma else a


def tao_nen(loai: str, r) -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    if loai == "gỗ":
        g = _nhieu(r, 5, 260) * 16 + _nhieu(r, 3, 60) * 10
        a = np.float32([62, 95, 135]) + g[..., None]
    elif loai == "đá":
        g = _nhieu(r, 14, 18) * 16 + _nhieu(r, 160, 210) * 7
        van = np.exp(-np.abs(_nhieu(r, 9, 12)) * 16) * 55
        a = np.float32([95, 115, 108]) + (g + van)[..., None]
    elif loai == "vải sọc":
        g = np.where(np.sin((y + _nhieu(r, 20, 30) * 5) / r.uniform(3, 6)) > 0, 34, -34) + r.normal(0, 7, (H, W))
        a = np.float32([125, 138, 145]) + g[..., None].astype(np.float32)
        d0 = int(r.uniform(0.2, 0.7) * H)
        a[d0:d0 + H // 9] = np.float32([165, 190, 205])
    elif loai == "chăn":
        g = np.sin(np.hypot((x % 300) - 150, (y % 380) - 190) / 9) * 10 + r.normal(0, 5, (H, W))
        a = np.float32([110, 122, 130]) + g[..., None].astype(np.float32)
    elif loai == "giấy báo":
        a = np.full((H, W, 3), (110, 125, 130), np.float32)
        for _ in range(9):
            q = cv2.boxPoints(((r.uniform(0, W), r.uniform(0, H)), (r.uniform(200, 600), r.uniform(200, 500)), r.uniform(0, 90)))
            cv2.fillPoly(a, [q.astype(np.int32)], [float(v) for v in r.uniform(50, 190, 3)])
        a = a + r.normal(0, 4, (H, W, 1))
    else:
        muc = {"xám": 135, "tối": 48, "trắng": 215}[loai]
        a = np.full((H, W, 3), muc, np.float32) + (_nhieu(r, 30, 40) * 5 + r.normal(0, 3, (H, W)))[..., None].astype(np.float32)
    return np.clip(a, 0, 255).astype(np.float32)


def tao_trang(loai: str, r) -> np.ndarray:
    a = np.full((1754, 1240, 3), 246, np.uint8)
    co = 24 if loai == "chữ nhỏ" else 36
    from PIL import Image, ImageDraw
    anh = Image.fromarray(a)
    ve, phong = ImageDraw.Draw(anh), kt._phong_chu(co)
    dong = [d for d in kt.CAC_DONG if d]
    buoc = int(co * 1.55)
    y, i, het = 110, int(r.integers(0, 9)), 1640 if loai != "thưa" else 700
    while y < het:
        ve.text((90, y), dong[i % len(dong)], font=phong, fill=(30, 30, 35))
        if loai == "gạch chân" and i % 4 == 1:
            ve.line((90, y + co + 6, 1120, y + co + 6), fill=(30, 30, 35), width=4)
        y += buoc
        i += 1
    if loai == "bảng":
        ve.rectangle((80, 600, 1160, 1100), fill=(246, 246, 246))
        for k in range(8):
            ve.line((90, 620 + k * 65, 1150, 620 + k * 65), fill=(30, 30, 35), width=3)
            if k < 7:
                ve.text((110, 630 + k * 65), f"{k + 1}   {dong[k][:22]}", font=phong, fill=(30, 30, 35))
        for x in (90, 180, 760, 1150):
            ve.line((x, 620, x, 1075), fill=(30, 30, 35), width=3)
    a = np.array(anh)
    if loai == "có hình":
        g = np.clip(120 + cv2.resize(r.normal(0, 60, (8, 12, 3)).astype(np.float32), (900, 520), interpolation=cv2.INTER_CUBIC), 0, 255)
        a[700:1220, 170:1070] = g.astype(np.uint8)
    return a


def _tu_giac(r, tam, rong, goc_do, xien=0.10, ti_le=1.414) -> np.ndarray:
    cao = rong * ti_le
    q = np.float32([[-rong / 2, -cao / 2], [rong / 2, -cao / 2], [rong / 2, cao / 2], [-rong / 2, cao / 2]])
    q *= 1 + r.uniform(-xien, xien, (4, 1)).astype(np.float32) * 0.6
    g = np.radians(goc_do)
    return (q @ np.float32([[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]]) + np.float32(tam)).astype(np.float32)


def bo_cuc(loai: str, r) -> list[np.ndarray]:
    u = r.uniform
    if loai == "một tờ":
        return [_tu_giac(r, (W / 2 + u(-60, 60), H / 2 + u(-80, 80)), u(850, 1080), u(-9, 9))]
    if loai == "xoay nhiều":
        return [_tu_giac(r, (W / 2, H / 2), u(700, 830), u(-50, 50))]
    if loai == "cắt 1 mép":
        return [_tu_giac(r, [(W * 0.36, H / 2), (W * 0.64, H / 2), (W / 2, H * 0.36), (W / 2, H * 0.66)][int(r.integers(4))], u(1050, 1200), u(-10, 10))]
    if loai == "cắt góc":
        return [_tu_giac(r, (W / 2 + u(-60, 60), H / 2 + u(-60, 60)), u(1000, 1120), u(18, 34) * r.choice([-1, 1]))]
    if loai == "hai tờ rời":
        return [_tu_giac(r, (W * 0.27, H * u(0.38, 0.6)), u(560, 640), u(-6, 6), 0.05), _tu_giac(r, (W * 0.76, H * u(0.38, 0.6)), u(560, 630), u(-6, 6), 0.05)]
    if loai == "đè cạnh":
        return [_tu_giac(r, (W * 0.68, H * 0.45), u(700, 780), u(-12, 12), 0.05), _tu_giac(r, (W * 0.33, H * 0.55), u(720, 800), u(-12, 12), 0.05)]
    if loai == "đè góc":
        return [_tu_giac(r, (W * 0.63, H * 0.33), u(760, 860), u(-25, 25), 0.05), _tu_giac(r, (W * 0.4, H * 0.65), u(780, 880), u(-20, 20), 0.05)]
    return [np.float32([[-60, -60], [W + 60, -50], [W + 50, H + 60], [-50, H + 50]])]  # chụp sát


def _lam_kho_trang(t: np.ndarray, kho: str, r) -> tuple[np.ndarray, np.ndarray]:
    """Đổi trang giấy theo tình huống khó. Trả (trang, mặt nạ giấy); trang có thể cong nên mặt nạ không phải hình chữ nhật."""
    h, w = t.shape[:2]
    m = np.full((h, w), 255, np.uint8)
    if kho == "trang trắng":
        t = np.full_like(t, 246)
    elif kho == "vở kẻ":
        for y in range(60, h, 46):
            cv2.line(t, (0, y), (w, y), (215, 170, 140), 2)
        if r.random() < 0.5:
            for x in range(40, w, 46):
                cv2.line(t, (x, 0), (x, h), (225, 190, 165), 2)
        cv2.line(t, (150, 0), (150, h), (120, 120, 230), 3)
    elif kho == "giấy màu":
        mau = [(170, 215, 250), (200, 235, 200), (235, 210, 190), (205, 200, 245)][int(r.integers(4))]
        t = (t.astype(np.float32) * np.float32(mau) / 246).clip(0, 255).astype(np.uint8)
    elif kho == "nếp gấp":
        g = np.ones((h, w), np.float32)
        for k in (1, 2):
            y0 = h * k // 3
            g[y0:y0 + h // 3] *= r.uniform(0.86, 1.04)
            g[y0 - 3:y0 + 3] *= 0.75
        t = (t * g[..., None]).clip(0, 255).astype(np.uint8)
    elif kho == "giấy cong":
        le = 60
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        a, b = r.uniform(-1, 1, 2) * 26
        dy, dx = a * (np.sin(np.pi * x / w)), b * (np.sin(np.pi * y / h))
        cong = lambda z, v: cv2.remap(cv2.copyMakeBorder(z, le, le, le, le, cv2.BORDER_CONSTANT, value=v), (x + dx + le).astype(np.float32), (y + dy + le).astype(np.float32), cv2.INTER_LINEAR)
        t, m = cong(t, (246, 246, 246)), cong(m, 0)
        t = (t * (0.93 + 0.07 * np.cos(2 * np.pi * x / w))[..., None]).clip(0, 255).astype(np.uint8)
    return t, m


def _them_vat(a: np.ndarray, q: np.ndarray, kho: str, r) -> None:
    """Ngón tay giữ mép giấy, bút/điện thoại đặt trên giấy, quầng chói đèn (vẽ thẳng lên ảnh a)."""
    if kho == "ngón tay":
        for _ in range(int(r.integers(1, 3))):
            i = int(r.integers(4))
            p = q[i] + (q[(i + 1) % 4] - q[i]) * r.uniform(0.25, 0.75)
            v = p - q.mean(0)
            v /= np.linalg.norm(v)
            lop = np.zeros(a.shape[:2], np.uint8)
            cv2.line(lop, np.int32(p - v * 70).tolist(), np.int32(p + v * 500).tolist(), 255, int(r.uniform(70, 110)))
            lop = (cv2.GaussianBlur(lop, (0, 0), 4).astype(np.float32) / 255)[..., None]
            a[:] = a * (1 - lop) + np.float32([125, 155, 205]) * lop
    elif kho == "vật đè":
        p = q[0] + (q[2] - q[0]) * r.uniform(0.3, 0.7)
        if r.random() < 0.5:
            g = r.uniform(0, np.pi)
            d = np.float32([np.cos(g), np.sin(g)]) * 260
            cv2.line(a, np.int32(p - d).tolist(), np.int32(p + d).tolist(), (120, 60, 30), 26, cv2.LINE_AA)
        else:
            c = cv2.boxPoints(((float(q[1][0]), float((q[1][1] + q[2][1]) / 2)), (260, 520), float(r.uniform(-20, 20))))
            cv2.fillPoly(a, [np.int32(c)], (28, 26, 25), cv2.LINE_AA)
    elif kho == "chói đèn":
        c = q[0] + (q[2] - q[0]) * r.uniform(0.2, 0.8)
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        a += (140 * np.exp(-((x - c[0]) ** 2 + (y - c[1]) ** 2) / (2 * r.uniform(150, 280) ** 2)))[..., None]


def tao_ca(seed: int, kho: bool = False) -> tuple[tuple[str, str, str, str], np.ndarray, list[np.ndarray]]:
    """Trả (yếu tố, ảnh, các tờ nhìn thấy trọn vẹn = đáp án). Tờ bị đè không nằm trong đáp án."""
    r = np.random.default_rng(seed)
    yt = (NEN[seed % 8], BO_CUC[(seed // 8 + seed) % 8], NOI_DUNG[int(r.integers(6))], SANG[int(r.integers(6))])
    k = KHO[seed % len(KHO)] if kho else ""
    if kho:
        bc = ("một tờ", "xoay nhiều")[int(r.integers(2))]
        yt = (NEN[int(r.integers(7))], k, yt[2], yt[3])  # nền trắng + giấy trắng đã có ở bộ thường
    a = tao_nen(yt[0], r)
    if k == "ba tờ":
        cac = [_tu_giac(r, (W * cx, H * cy), r.uniform(480, 560), r.uniform(-8, 8), 0.05) for cx, cy in ((0.27, 0.25), (0.74, 0.27), (0.5, 0.74))]
    elif k == "tờ ngang":
        cac = [_tu_giac(r, (W / 2, H / 2), r.uniform(1100, 1300), r.uniform(-12, 12), ti_le=0.707)]
    elif k == "hóa đơn":
        cac = [_tu_giac(r, (W / 2, H / 2), r.uniform(430, 560), r.uniform(-20, 20), 0.05, r.uniform(2.1, 2.9))]
    else:
        cac = bo_cuc(bc if kho else yt[1], r)
    for q in cac:
        t, giay = _lam_kho_trang(tao_trang(yt[2], r), k, r)
        if k in ("tờ ngang", "hóa đơn"):
            ti = np.linalg.norm(q[3] - q[0]) / np.linalg.norm(q[1] - q[0])
            t = t[:int(1240 * ti)] if 1240 * ti <= 1754 else np.vstack([t, t[110:]])[:int(1240 * ti)]
            giay = np.full(t.shape[:2], 255, np.uint8)
        h, w = t.shape[:2]
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q)
        m = cv2.warpPerspective(giay, M, (W, H), flags=cv2.INTER_AREA)
        bong = cv2.GaussianBlur(m, (0, 0), r.uniform(3, 9)).astype(np.float32) / 255
        a *= (1 - r.uniform(0.15, 0.35) * bong)[..., None]
        p = cv2.warpPerspective(t, M, (W, H), flags=cv2.INTER_AREA).astype(np.float32) * r.uniform(0.86, 0.98)
        al = (cv2.GaussianBlur(m, (0, 0), 0.8).astype(np.float32) / 255)[..., None]
        a = a * (1 - al) + p * al
        _them_vat(a, q, k, r)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    if yt[3] == "bóng xiên":
        g = r.uniform(0, 6.28)
        d = (x - W * r.uniform(0.3, 0.7)) * np.cos(g) + (y - H * r.uniform(0.3, 0.7)) * np.sin(g)
        a *= (1 - r.uniform(0.2, 0.45) / (1 + np.exp(-d / r.uniform(5, 40))))[..., None]
    elif yt[3] == "lệch":
        a *= (1 - r.uniform(0.3, 0.6) * x / W)[..., None]
    elif yt[3] == "tối":
        a = a * r.uniform(0.25, 0.45) + r.normal(0, 3, a.shape)
    elif yt[3] == "vàng":
        a *= np.float32([0.62, 0.88, 1.0])
    a = np.clip(a + r.normal(0, 2, a.shape), 0, 255).astype(np.uint8)
    if yt[3] == "mờ":
        a = cv2.GaussianBlur(a, (0, 0), r.uniform(1.5, 3))
    if k == "ảnh nhỏ":  # ảnh gửi qua Zalo/Messenger: bị thu nhỏ và nén mạnh
        a = cv2.resize(a, (600, 800), interpolation=cv2.INTER_AREA)
        a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 45])[1], 1)
        return yt, a, [q * np.float32([600 / W, 800 / H]) for q in cac]
    a = cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 88])[1], 1)
    if yt[1] == "chụp sát":
        return yt, a, [np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])]
    return yt, a, [cac[-1]] if yt[1].startswith("đè") else cac


def cham(anh: np.ndarray, dap: list[np.ndarray], bo=None) -> tuple[bool, float, str, list]:
    import tim_goc_giay as t
    bo = bo or t
    cv2.setNumThreads(1)
    ds = bo.phat_hien_nhieu_tai_lieu(anh)
    kq = hl.KetQuaAnh("")
    kq.kich_thuoc = anh.shape[:2]
    kq.khung_goc = [x.bon_goc for x in ds] or [bo.phat_hien_4_goc(anh).bon_goc]
    kq.khung_bi_che = [bool(x.bi_che) for x in ds] or [False]
    h, w = anh.shape[:2]
    d = hl.cham_mot_anh(kq, {"to": [(q / np.float32([w, h])).tolist() for q in dap]})
    return d.dung, d.iou_thap_nhat, d.ly_do, kq.khung_goc


def _chay(x):
    seed, luu, kho = x
    yt, anh, dap = tao_ca(seed, kho)
    dung, iou, ly_do, khung = cham(anh, dap)
    if not dung and luu:
        for q in dap:
            cv2.polylines(anh, [np.int32(q)], True, (60, 220, 60), 5)
        for q in khung:
            cv2.polylines(anh, [np.int32(q)], True, (0, 0, 255), 9)
        cv2.imwrite(str(Path(luu) / f"{seed:04d}.jpg"), cv2.resize(anh, (600, 800), interpolation=cv2.INTER_AREA))
    return seed, yt, dung, iou, ly_do


def bang(kq: list) -> str:
    dem = defaultdict(lambda: [0, 0])
    for _, yt, dung, *_ in kq:
        for loai, v in zip(("Nền", "Bố cục", "Nội dung", "Ánh sáng"), yt):
            dem[(loai, v)][0] += dung
            dem[(loai, v)][1] += 1
    n = sum(k[2] for k in kq)
    return "\n".join([f"TỔNG: {n}/{len(kq)} = {100 * n / len(kq):.1f}%"] + [
        f"  {loai:<9} {v:<11} {d:>3}/{t:<3} {100 * d / t:5.1f}%" for (loai, v), (d, t) in sorted(dem.items())])


def main() -> None:
    ap = argparse.ArgumentParser(description="Kiểm thử tổng hợp bộ dò góc trên ảnh giả lập.")
    ap.add_argument("--so", type=int, default=160)
    ap.add_argument("--tu", type=int, default=0, help="số thứ tự ảnh đầu tiên (đổi để có bộ ảnh khác)")
    ap.add_argument("--luu-sai", help="thư mục lưu ảnh sai")
    ap.add_argument("--kho", action="store_true", help="các tình huống khó: giấy cong, tay che, vở kẻ, hóa đơn...")
    ts = ap.parse_args()
    if ts.luu_sai:
        Path(ts.luu_sai).mkdir(parents=True, exist_ok=True)
    viec = [(i, ts.luu_sai, ts.kho) for i in range(ts.tu, ts.tu + ts.so)]
    with ProcessPoolExecutor(max_workers=max(1, mp.cpu_count() - (mp.cpu_count() > 2)), mp_context=mp.get_context("spawn")) as p:
        kq = list(p.map(_chay, viec, chunksize=4))
    print(bang(kq))
    print("Sai:", ", ".join(f"{s}({'/'.join(yt[:2])}: {iou:.2f})" for s, yt, d, iou, _ in kq if not d) or "không có")


if __name__ == "__main__":
    main()