"""Xử lý hàng loạt: nhiều ảnh -> tách từng tờ, nắn phẳng, làm sạch -> bảng Excel (ảnh gốc | ảnh kết quả) và tệp ZIP.

Dùng chung cho giao diện web (chế độ "Hàng loạt" trong app.py) và có thể gọi trực tiếp từ dòng lệnh:

    python hang_loat.py thu_muc_anh ket_qua.xlsx [--zip ket_qua.zip] [--che-do scan|mau|xam|den_trang|goc]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from PIL import Image as PILImage

from tim_goc_giay import (
    CANH_DAI_TOI_THIEU_KHI_NAN,
    chuan_hoa_4_goc_thu_cong,
    nan_phoi_canh,
    nan_phoi_canh_to_trang_phan_bi_che,
    chuan_hoa_sang_mau,
    diem_khop_giay,
    giay_trang_con_sot,
    phat_hien_4_goc,
    phat_hien_nhieu_tai_lieu,
)
from cai_thien_anh import CauHinhCaiThien, cai_thien_chat_luong_tai_lieu
from nan_dong_chu import nan_thang_dong_chu

DUOI_ANH = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".heif"}
TEP_DAP_AN_MAC_DINH = Path(__file__).with_name("dap_an_goc.json")
NGUONG_IOU_DUNG = 0.9

try:  # ảnh iPhone (HEIC): đọc được nếu có pillow-heif
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:  # noqa: BLE001
    pass
MAU_KHUNG = [(0, 0, 230), (230, 120, 0), (0, 170, 0), (200, 0, 200), (0, 160, 230), (120, 60, 200)]


@dataclass
class ToKetQua:
    """Một tờ tách ra từ ảnh gốc."""

    anh: np.ndarray            # ảnh kết quả (BGR hoặc xám)
    bi_che: bool = False       # tờ nằm dưới tờ khác (phần bị che đã tô trắng)
    chi_quet: bool = False     # chồng lên tờ khác: chỉ nên quét, không đọc chữ
    ghi_chu: str = ""


@dataclass
class KetQuaAnh:
    """Kết quả của một ảnh gốc."""

    ten: str
    anh_khung: np.ndarray | None = None      # ảnh gốc (thu nhỏ) có vẽ khung các tờ tìm được
    cac_to: list[ToKetQua] = field(default_factory=list)
    tu_dong_tim_thay: int = 0                # số tờ app tự tìm được (0 = phải lấy khung một tài liệu)
    loi: str | None = None
    khung_goc: list = field(default_factory=list)   # 4 góc từng tờ app chọn (tọa độ ảnh đã xử lý)
    kich_thuoc: tuple[int, int] = (0, 0)            # (cao, rộng) của ảnh đã xử lý
    khung_bi_che: list = field(default_factory=list)  # từng khung: tờ nằm dưới, bị tờ khác che
    danh_gia: "DanhGia | None" = None               # so với đáp án (None = ảnh không có đáp án)
    uoc_luong: bool | None = None                   # app tự chấm khi không có đáp án (ước lượng, xem tu_cham)
    ly_do_uoc_luong: str = ""
    duyet: bool | None = None                       # người dùng sửa kết quả app tự chấm (None = không sửa)
    md5: str = ""                                   # md5 nội dung tệp ảnh, để ghi vào tệp đáp án

    @property
    def ket_luan(self) -> bool | None:
        """Đúng/Sai cuối cùng: đáp án, rồi tới người dùng sửa, rồi tới app tự chấm."""
        if self.danh_gia is not None:
            return self.danh_gia.dung
        return self.uoc_luong if self.duyet is None else self.duyet


@dataclass
class DanhGia:
    """So khung app tìm được với đáp án 4 góc của một ảnh."""

    so_to_dap_an: int
    so_to_app: int
    iou_tung_to: list[float]       # mỗi tờ đáp án: IoU với khung app khớp nhất
    so_to_thua: int                # khung app không khớp tờ đáp án nào (IoU < 0.5)
    dung: bool
    ly_do: str
    bo: str = ""

    @property
    def iou_thap_nhat(self) -> float:
        return min(self.iou_tung_to) if self.iou_tung_to else 0.0


def doc_anh_tu_bytes(du_lieu: bytes) -> np.ndarray | None:
    """Giải mã ảnh, có xoay theo EXIF như ảnh điện thoại hiển thị."""
    try:
        anh_pil = PILImage.open(io.BytesIO(du_lieu))
        from PIL import ImageOps

        anh_pil = ImageOps.exif_transpose(anh_pil).convert("RGB")
        return cv2.cvtColor(np.asarray(anh_pil), cv2.COLOR_RGB2BGR)
    except Exception:  # noqa: BLE001
        mang = np.frombuffer(du_lieu, np.uint8)
        return cv2.imdecode(mang, cv2.IMREAD_COLOR)


def _lam_sach(anh: np.ndarray, che_do: str) -> np.ndarray:
    if che_do == "goc":
        return anh
    return cai_thien_chat_luong_tai_lieu(anh, CauHinhCaiThien(che_do=che_do))  # type: ignore[arg-type]




def tu_cham(anh_bgr: np.ndarray, khung: list, mot_to=None) -> tuple[bool, str]:
    """App tự ước lượng các khung tìm được là đúng hay sai khi ảnh KHÔNG có đáp án. Trả (đúng?, lý do).

    Dựa vào giấy trắng (tim_goc_giay.diem_khop_giay), dấu hiệu nào xấu thì chấm SAI:
    1. trong khung lẫn nhiều thứ không phải giấy trắng (khung trùm nền, gộp hai tờ, khoanh nhầm đồ vật);
    2. cạnh khung không nằm trên mép giấy (cắt vào chữ, kéo quá ra ngoài);
    3. ngoài khung còn mảng giấy trắng có chữ (sót tờ).
    Ngưỡng căn theo 127 ảnh chụp thật đã xem bằng mắt: khớp 109 ảnh, chấm oan 14, bỏ lọt 4.

    khung: [(bốn góc, TaiLieuPhatHien hoặc None)]; mot_to: giữ để tương thích, không dùng.
    """
    cao, rong = anh_bgr.shape[:2]
    goc = [np.asarray(b, np.float64) for b, _ in khung]
    d = diem_khop_giay(chuan_hoa_sang_mau(anh_bgr), goc)
    ly_do = []
    if d["trong"] < 0.88:
        ly_do.append(f"trong khung chỉ có {100 * d['trong']:.0f}% là giấy trắng")
    ca_anh = [[0, 0], [rong - 1, 0], [rong - 1, cao - 1], [0, cao - 1]]
    if len(khung) == 1 and iou_tu_giac(goc[0], ca_anh, cao, rong) >= 0.97:
        if ly_do:
            ly_do.append("khung trùm cả ảnh, không thấy mép giấy")
        return not ly_do, "; ".join(ly_do) or "trang giấy phủ kín ảnh"
    if d["mep"] < 0.85 or d["mep_kem"] < 0.5:
        ly_do.append("có cạnh khung không nằm đúng mép giấy")
    if sum(cv2.contourArea(c) for c in giay_trang_con_sot(anh_bgr, goc)) > 0.05 * cao * rong:
        ly_do.append("ngoài khung còn giấy trắng có chữ")
    return not ly_do, "; ".join(ly_do) or "khung khớp mép giấy trắng, không sót tờ"


def xu_ly_mot_anh(
    anh_bgr: np.ndarray,
    ten: str = "",
    che_do: str = "scan",
    tim_nhieu_to: bool = True,
    to_trang_bi_che: bool = True,
    nan_dong: bool = True,
    canh_lon_toi_da: int = 2560,
) -> KetQuaAnh:
    """Tìm các tờ trong ảnh, nắn phẳng, xoay đúng chiều chữ và làm sạch từng tờ."""
    kq = KetQuaAnh(ten=ten)
    try:
        cao, rong = anh_bgr.shape[:2]
        # ảnh rất lớn: thu nhỏ về 2560 px cạnh dài (đúng cỡ bộ dò đã được chỉnh và chấm điểm)
        he_so = min(1.0, canh_lon_toi_da / float(max(cao, rong)))
        if he_so < 1.0:
            anh_bgr = cv2.resize(anh_bgr, None, fx=he_so, fy=he_so, interpolation=cv2.INTER_AREA)
            cao, rong = anh_bgr.shape[:2]

        ds = phat_hien_nhieu_tai_lieu(anh_bgr) if tim_nhieu_to else []
        kq.tu_dong_tim_thay = len(ds)
        mot_to = None
        if ds:
            khung = [(t.bon_goc, t) for t in ds]
        else:
            mot_to = phat_hien_4_goc(anh_bgr)
            khung = [(mot_to.bon_goc, None)]
        kq.uoc_luong, kq.ly_do_uoc_luong = tu_cham(anh_bgr, khung, mot_to)
        kq.kich_thuoc = (cao, rong)
        kq.khung_goc = [np.asarray(b, dtype=np.float64).reshape(4, 2).tolist() for b, _ in khung]
        kq.khung_bi_che = [bool(t is not None and t.bi_che) for _, t in khung]

        ve = anh_bgr.copy()
        day = max(3, int(round(max(cao, rong) / 300)))
        for i, (bon_goc, t) in enumerate(khung):
            goc = chuan_hoa_4_goc_thu_cong(bon_goc, chieu_rong=rong, chieu_cao=cao,
                                           tu_dong_sap_xep=False, cho_phep_ngoai_bien=True)
            phang = nan_phoi_canh(anh_bgr, goc, tu_dong_sap_xep=False, cho_phep_ngoai_bien=True,
                                  mau_nen=(255, 255, 255), canh_dai_toi_thieu=CANH_DAI_TOI_THIEU_KHI_NAN)
            bi_che = bool(t is not None and t.bi_che)
            if to_trang_bi_che and bi_che and t.vung_thay:
                phang = nan_phoi_canh_to_trang_phan_bi_che(phang, goc, t.vung_thay, mau_nen=(255, 255, 255))
            ghi_chu = []
            if nan_dong:
                nd = nan_thang_dong_chu(phang, cho_lat_180=not (
                    mot_to is not None and mot_to.phuong_phap == "toan_bo_anh" and mot_to.can_chinh_thu_cong))
                if nd.da_nan:
                    phang = nd.anh
                    if nd.xoay_chieu:
                        ghi_chu.append(f"xoay {nd.xoay_chieu}°")
            if bi_che:
                ghi_chu.append("bị che một phần")
            chi_quet = bool(t is not None and t.chong_tai_lieu_khac)
            if chi_quet:
                ghi_chu.append("chồng tờ khác")
            kq.cac_to.append(ToKetQua(_lam_sach(phang, che_do), bi_che, chi_quet, ", ".join(ghi_chu)))

            mau = MAU_KHUNG[i % len(MAU_KHUNG)]
            q = np.round(np.asarray(bon_goc, dtype=np.float64)).astype(np.int32)
            cv2.polylines(ve, [q.reshape(-1, 1, 2)], True, mau, day, cv2.LINE_AA)
            tam = np.clip(q.mean(axis=0), [day * 4, day * 12], [rong - day * 12, cao - day * 4]).astype(int)
            cv2.putText(ve, str(i + 1), tuple(int(v) for v in tam), cv2.FONT_HERSHEY_SIMPLEX,
                        day * 0.9, mau, day * 2, cv2.LINE_AA)
        # thu nhỏ ảnh gốc có khung cho nhẹ (chỉ để xem / đưa vào Excel)
        he_so_ve = min(1.0, 1400 / float(max(cao, rong)))
        kq.anh_khung = cv2.resize(ve, None, fx=he_so_ve, fy=he_so_ve, interpolation=cv2.INTER_AREA)
    except Exception as loi:  # noqa: BLE001  # một ảnh lỗi không làm hỏng cả loạt
        kq.loi = f"{type(loi).__name__}: {loi}"
        kq.uoc_luong, kq.ly_do_uoc_luong = False, "lỗi xử lý"
    return kq


# ------------------------------------------------------------------ chấm điểm theo đáp án
class DapAn:
    """Đáp án 4 góc: tìm theo md5 nội dung tệp ảnh, không thấy thì theo tên tệp (nếu tên là duy nhất)."""

    def __init__(self, du_lieu: dict):
        self.nguong = float(du_lieu.get("nguong_iou", NGUONG_IOU_DUNG))
        self.theo_md5: dict = dict(du_lieu.get("anh", {}))
        dem: dict[str, int] = {}
        for v in self.theo_md5.values():
            dem[v.get("ten", "")] = dem.get(v.get("ten", ""), 0) + 1
        self.theo_ten = {v["ten"]: v for v in self.theo_md5.values() if v.get("ten") and dem[v["ten"]] == 1}

    def __len__(self) -> int:
        return len(self.theo_md5)

    @classmethod
    def nap(cls, nguon: str | Path | bytes | None = None, gop_mac_dinh: bool = True) -> "DapAn | None":
        """Nạp đáp án. Tệp thêm (nguon) được GỘP với đáp án có sẵn (dap_an_goc.json); trùng ảnh thì tệp thêm thắng.
        Trả None nếu tệp thêm hỏng (để báo lỗi), hoặc khi không có đáp án nào."""
        def doc(x):
            raw = x if isinstance(x, bytes) else Path(x).read_bytes()
            d = json.loads(raw.decode("utf-8"))
            if not isinstance(d.get("anh"), dict):
                raise ValueError("thiếu khóa 'anh'")
            return d
        try:
            them = doc(nguon) if nguon is not None else None
        except Exception:  # noqa: BLE001
            return None
        goc = None
        if gop_mac_dinh or them is None:
            try:
                goc = doc(TEP_DAP_AN_MAC_DINH)
            except Exception:  # noqa: BLE001
                goc = None
        if goc is None and them is None:
            return None
        gop = {"nguong_iou": (them or goc).get("nguong_iou", NGUONG_IOU_DUNG), "anh": {}}
        for d in (goc, them):
            if d is not None:
                gop["anh"].update(d["anh"])
        return cls(gop)

    def tim(self, du_lieu_anh: bytes | None, ten: str) -> dict | None:
        if du_lieu_anh is not None:
            v = self.theo_md5.get(hashlib.md5(du_lieu_anh).hexdigest())
            if v is not None:
                return v
        return self.theo_ten.get(Path(ten.replace("\\", "/")).name)


def iou_tu_giac(q1, q2, cao: int, rong: int) -> float:
    """IoU hai tứ giác (cho phép góc nằm ngoài ảnh), tính trên lưới thu nhỏ 600 px."""
    s = 600.0 / max(cao, rong)
    dem = int(0.6 * 600)
    h, w = int(cao * s) + 2 * dem, int(rong * s) + 2 * dem

    def mat_na(q):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(np.asarray(q, np.float64) * s + dem).astype(np.int32)], 1)
        return m

    a, b = mat_na(q1), mat_na(q2)
    hop = int(np.count_nonzero(a | b))
    return float(np.count_nonzero(a & b)) / hop if hop else 0.0


def cham_mot_anh(kq: KetQuaAnh, muc: dict, nguong: float = NGUONG_IOU_DUNG) -> DanhGia:
    """Ảnh ĐÚNG khi mỗi tờ trong đáp án có một khung app với IoU >= ngưỡng và app không tìm thừa tờ.

    Đáp án chỉ đánh các tờ nhìn thấy trọn vẹn; tờ nằm dưới bị che mà app tách ra (khung_bi_che) là
    đúng ý đồ nên không bị tính là thừa.
    """
    cao, rong = kq.kich_thuoc
    dap = [[[x * rong, y * cao] for x, y in q] for q in muc.get("to", [])]
    bo = muc.get("bo", "")
    if kq.loi or not kq.khung_goc:
        return DanhGia(len(dap), 0, [0.0] * len(dap), 0, False, "lỗi xử lý" if kq.loi else "không có khung", bo)
    bang = [[iou_tu_giac(g, d, cao, rong) for d in kq.khung_goc] for g in dap]
    iou_to = [max(h) if h else 0.0 for h in bang]
    bi_che = kq.khung_bi_che or [False] * len(kq.khung_goc)
    thua = sum(1 for j in range(len(kq.khung_goc))
               if not bi_che[j] and max((bang[i][j] for i in range(len(dap))), default=0) < 0.5)
    ly_do = []
    lech = [i + 1 for i, v in enumerate(iou_to) if v < nguong]
    if lech:
        ly_do.append("khung lệch/thiếu tờ " + ", ".join(map(str, lech)))
    if thua:
        ly_do.append(f"thừa {thua} tờ")
    return DanhGia(len(dap), len(kq.khung_goc), iou_to, thua, not ly_do, "; ".join(ly_do) or "khớp đáp án", bo)


def ve_dap_an(kq: KetQuaAnh, muc: dict) -> None:
    """Vẽ viền đáp án (xanh lá, mảnh) lên ảnh gốc có khung để thấy khung app lệch ở đâu."""
    if kq.anh_khung is None:
        return
    h, w = kq.anh_khung.shape[:2]
    day = max(1, int(round(max(h, w) / 500)))
    for q in muc.get("to", []):
        p = np.round(np.asarray(q, np.float64) * [w, h]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(kq.anh_khung, [p], True, (60, 220, 60), day, cv2.LINE_AA)


BO_TU_DUYET = "Ảnh bạn xác nhận"
BO_UOC_LUONG = "App tự chấm (ước lượng)"


def tong_ket(ds: list[KetQuaAnh]) -> dict:
    """Tổng hợp tỉ lệ đúng. Hai con số để RIÊNG, không cộng vào nhau:

    - so_anh/so_dung/ti_le/iou_tb: ảnh có đáp án, đây là tỉ lệ đúng thật;
    - uoc: ảnh không có đáp án, app tự chấm (kèm phần người dùng sửa); chỉ là ước lượng.
    """
    co = [kq.danh_gia for kq in ds if kq.danh_gia is not None]
    theo_bo: dict[str, list[DanhGia]] = {}
    for d in co:
        theo_bo.setdefault(d.bo or "Khác", []).append(d)

    def gom(lst):
        n = len(lst)
        dung = sum(1 for d in lst if d.dung)
        ious = [v for d in lst for v in d.iou_tung_to]
        return {"so_anh": n, "so_dung": dung, "ti_le": (100.0 * dung / n) if n else 0.0,
                "iou_tb": float(np.mean(ious)) if ious else 0.0}

    kq = gom(co)
    kq["tong_anh"] = len(ds)
    kq["khong_dap_an"] = len(ds) - len(co)
    kq["theo_bo"] = {b: gom(v) for b, v in sorted(theo_bo.items())}
    uoc = [k for k in ds if k.danh_gia is None]
    dung = sum(1 for k in uoc if k.ket_luan)
    kq["uoc"] = {"so_anh": len(uoc), "so_dung": dung, "ti_le": 100.0 * dung / len(uoc) if uoc else 0.0,
                 "da_sua": sum(1 for k in uoc if k.duyet is not None and k.duyet != k.uoc_luong)}
    # app tự chấm có đáng tin không: so với đáp án trên chính các ảnh có đáp án
    kq["tu_cham_khop"] = sum(1 for k in ds if k.danh_gia is not None and k.uoc_luong == k.danh_gia.dung)
    return kq


def xuat_dap_an(ds: list[KetQuaAnh], dap_an: "DapAn | None" = None) -> bytes:
    """Tệp đáp án mới = đáp án đang dùng + các ảnh NGƯỜI DÙNG xác nhận ĐÚNG (lấy khung app làm đáp án).

    Ảnh app tự chấm ĐÚNG không được ghi vào: lấy khung của app làm đáp án cho chính app thì lần sau luôn 100%.
    Muốn có đáp án cho ảnh mới thì đánh góc bằng danh_dau_dap_an.html.
    """
    anh = dict(dap_an.theo_md5) if dap_an is not None else {}
    for kq in ds:
        if kq.duyet is True and kq.danh_gia is None and kq.md5 and kq.khung_goc and kq.kich_thuoc[0]:
            cao, rong = kq.kich_thuoc
            anh[kq.md5] = {"ten": Path(kq.ten.replace("\\", "/")).name, "bo": BO_TU_DUYET,
                           "to": [[[round(x / rong, 5), round(y / cao, 5)] for x, y in q] for q in kq.khung_goc]}
    du_lieu = {"mo_ta": "Đáp án 4 góc từng tờ (tọa độ chuẩn hóa 0-1 theo ảnh đã xoay EXIF), khóa = md5 nội dung tệp ảnh",
               "nguong_iou": dap_an.nguong if dap_an is not None else NGUONG_IOU_DUNG, "anh": anh}
    return json.dumps(du_lieu, ensure_ascii=False).encode("utf-8")


# ------------------------------------------------------------------ xuất tệp
def _anh_excel(anh: np.ndarray, cao_hien_thi: int, cao_luu_toi_da: int, chat_luong: int = 85) -> XLImage:
    """Ảnh cho Excel: LƯU ở độ phân giải cao (tối đa cao_luu_toi_da px) nhưng HIỂN THỊ cao cao_hien_thi px.

    Trước đây ảnh bị thu hẳn xuống cỡ ô (~260 px) nên một trang A4 chỉ còn vài trăm điểm ảnh,
    chữ nhòe và phóng to trong Excel cũng không nét lại. Giờ ô vẫn gọn như cũ, còn khi phóng to
    (hoặc bấm chuột phải > Lưu ảnh) thì chữ vẫn đọc được.
    """
    a3 = anh if anh.ndim == 3 else cv2.cvtColor(anh, cv2.COLOR_GRAY2BGR)
    h, w = a3.shape[:2]
    if h > cao_luu_toi_da:
        he_so = cao_luu_toi_da / float(h)
        a3 = cv2.resize(a3, (max(1, int(round(w * he_so))), cao_luu_toi_da), interpolation=cv2.INTER_AREA)
    ok, b = cv2.imencode(".jpg", a3, [cv2.IMWRITE_JPEG_QUALITY, chat_luong])
    if not ok:
        raise ValueError("không mã hóa được ảnh")
    xi = XLImage(io.BytesIO(b.tobytes()))
    xi.height = cao_hien_thi
    xi.width = max(1, int(round(w * cao_hien_thi / float(h))))
    return xi


def ghep_ngang(cac_anh: list[np.ndarray], cao: int = 600, khe: int = 16) -> np.ndarray:
    """Ghép các tờ thành một dải ngang cùng chiều cao, ngăn bằng khe xám (để xem nhanh nhiều tờ một lúc)."""
    hang = []
    for a in cac_anh:
        a3 = a if a.ndim == 3 else cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        he_so = cao / float(a3.shape[0])
        a3 = cv2.resize(a3, (max(1, int(round(a3.shape[1] * he_so))), cao), interpolation=cv2.INTER_AREA)
        a3 = cv2.copyMakeBorder(a3, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(150, 150, 150))
        if hang:
            hang.append(np.full((a3.shape[0], khe, 3), 225, np.uint8))
        hang.append(a3)
    return np.hstack(hang) if hang else np.full((cao, cao, 3), 255, np.uint8)


def tao_excel(ds: list[KetQuaAnh], cao_anh_px: int = 260, cao_luu_px: int = 1400) -> bytes:
    """Trang "KetQua": một dòng mỗi ảnh (đánh giá theo đáp án, ảnh gốc có khung, các tờ tách ra).
    Trang "TongKet": tỉ lệ đúng tổng và theo từng bộ ảnh.

    cao_anh_px: chiều cao ảnh hiển thị trong ô; cao_luu_px: chiều cao ảnh thật được lưu trong tệp
    (càng lớn chữ càng nét khi phóng to, nhưng tệp càng nặng).
    """
    tk = tong_ket(ds)
    wb = Workbook()
    ws = wb.active
    ws.title = "KetQua"
    vien = Side(style="thin", color="BBBBBB")
    xanh, do = "C6EFCE", "FFC7CE"

    # dòng 1: tổng kết ngay trên đầu bảng
    phan = []
    if tk["so_anh"]:
        phan.append(f"TỈ LỆ ĐÚNG THEO ĐÁP ÁN: {tk['so_dung']}/{tk['so_anh']} ảnh = {tk['ti_le']:.1f}% "
                    f"(IoU tb {tk['iou_tb']:.3f})")
    if tk["uoc"]["so_anh"]:
        u = tk["uoc"]
        phan.append(f"APP TỰ CHẤM (ước lượng): {u['so_dung']}/{u['so_anh']} ảnh = {u['ti_le']:.1f}%"
                    + (f", bạn sửa {u['da_sua']} ảnh" if u["da_sua"] else ""))
    tom_tat = "   ·   ".join(phan) or "Không có ảnh nào."
    ws.cell(1, 1, tom_tat)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=9)
    ws.cell(1, 1).font = Font(bold=True, size=14, color="1F3864")
    ws.cell(1, 1).alignment = Alignment(vertical="center")
    ws.row_dimensions[1].height = 30

    tieu_de = ["STT", "Tên ảnh", "Đánh giá", "IoU thấp nhất", "Số tờ\n(app / đáp án)",
               "Ảnh gốc (khung app)", "Ảnh kết quả (các tờ tách ra)", "Lý do", "Ghi chú"]
    for c, t in enumerate(tieu_de, start=1):
        o = ws.cell(2, c, t)
        o.font = Font(bold=True, color="FFFFFF")
        o.fill = PatternFill("solid", fgColor="2F5597")
        o.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[2].height = 32
    ws.freeze_panes = "A3"
    do_rong_kq = 40
    for i, kq in enumerate(ds, start=1):
        dong = i + 2
        if kq.loi:
            ghi_chu = "Lỗi: " + kq.loi
        else:
            phan = [f"Tờ {j + 1}: {t.ghi_chu}" for j, t in enumerate(kq.cac_to) if t.ghi_chu]
            if kq.tu_dong_tim_thay == 0:
                phan.insert(0, "không tự tìm thấy tờ nào, dùng khung một tài liệu: nên kiểm tra")
            ghi_chu = "\n".join(phan)
        dg = kq.danh_gia
        ws.cell(dong, 1, i)
        ws.cell(dong, 2, kq.ten)
        if dg is None:
            da_sua = kq.duyet is not None and kq.duyet != kq.uoc_luong
            ws.cell(dong, 3, ("ĐÚNG" if kq.ket_luan else "SAI") + ("\n(bạn sửa)" if da_sua else "\n(app tự chấm)"))
            ws.cell(dong, 5, f"{len(kq.cac_to)} / –")
            ws.cell(dong, 8, "bạn sửa lại" if da_sua else kq.ly_do_uoc_luong)
            mau = xanh if kq.ket_luan else do
        else:
            ws.cell(dong, 3, "ĐÚNG" if dg.dung else "SAI")
            ws.cell(dong, 4, round(dg.iou_thap_nhat, 3))
            ws.cell(dong, 4).number_format = "0.000"
            ws.cell(dong, 5, f"{dg.so_to_app} / {dg.so_to_dap_an}")
            ws.cell(dong, 8, dg.ly_do)
            mau = xanh if dg.dung else do
        ws.cell(dong, 3).fill = PatternFill("solid", fgColor=mau)
        ws.cell(dong, 3).font = Font(bold=True)
        ws.cell(dong, 9, ghi_chu)
        for c in range(1, 10):
            o = ws.cell(dong, c)
            o.alignment = Alignment(vertical="center", horizontal="center" if c in (1, 3, 4, 5) else "left",
                                    wrap_text=True)
            o.border = Border(left=vien, right=vien, top=vien, bottom=vien)
        ws.row_dimensions[dong].height = cao_anh_px * 0.75 + 8  # điểm = px * 0.75
        if kq.anh_khung is not None:
            ws.add_image(_anh_excel(kq.anh_khung, cao_anh_px, min(cao_luu_px, 900), 80), f"F{dong}")
        if kq.cac_to:
            cao_dai = min(cao_luu_px, max(t.anh.shape[0] for t in kq.cac_to))
            dai = ghep_ngang([t.anh for t in kq.cac_to], cao=cao_dai, khe=max(8, cao_dai // 40))
            ws.add_image(_anh_excel(dai, cao_anh_px, cao_luu_px), f"G{dong}")
            rong_px = int(round(dai.shape[1] * cao_anh_px / dai.shape[0]))
            do_rong_kq = max(do_rong_kq, rong_px / 7.0 + 2)
    for cot, rong in zip("ABCDEFGHI", [6, 26, 14, 10, 11, cao_anh_px * 1.4 / 7.0 + 2, min(255, do_rong_kq), 26, 36]):
        ws.column_dimensions[cot].width = rong
    ws.auto_filter.ref = f"A2:I{len(ds) + 2}"
    # in / xuất PDF: khổ ngang, vừa một trang theo chiều ngang
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True

    # trang tổng kết
    w2 = wb.create_sheet("TongKet")
    w2.append(["Bộ ảnh", "Số ảnh có đáp án", "Số ảnh đúng", "Tỉ lệ đúng (%)", "IoU trung bình"])
    for o in w2[1]:
        o.font = Font(bold=True, color="FFFFFF")
        o.fill = PatternFill("solid", fgColor="2F5597")
    for bo, v in tk["theo_bo"].items():
        w2.append([bo, v["so_anh"], v["so_dung"], round(v["ti_le"], 1),
                   round(v["iou_tb"], 3) if v["iou_tb"] is not None else "–"])
    w2.append(["TỔNG (theo đáp án)", tk["so_anh"], tk["so_dung"], round(tk["ti_le"], 1) if tk["so_anh"] else "–",
               round(tk["iou_tb"], 3) if tk["so_anh"] else "–"])
    for o in w2[w2.max_row]:
        o.font = Font(bold=True)
    w2.append([])
    u = tk["uoc"]
    w2.append([BO_UOC_LUONG, u["so_anh"], u["so_dung"], round(u["ti_le"], 1) if u["so_anh"] else "–", "–"])
    w2.append(["Trong đó bạn sửa", u["da_sua"]])
    if tk["so_anh"]:
        w2.append(["Tự chấm khớp đáp án (trên ảnh có đáp án)", tk["so_anh"], tk["tu_cham_khop"],
                   round(100.0 * tk["tu_cham_khop"] / tk["so_anh"], 1)])
    w2.append(["App tự chấm chỉ là ước lượng (ảnh không có đáp án), không dùng làm tỉ lệ đúng chính thức."])
    w2.append([f"Quy tắc: ảnh ĐÚNG khi mỗi tờ trong đáp án có khung app trùng với IoU ≥ {NGUONG_IOU_DUNG:g} "
               "và app không tìm thừa tờ (tờ nằm dưới bị che không tính là thừa)."])
    for cot, rong in zip("ABCDE", [36, 18, 14, 16, 16]):
        w2.column_dimensions[cot].width = rong
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _ten_an_toan(ten: str) -> str:
    goc = Path(ten).stem or "anh"
    return "".join(ch if ch.isalnum() or ch in " ._-" else "_" for ch in goc).strip() or "anh"


def tao_zip(ds: list[KetQuaAnh], excel: bytes | None = None, chat_luong_jpg: int = 92) -> bytes:
    """ZIP: mỗi ảnh gốc một thư mục (ảnh có khung + từng tờ đủ độ phân giải), kèm bảng Excel nếu có."""
    buf = io.BytesIO()
    da_dung: set[str] = set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        if excel is not None:
            z.writestr("ket_qua.xlsx", excel)
        for i, kq in enumerate(ds, start=1):
            thu_muc = f"{i:03d}_{_ten_an_toan(kq.ten)}"
            while thu_muc in da_dung:
                thu_muc += "_"
            da_dung.add(thu_muc)
            if kq.anh_khung is not None:
                ok, b = cv2.imencode(".jpg", kq.anh_khung, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    z.writestr(f"{thu_muc}/anh_goc_khung.jpg", b.tobytes())
            for j, t in enumerate(kq.cac_to, start=1):
                ok, b = cv2.imencode(".jpg", t.anh, [cv2.IMWRITE_JPEG_QUALITY, chat_luong_jpg])
                if ok:
                    z.writestr(f"{thu_muc}/to_{j}.jpg", b.tobytes())
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description="Tách và làm sạch tài liệu cho cả thư mục ảnh.")
    ap.add_argument("thu_muc")
    ap.add_argument("excel")
    ap.add_argument("--zip", dest="tep_zip")
    ap.add_argument("--che-do", default="scan", choices=["scan", "mau", "xam", "den_trang", "goc"])
    ap.add_argument("--dap-an", default=None, help="tệp đáp án JSON (mặc định dap_an_goc.json cạnh mã nguồn)")
    ts = ap.parse_args()
    dap_an = DapAn.nap(ts.dap_an)
    cac_tep = sorted(p for p in Path(ts.thu_muc).rglob("*") if p.is_file() and p.suffix.lower() in DUOI_ANH)
    ds = []
    for k, p in enumerate(cac_tep, start=1):
        raw = p.read_bytes()
        anh = doc_anh_tu_bytes(raw)
        kq = xu_ly_mot_anh(anh, p.name, ts.che_do) if anh is not None else KetQuaAnh(p.name, loi="không đọc được ảnh", uoc_luong=False)
        kq.md5 = hashlib.md5(raw).hexdigest()
        muc = dap_an.tim(raw, p.name) if dap_an is not None else None
        if muc is not None:
            kq.danh_gia = cham_mot_anh(kq, muc, dap_an.nguong)
            ve_dap_an(kq, muc)
        print(f"[{k}/{len(cac_tep)}] {p.name}: {len(kq.cac_to)} tờ" + (f" (lỗi: {kq.loi})" if kq.loi else ""))
        ds.append(kq)
    tk = tong_ket(ds)
    if tk["so_anh"]:
        print(f"Tỉ lệ đúng: {tk['so_dung']}/{tk['so_anh']} = {tk['ti_le']:.1f}%  (IoU tb {tk['iou_tb']:.3f})")
        print(f"Độ tin cậy của phần tự chấm: khớp đáp án ở {tk['tu_cham_khop']}/{tk['so_anh']} ảnh")
    u = tk["uoc"]
    if u["so_anh"]:
        print(f"App tự chấm (ước lượng, ảnh không có đáp án): {u['so_dung']}/{u['so_anh']} = {u['ti_le']:.1f}%")
    excel = tao_excel(ds)
    Path(ts.excel).write_bytes(excel)
    if ts.tep_zip:
        Path(ts.tep_zip).write_bytes(tao_zip(ds, excel))


if __name__ == "__main__":
    main()