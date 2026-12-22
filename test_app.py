"""Kiểm thử tự động. Chạy từ thư mục dự án:  python -m pip install pytest  rồi  python -m pytest test_app.py -q"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import hang_loat as hl
import kiem_thu_anh_sang as kt
import luu_tru
from cai_thien_anh import CauHinhCaiThien, anh_kieu_scan, cai_thien_chat_luong_tai_lieu
from nan_dong_chu import nan_thang_dong_chu
from tim_goc_giay import giai_ma_anh, phat_hien_4_goc

APP = str(Path(__file__).with_name("app.py"))


@pytest.fixture(autouse=True)
def thu_muc_tam(tmp_path, monkeypatch):
    monkeypatch.setenv("THU_MUC_LUU", str(tmp_path / "luu"))
    return tmp_path / "luu"


@pytest.fixture(scope="module")
def anh_chup():
    return kt.tao_anh_chup()


def _jpg(anh) -> bytes:
    return cv2.imencode(".jpg", anh)[1].tobytes()


def _mo_app(du_lieu: bytes, ten="don_xin.jpg", loai="image/jpeg") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180).run()
    at.file_uploader[0].upload(ten, du_lieu, loai)
    return at.run()


# ---------------------------------------------------------------- xử lý ảnh
@pytest.mark.parametrize("muc", [0.65, 0.5])
def test_bong_do_khong_lam_mat_chu(muc):
    trang = kt.tao_trang()
    s = np.ones(trang.shape[:2], np.float32)
    s[900:] = muc
    bong = (trang * cv2.GaussianBlur(s, (0, 0), 25)[..., None]).astype(np.uint8)
    dem = lambda a: int((a[950:] < 128).sum())  # noqa: E731
    assert dem(anh_kieu_scan(bong)) > 0.8 * dem(anh_kieu_scan(trang))


def test_nen_ban_van_duoc_lam_trang():
    trang, m = kt.tao_trang(), None
    m = np.zeros(trang.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.int32([[0, 0], [85, 0], [0, 1754]])], 1)
    trang[m > 0] = (70, 75, 80)
    assert (anh_kieu_scan(trang)[m > 0] < 200).mean() < 0.05


def test_tuong_phan(anh_chup):
    lech = [cai_thien_chat_luong_tai_lieu(anh_chup, CauHinhCaiThien("mau", tuong_phan=t)).std() for t in (-60, 0, 60)]
    assert lech[0] < lech[1] < lech[2]


@pytest.mark.parametrize("dinh_dang", ["JPEG", "PNG", "WEBP", "BMP", "TIFF", "HEIF"])
def test_doc_duoc_dinh_dang(dinh_dang, anh_chup):
    if dinh_dang == "HEIF":
        pytest.importorskip("pillow_heif")
    f = io.BytesIO()
    Image.fromarray(anh_chup[:, :, ::-1]).save(f, dinh_dang)
    assert giai_ma_anh(f.getvalue()).shape == anh_chup.shape


def test_tim_dung_goc(anh_chup):
    kq = hl.xu_ly_mot_anh(anh_chup)
    assert hl.cham_mot_anh(kq, {"to": [(kt.GOC / np.float32([kt.RONG, kt.CAO])).tolist()]}).dung


def test_tu_cham_nhan_ra_khung_sai(anh_chup):
    dung = [(kt.GOC.tolist(), None)]
    nua = kt.GOC.copy()
    nua[2:, 1] -= 900  # khung cắt mất nửa dưới trang
    assert hl.tu_cham(anh_chup, dung)[0]
    ok, ly_do = hl.tu_cham(anh_chup, [(nua.tolist(), None)])
    assert not ok and "ngoài khung còn giấy trắng" in ly_do


def test_anh_tu_cham_khong_thanh_dap_an(anh_chup):
    kq = hl.xu_ly_mot_anh(anh_chup, "a.jpg")
    kq.md5 = "x"
    assert kq.ket_luan is True and b'"x"' not in hl.xuat_dap_an([kq])


def test_nen_da_van_sang_va_giay_bi_cat_goc():
    """Tờ giấy chụp xiên, hai góc nằm ngoài ảnh, trên nền đá có vân sáng gần bằng giấy."""
    rng = np.random.default_rng(3)
    W, H = 1460, 1350
    goc = np.float32([[545, 165], [1100, 310], [700, 1455], [-85, 945]])
    trang = kt.tao_trang()
    h, w = trang.shape[:2]
    van = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 7)
    van = np.clip(van / van.std() * 38 + 105, 0, 215)
    da = np.dstack([van * 0.72, van, van * 0.92]).astype(np.uint8)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), goc)
    m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H)) > 127
    da[m] = (cv2.warpPerspective(trang, M, (W, H), flags=cv2.INTER_AREA) * np.float32([0.84, 0.86, 0.75])).astype(np.uint8)[m]
    kq = phat_hien_4_goc(da)
    assert hl.iou_tu_giac(kq.bon_goc, goc, H, W) > 0.9


def test_trang_bi_chem_doi_duoc_ghep_lai(anh_chup):
    """Hai mảnh của cùng một trang (cắt theo dòng chữ) phải thành một tờ; hai tờ thật thì giữ nguyên."""
    from tim_goc_giay import TaiLieuPhatHien, _ghep_manh_cua_mot_trang

    def to(q):
        return TaiLieuPhatHien([[float(x), float(y)] for x, y in q], 0.2, 0.8, 1.0, 0.8)

    a, b, c, d = kt.GOC
    trai, phai = a + (d - a) * 0.4, b + (c - b) * 0.4
    kq = _ghep_manh_cua_mot_trang(anh_chup, [to([a, b, phai, trai]), to([trai, phai, c, d])])
    assert len(kq) == 1 and hl.iou_tu_giac(kq[0].bon_goc, kt.GOC, kt.CAO, kt.RONG) > 0.95

    hai = anh_chup.copy()
    khe = np.int32([trai, phai, phai + (c - b) * 0.05, trai + (d - a) * 0.05])
    cv2.fillPoly(hai, [khe], (60, 85, 110))  # khe nền thật giữa hai tờ
    ds = [to([a, b, phai, trai]), to([khe[3], khe[2], c, d])]
    assert len(_ghep_manh_cua_mot_trang(hai, ds)) == 2


def test_app_mot_to_dung_khung_cua_bo_do_nhieu_to(anh_chup, monkeypatch):
    """Bộ dò nhiều tờ tìm được đúng 1 tờ mà bộ dò một tờ bó tay: app phải dùng tờ đó, không lấy cả ảnh."""
    import tim_goc_giay as t

    that = t.phat_hien_4_goc
    monkeypatch.setattr(t, "phat_hien_nhieu_tai_lieu", lambda *_a, **_k: [
        t.TaiLieuPhatHien([[float(x), float(y)] for x, y in kt.GOC], 0.5, 1.0, 1.0, 0.95)])
    monkeypatch.setattr(t, "phat_hien_4_goc", lambda anh, *a, **k: __import__("dataclasses").replace(
        that(anh, *a, **k), phuong_phap="toan_bo_anh", can_chinh_thu_cong=True,
        bon_goc=[[0.0, 0.0], [1799.0, 0.0], [1799.0, 2399.0], [0.0, 2399.0]]))
    at = _mo_app(_jpg(anh_chup))
    assert not at.exception and at.session_state["manual_corners"][0][0] == float(kt.GOC[0][0])


def test_scan_chu_nho_van_dam_khi_vai_soc_lot_vao_khung():
    """Nền tối đậm lọt vào khung không được làm chữ nhỏ, mờ bị nhạt đi."""
    trang = cv2.resize(kt.tao_trang(), (560, 792), interpolation=cv2.INTER_AREA)
    trang = cv2.GaussianBlur(trang, (0, 0), 0.9)
    y = np.arange(690, 792)
    trang[y] = np.where((y // 4 % 2)[:, None, None], 20, 170)
    scan = anh_kieu_scan(cv2.resize(trang, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC))
    chu = scan[200:1600]
    assert np.percentile(chu[chu < 200], 25) < 40


def test_khong_lat_180_khi_chua_cat_duoc_giay(anh_chup):
    nguoc = cv2.rotate(kt.tao_trang(), cv2.ROTATE_180)
    assert nan_thang_dong_chu(nguoc).xoay_chieu == 180
    assert nan_thang_dong_chu(nguoc, cho_lat_180=False).xoay_chieu == 0


# ---------------------------------------------------------------- lưu trữ, PDF
def test_pdf_nhieu_trang_va_loi():
    trang = np.full((200, 150), 255, np.uint8)
    pdf = luu_tru.tao_pdf([trang, np.dstack([trang] * 3)])
    assert pdf.startswith(b"%PDF") and b"/Count 2" in pdf
    with pytest.raises(luu_tru.LoiTaoPDF):
        luu_tru.tao_pdf([])


def test_ten_an_toan():
    assert luu_tru.ten_an_toan("../../Đơn xin: nghỉ?.jpg") == "Đơn_xin__nghỉ"
    assert luu_tru.ten_an_toan("...") == "anh"


# ---------------------------------------------------------------- giao diện
def test_app_tu_luu_va_co_thanh_tuong_phan(anh_chup, thu_muc_tam):
    at = _mo_app(_jpg(anh_chup))
    assert not at.exception and not at.error
    jpg, pdf = next(thu_muc_tam.rglob("scan.jpg")), next(thu_muc_tam.rglob("scan.pdf"))
    truoc = jpg.read_bytes()
    assert pdf.read_bytes().startswith(b"%PDF")
    next(s for s in at.slider if s.label == "Tương phản").set_value(60)
    at.run()
    assert not at.exception and jpg.read_bytes() != truoc
    assert len(list(thu_muc_tam.rglob("*.jpg"))) == 1  # ghi đè, không sinh tệp mới


def test_app_do_lai_khi_bo_do_doi_phien_ban(anh_chup, monkeypatch):
    import tim_goc_giay

    at = _mo_app(_jpg(anh_chup))
    at.session_state["manual_corners"] = [[0.0, 0.0], [1799.0, 0.0], [1799.0, 2399.0], [0.0, 2399.0]]  # góc của bản cũ
    monkeypatch.setattr(tim_goc_giay, "PHIEN_BAN_DO_GOC", "thu")
    at.run()
    assert not at.exception and at.session_state["manual_corners"][0][0] > 200


def test_app_tat_tu_luu(anh_chup, thu_muc_tam):
    at = AppTest.from_file(APP, default_timeout=180).run()
    next(t for t in at.toggle if t.label.startswith("Tự lưu")).set_value(False)
    at.file_uploader[0].upload("a.jpg", _jpg(anh_chup), "image/jpeg")
    at.run()
    assert not at.exception and not list(thu_muc_tam.rglob("*.jpg"))


def test_app_pdf_loi_van_tai_duoc_anh(anh_chup, monkeypatch):
    luu_goc = Image.Image.save

    def hong(self, fp, format=None, **k):
        if format == "PDF":
            raise OSError("giả lập lỗi ghi PDF")
        return luu_goc(self, fp, format, **k)

    monkeypatch.setattr(Image.Image, "save", hong)
    at = _mo_app(_jpg(anh_chup))
    assert not at.exception
    assert any("Không tạo được PDF" in e.value for e in at.error)
    assert "📥 Tải JPG" in [d.label for d in at.get("download_button")]
    assert "giả lập lỗi ghi PDF" in luu_tru.doc_nhat_ky()


def test_app_tep_hong():
    at = _mo_app(b"khong phai anh", "hong.jpg")
    assert not at.exception and any("hong.jpg" in e.value for e in at.error)
    assert "hong.jpg" in luu_tru.doc_nhat_ky()


def test_app_khong_thay_tai_lieu():
    at = _mo_app(_jpg(np.full((1200, 900, 3), 128, np.uint8)))
    assert not at.exception and any("Không phát hiện được mép tài liệu" in w.value for w in at.warning)


def test_app_khong_ghi_duoc_thu_muc(anh_chup, monkeypatch, tmp_path):
    chan = tmp_path / "la_tep"
    chan.write_text("x")
    monkeypatch.setenv("THU_MUC_LUU", str(chan))
    at = _mo_app(_jpg(anh_chup))
    assert not at.exception and any("Không lưu được" in w.value for w in at.warning)


def test_app_hang_loat_tu_luu(anh_chup, thu_muc_tam):
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["che_do_lam_viec"] = "Hàng loạt (nhiều ảnh / thư mục)"
    at.session_state["hl_thu_muc"] = False
    at.run()
    tep = next(u for u in at.file_uploader if u.label == "Chọn nhiều ảnh")
    tep.upload("a.jpg", _jpg(anh_chup), "image/jpeg")
    tep.upload("hong.jpg", b"x", "image/jpeg")
    at.run()
    next(b for b in at.button if b.label.startswith("▶️ Chạy")).click()
    at.run()
    assert not at.exception
    noi = next(thu_muc_tam.glob("hang_loat_*"))
    assert (noi / "ket_qua.xlsx").is_file() and list(noi.rglob("to_1.jpg"))
    # không phải bấm duyệt: app tự chấm 1 đúng, 1 sai; gạt "Chấm nhầm" thì tỉ lệ đổi theo
    ds = at.session_state["hl_ket_qua"][1]
    uoc = hl.tong_ket(ds)["uoc"]
    assert (uoc["so_dung"], uoc["so_anh"]) == (1, 2)
    assert not any("Đúng" in b.label for b in at.button)
    next(t for t in at.toggle if t.label == "Chấm nhầm").set_value(True)
    at.run()
    assert not at.exception and hl.tong_ket(at.session_state["hl_ket_qua"][1])["uoc"]["so_dung"] == 0
    assert "hong.jpg" in luu_tru.doc_nhat_ky()


@pytest.mark.parametrize("so,kho", [(127, False), (74 + 512, False), (14, False), (55, False), (47, False), (22, False), (3, False), (3006, False), (5011, False),
                                    (0, True), (1, True), (4, True), (7, True), (8, True), (9, True)])
def test_do_goc_nhieu_tinh_huong(so, kho):
    """Mỗi ảnh là một tình huống từng dò sai: tờ đè nhau, chụp sát, trắng trên trắng, trang có hình, vở kẻ, hóa đơn..."""
    import kiem_thu_tong_hop as kth

    yeu_to, anh, dap = kth.tao_ca(so, kho)
    dung, iou, ly_do, _ = kth.cham(anh, dap)
    assert dung, f"{yeu_to}: {ly_do} (IoU {iou:.2f})"