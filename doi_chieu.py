"""Đối chiếu kết quả Gemini với Tesseract theo từng dòng để tự đánh dấu chỗ nghi ngờ.

Không cần nhãn: hai engine sai theo kiểu khác nhau (Tesseract sai dấu/ký tự rác,
Gemini đôi khi "tự sửa" hoặc bịa chữ), nên chỗ hai bên KHÁC nhau là chỗ cần xem lại.
Chỗ hai bên giống nhau chưa chắc đã đúng, nhưng xác suất sai thấp hơn nhiều.

Cách ghép dòng:
1. Chuẩn hóa (NFC, chữ thường, bỏ dấu câu, GIỮ dấu tiếng Việt).
2. Mỗi dòng Gemini được so với 1-3 dòng Tesseract liền nhau (Tesseract hay tách một dòng dài thành nhiều dòng).
3. Ghép tham lam theo độ giống cao nhất, mỗi dòng Tesseract chỉ dùng một lần
   (không phụ thuộc thứ tự, nên vẫn ghép được khi Tesseract đảo thứ tự dòng).
4. Trong mỗi cặp, so từng từ để chỉ ra đúng chữ khác nhau.
"""
from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Sequence

import cv2
import numpy as np

# ---------------------------------------------------------------- mức đánh dấu
KHOP = "khop"
LECH_NHE = "lech_nhe"
KHAC_NHIEU = "khac_nhieu"
CHI_GEMINI = "chi_gemini"
CHI_TESS = "chi_tesseract"
NHIEU = "nhieu"
TRONG = "trong"

NHAN_MUC = {
    KHOP: "Khớp",
    LECH_NHE: "Lệch vài chữ",
    KHAC_NHIEU: "Khác nhiều",
    CHI_GEMINI: "Chỉ Gemini đọc ra",
    CHI_TESS: "Chỉ Tesseract đọc ra",
    NHIEU: "Nhiễu Tesseract",
    TRONG: "",
}
MUC_NGHI_NGO = (LECH_NHE, KHAC_NHIEU, CHI_GEMINI, CHI_TESS)

# Màu nền (hex, dùng cho HTML và Excel)
MAU_NEN = {
    KHOP: "FFFFFF",
    LECH_NHE: "FEF3C7",    # vàng nhạt
    KHAC_NHIEU: "FED7AA",  # cam
    CHI_GEMINI: "FECACA",  # đỏ nhạt: Gemini có thể bịa, hoặc Tesseract bỏ sót
    CHI_TESS: "DDD6FE",    # tím nhạt: Gemini có thể bỏ sót
    NHIEU: "F1F5F9",
    TRONG: "FFFFFF",
}
MAU_CHU_KHAC = "B91C1C"  # chữ khác nhau giữa hai bên

# Màu khung trên ảnh (BGR cho OpenCV)
MAU_KHUNG_BGR = {
    KHOP: (90, 170, 60),
    LECH_NHE: (0, 180, 245),
    KHAC_NHIEU: (0, 110, 255),
    CHI_TESS: (200, 70, 150),
}

NGUONG_LECH_NHE = 0.75      # độ giống >= mức này: chỉ lệch vài chữ
NGUONG_GHEP_TOI_THIEU = 0.45  # dưới mức này coi như không có dòng tương ứng
SO_DONG_GOP_TOI_DA = 3
NGUONG_PHU_MANH = 0.7       # mảnh Tesseract lẻ có >= 70% ký tự nằm trong một dòng Gemini thì gắn vào dòng đó
DO_DAI_MANH_TOI_THIEU = 10  # mảnh ngắn hơn (ký tự, không tính khoảng trắng) thì không gắn theo cách trên
DO_DAI_NHIEU = 3            # dòng Tesseract lẻ loi, ngắn hơn mức này (ký tự) coi là nhiễu


# ---------------------------------------------------------------- dữ liệu
@dataclass
class DongDoiChieu:
    stt: int
    muc: str
    gemini: str
    tesseract: str
    chi_so_tess: list[int] = field(default_factory=list)
    do_giong: float | None = None          # 0..1
    tu_gemini: list[tuple[str, bool]] = field(default_factory=list)  # (từ, có khác không)
    tu_tess: list[tuple[str, bool]] = field(default_factory=list)
    hop: list[list[int]] = field(default_factory=list)  # [x1, y1, x2, y2] của từng dòng Tesseract đã ghép

    @property
    def nghi_ngo(self) -> bool:
        return self.muc in MUC_NGHI_NGO

    @property
    def nhan(self) -> str:
        return NHAN_MUC.get(self.muc, self.muc)

    def sang_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- tiện ích
def chuan_hoa(text: str) -> str:
    """NFC, chữ thường, bỏ dấu câu nhưng giữ dấu tiếng Việt."""
    text = unicodedata.normalize("NFC", text or "").lower()
    text = re.sub(r"[^\w\s]|_", " ", text)
    return " ".join(text.split())


def do_giong(a: str, b: str) -> float:
    """Độ giống ký tự (0..1) giữa hai chuỗi đã chuẩn hóa."""
    if not a and not b:
        return 1.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def danh_dau_tu_khac(a: str, b: str) -> tuple[list[tuple[str, bool]], list[tuple[str, bool]]]:
    """So từng từ, trả về danh sách (từ gốc, có khác không) cho mỗi bên. Dấu câu đứng riêng không bị đánh dấu."""
    ta, tb = a.split(), b.split()
    na, nb = [chuan_hoa(t) for t in ta], [chuan_hoa(t) for t in tb]
    ia = [i for i, t in enumerate(na) if t]
    ib = [i for i, t in enumerate(nb) if t]
    khac_a, khac_b = [False] * len(ta), [False] * len(tb)
    sm = SequenceMatcher(None, [na[i] for i in ia], [nb[i] for i in ib], autojunk=False)
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        for k in range(i1, i2):
            khac_a[ia[k]] = True
        for k in range(j1, j2):
            khac_b[ib[k]] = True
    return list(zip(ta, khac_a)), list(zip(tb, khac_b))


def _hop_bao(khung: Sequence) -> list[int] | None:
    """Gộp các box 4 góc [[x,y],...] (hoặc [x1,y1,x2,y2]) thành một hình chữ nhật bao."""
    xs, ys = [], []
    for b in khung:
        if b is None:
            continue
        mang = np.asarray(b, dtype=np.float64).reshape(-1, 2)
        xs.extend(mang[:, 0])
        ys.extend(mang[:, 1])
    if not xs:
        return None
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


# ---------------------------------------------------------------- đối chiếu
def doi_chieu_theo_dong(
    dong_gemini: Sequence[str],
    dong_tess: Sequence[str],
    khung_tess: Sequence | None = None,
    nguong_lech_nhe: float = NGUONG_LECH_NHE,
    nguong_ghep: float = NGUONG_GHEP_TOI_THIEU,
) -> list[DongDoiChieu]:
    """Ghép dòng Gemini với dòng Tesseract và xếp loại từng dòng.

    Kết quả theo thứ tự dòng Gemini; dòng Tesseract không ghép được chèn vào gần vị trí của nó.
    khung_tess (tùy chọn) là box của từng dòng Tesseract để vẽ lên ảnh.
    """
    dong_gemini = [str(x) for x in dong_gemini]
    dong_tess = [str(x) for x in dong_tess]
    ng = [chuan_hoa(x) for x in dong_gemini]
    nt = [chuan_hoa(x) for x in dong_tess]

    # 1) ứng viên: mỗi dòng Gemini với cửa sổ 1..3 dòng Tesseract liền nhau
    ung_vien: list[tuple[float, int, int, int]] = []
    for i, a in enumerate(ng):
        if not a:
            continue
        for j in range(len(nt)):
            if not nt[j]:
                continue
            ghep = ""
            for k in range(j, min(len(nt), j + SO_DONG_GOP_TOI_DA)):
                if not nt[k]:
                    break
                ghep = f"{ghep} {nt[k]}".strip()
                sm = SequenceMatcher(None, a, ghep, autojunk=False)
                if sm.real_quick_ratio() < nguong_ghep or sm.quick_ratio() < nguong_ghep:
                    if len(ghep) > len(a):
                        break  # ghép thêm chỉ làm dài hơn, không thể giống hơn
                    continue
                r = sm.ratio()
                if r >= nguong_ghep:
                    ung_vien.append((r, i, j, k))

    # 2) ghép tham lam: điểm cao trước, ưu tiên cửa sổ ngắn; mỗi dòng Tesseract dùng một lần
    ung_vien.sort(key=lambda x: (-x[0], x[3] - x[2]))
    gan: dict[int, tuple[float, list[int]]] = {}
    da_dung: set[int] = set()
    for r, i, j, k in ung_vien:
        if i in gan:
            continue
        chi_so = list(range(j, k + 1))
        if any(t in da_dung for t in chi_so):
            continue
        gan[i] = (r, chi_so)
        da_dung.update(chi_so)

    # 2b) Tesseract hay cắt một câu thành nhiều mảnh nằm xa nhau (hoặc đọc lặp một đoạn).
    #      Mảnh còn lẻ mà phần lớn ký tự nằm trong một dòng Gemini thì gắn vào dòng đó.
    for j in range(len(nt)):
        if j in da_dung or len(nt[j].replace(" ", "")) < DO_DAI_MANH_TOI_THIEU:
            continue  # mảnh quá ngắn thì "nằm trong" dòng nào cũng được, gắn vào dễ sai
        tot_nhat, i_tot = 0.0, -1
        for i, a in enumerate(ng):
            if not a:
                continue
            sm = SequenceMatcher(None, nt[j], a, autojunk=False)
            phu = sum(b.size for b in sm.get_matching_blocks()) / len(nt[j])
            if phu > tot_nhat:
                tot_nhat, i_tot = phu, i
        if i_tot >= 0 and tot_nhat >= NGUONG_PHU_MANH:
            cs = sorted(gan.get(i_tot, (0.0, []))[1] + [j])
            gan[i_tot] = (do_giong(ng[i_tot], " ".join(nt[t] for t in cs)), cs)
            da_dung.add(j)

    def _khung(chi_so: list[int]) -> list[list[int]]:
        if khung_tess is None:
            return []
        ds_hop = [_hop_bao([khung_tess[t]]) for t in chi_so if t < len(khung_tess)]
        return [h for h in ds_hop if h is not None]

    # 3) dựng các dòng kết quả kèm khóa sắp xếp
    hang: list[tuple[float, DongDoiChieu]] = []
    for i, g in enumerate(dong_gemini):
        if not ng[i]:
            hang.append((float(i), DongDoiChieu(0, TRONG, g, "")))
            continue
        if i not in gan:
            tu_g = [(t, bool(chuan_hoa(t))) for t in g.split()]
            hang.append((float(i), DongDoiChieu(0, CHI_GEMINI, g, "", tu_gemini=tu_g)))
            continue
        r, chi_so = gan[i]
        t_text = " ".join(dong_tess[t].strip() for t in chi_so)
        tu_g, tu_t = danh_dau_tu_khac(g, t_text)
        so_tu_khac = sum(k for _, k in tu_g) + sum(k for _, k in tu_t)
        if ng[i] == " ".join(nt[t] for t in chi_so):
            muc = KHOP
        elif r >= nguong_lech_nhe or so_tu_khac <= 2:  # dòng ngắn: tỉ lệ ký tự quá khắt khe
            muc = LECH_NHE
        else:
            muc = KHAC_NHIEU
        if muc == KHOP and "[?]" in g:
            muc = LECH_NHE  # Gemini tự báo chỗ không đọc được
        hang.append((float(i), DongDoiChieu(0, muc, g, t_text, chi_so, round(r, 4), tu_g, tu_t, _khung(chi_so))))

    # dòng Tesseract chưa ghép: đặt sau dòng Gemini gần nhất đứng trước nó trong thứ tự Tesseract
    vi_tri_tess = {t: i for i, (_, cs) in gan.items() for t in cs}
    for j, t in enumerate(dong_tess):
        if j in da_dung or not nt[j]:
            continue
        truoc = [vi_tri_tess[x] for x in range(j) if x in vi_tri_tess]
        khoa = (truoc[-1] if truoc else -1) + 0.5 + j * 1e-4
        muc = NHIEU if len(nt[j].replace(" ", "")) <= DO_DAI_NHIEU else CHI_TESS
        tu_t = [(w, muc == CHI_TESS and bool(chuan_hoa(w))) for w in t.split()]
        hang.append((khoa, DongDoiChieu(0, muc, "", t.strip(), [j], tu_tess=tu_t, hop=_khung([j]))))

    hang.sort(key=lambda x: x[0])
    ket_qua = [d for _, d in hang]
    for stt, d in enumerate(ket_qua, start=1):
        d.stt = stt
    return ket_qua


def doi_chieu_van_ban(van_ban_gemini: str, van_ban_tess: str, **kw) -> list[DongDoiChieu]:
    return doi_chieu_theo_dong((van_ban_gemini or "").splitlines(), (van_ban_tess or "").splitlines(), **kw)


def thong_ke(ds: Sequence[DongDoiChieu]) -> dict[str, int]:
    dem = {m: 0 for m in NHAN_MUC}
    for d in ds:
        dem[d.muc] = dem.get(d.muc, 0) + 1
    dem["nghi_ngo"] = sum(dem[m] for m in MUC_NGHI_NGO)
    dem["tong"] = sum(v for m, v in dem.items() if m in (KHOP, *MUC_NGHI_NGO))
    return dem


def tom_tat(ds: Sequence[DongDoiChieu]) -> str:
    tk = thong_ke(ds)
    return f"{tk['nghi_ngo']}/{tk['tong']} dòng nghi ngờ"


# ---------------------------------------------------------------- hiển thị
def _html_tu(tu: Sequence[tuple[str, bool]]) -> str:
    phan = []
    for w, khac in tu:
        w = html.escape(w)
        phan.append(
            f'<span style="color:#{MAU_CHU_KHAC};font-weight:700;text-decoration:underline">{w}</span>'
            if khac else w
        )
    return " ".join(phan)


def html_bang_doi_chieu(ds: Sequence[DongDoiChieu], chi_hien_nghi_ngo: bool = True) -> str:
    """Bảng HTML: mỗi dòng tô màu theo mức, chữ khác nhau tô đỏ gạch chân."""
    th = "padding:6px 8px;text-align:left;border-bottom:2px solid #cbd5e1;font-size:12px;color:#475569"
    td = "padding:5px 8px;border-bottom:1px solid #e2e8f0;vertical-align:top;font-size:13px;line-height:1.45"
    dong_html = []
    for d in ds:
        if d.muc == TRONG or (chi_hien_nghi_ngo and not d.nghi_ngo):
            continue
        gem = _html_tu(d.tu_gemini) if d.tu_gemini else html.escape(d.gemini)
        tes = _html_tu(d.tu_tess) if d.tu_tess else html.escape(d.tesseract)
        giong = "" if d.do_giong is None else f"{d.do_giong * 100:.0f}%"
        dong_html.append(
            f'<tr style="background:#{MAU_NEN[d.muc]}">'
            f'<td style="{td};color:#64748b">{d.stt}</td>'
            f'<td style="{td};white-space:nowrap">{html.escape(d.nhan)}</td>'
            f'<td style="{td}">{gem or "<i style=color:#94a3b8>(trống)</i>"}</td>'
            f'<td style="{td}">{tes or "<i style=color:#94a3b8>(trống)</i>"}</td>'
            f'<td style="{td};text-align:right">{giong}</td></tr>'
        )
    if not dong_html:
        return '<div style="padding:10px;color:#166534">Không có dòng nào lệch giữa Gemini và Tesseract.</div>'
    return (
        '<div style="max-height:520px;overflow:auto;border:1px solid #e2e8f0;border-radius:10px">'
        '<table style="border-collapse:collapse;width:100%;font-family:Inter,system-ui,sans-serif">'
        f'<thead style="position:sticky;top:0;background:#f8fafc"><tr><th style="{th}">#</th>'
        f'<th style="{th}">Trạng thái</th><th style="{th}">Gemini</th><th style="{th}">Tesseract</th>'
        f'<th style="{th}">Giống</th></tr></thead><tbody>{"".join(dong_html)}</tbody></table></div>'
    )


def ve_khung_doi_chieu(anh: np.ndarray, ds: Sequence[DongDoiChieu], ve_dong_khop: bool = True) -> np.ndarray:
    """Vẽ khung các dòng Tesseract lên ảnh, màu theo mức; số trên khung = cột # của bảng."""
    if anh.ndim == 2:
        ket_qua = cv2.cvtColor(anh, cv2.COLOR_GRAY2BGR)
    elif anh.shape[2] == 4:
        ket_qua = cv2.cvtColor(anh, cv2.COLOR_BGRA2BGR)
    else:
        ket_qua = anh.copy()
    lop_phu = ket_qua.copy()
    day = max(2, int(round(max(ket_qua.shape[:2]) / 900)))
    co_chu = max(0.5, max(ket_qua.shape[:2]) / 2200)
    can_ve = [d for d in ds if d.hop and d.muc in MAU_KHUNG_BGR and (ve_dong_khop or d.nghi_ngo)]
    for d in can_ve:
        if d.nghi_ngo:
            for x1, y1, x2, y2 in d.hop:
                cv2.rectangle(lop_phu, (x1, y1), (x2, y2), MAU_KHUNG_BGR[d.muc], -1)
    cv2.addWeighted(lop_phu, 0.22, ket_qua, 0.78, 0, dst=ket_qua)
    for d in can_ve:
        mau = MAU_KHUNG_BGR[d.muc]
        for x1, y1, x2, y2 in d.hop:  # mảnh rời của cùng một dòng mang cùng số
            cv2.rectangle(ket_qua, (x1, y1), (x2, y2), mau, day if d.nghi_ngo else 1, cv2.LINE_AA)
            if d.nghi_ngo:
                cv2.putText(ket_qua, str(d.stt), (x2 + 6, y1 + int(18 * co_chu * 1.6)),
                            cv2.FONT_HERSHEY_SIMPLEX, co_chu, mau, day, cv2.LINE_AA)
    return ket_qua