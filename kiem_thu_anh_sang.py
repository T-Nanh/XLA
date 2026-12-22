"""Kiểm thử theo điều kiện ánh sáng, xuất bảng kết quả Markdown.

    python kiem_thu_anh_sang.py                              # ảnh giả lập (có sẵn đáp án góc và văn bản)
    python kiem_thu_anh_sang.py --anh-that thu_muc           # ảnh chụp thật, mỗi điều kiện một thư mục con
    python kiem_thu_anh_sang.py --anh-that thu_muc --dap-an dap_an_doc_lap.json

Ảnh thật: đặt tên thư mục con theo điều kiện (vd. "Thiếu sáng", "Bóng đổ"). Góc được chấm theo tệp đáp án (tạo bằng
danh_dau_dap_an.html); chữ được chấm nếu cạnh ảnh có tệp .txt cùng tên. Thiếu đáp án thì cột đó ghi "–".
"""
from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import hang_loat as hl
from danh_gia_ocr import doc_nhan, tinh_cer
from doc_chu_tesseract import nhan_dien_van_ban

CAC_DONG = [
    "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", "Độc lập - Tự do - Hạnh phúc", "", "ĐƠN XIN NGHỈ HỌC",
    "Kính gửi: Ban giám hiệu nhà trường", "Em tên là Nguyễn Văn An, học sinh lớp mười hai",
    "Hôm nay em viết đơn này xin phép được nghỉ học", "trong hai ngày vì lý do gia đình có việc riêng.",
    "Em xin hứa sẽ chép bài và làm bài tập đầy đủ", "sau khi trở lại lớp học. Rất mong thầy cô xem",
    "xét và chấp thuận cho em được nghỉ buổi học.", "Em xin chân thành cảm ơn quý thầy cô giáo.", "",
]
VAN_BAN = "\n".join(CAC_DONG * 2)
RONG, CAO = 1800, 2400
GOC = np.float32([[330, 260], [1480, 330], [1560, 2130], [230, 2060]])


def _phong_chu(co: int) -> ImageFont.FreeTypeFont:
    for ten in ("arial.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(ten, co)
        except OSError:
            continue
    raise RuntimeError("Không tìm thấy phông chữ có dấu tiếng Việt (Arial hoặc DejaVu Sans).")


def tao_trang() -> np.ndarray:
    anh = Image.new("RGB", (1240, 1754), (248, 248, 246))
    ve, phong = ImageDraw.Draw(anh), _phong_chu(40)
    for i, dong in enumerate(CAC_DONG * 2):
        ve.text((90, 110 + i * 60), dong, font=phong, fill=(25, 25, 30))
    return cv2.cvtColor(np.array(anh), cv2.COLOR_RGB2BGR)


def tao_anh_chup(mau_nen=(60, 85, 110), seed: int = 0) -> np.ndarray:
    """Trang giấy đặt nghiêng trên mặt bàn có vân nhẹ, sáng không đều."""
    rng, trang = np.random.default_rng(seed), tao_trang()
    h, w = trang.shape[:2]
    van = cv2.resize(rng.normal(0, 7, (60, 45)).astype(np.float32), (RONG, CAO), interpolation=cv2.INTER_CUBIC)
    doc = np.linspace(1.08, 0.9, RONG, dtype=np.float32)[None, :]
    ban = (np.float32(mau_nen)[None, None] + van[..., None]) * doc[..., None] + rng.normal(0, 3, (CAO, RONG, 1))
    anh = np.clip(ban, 0, 255).astype(np.uint8)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), GOC)
    mat_na = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (RONG, CAO))
    giay = cv2.warpPerspective(trang, M, (RONG, CAO), flags=cv2.INTER_AREA)
    anh[mat_na > 127] = giay[mat_na > 127]
    return anh


def _bong(anh: np.ndarray, muc: float) -> np.ndarray:
    s = np.ones(anh.shape[:2], np.float32)
    cv2.fillPoly(s, [np.int32([[0, 900], [RONG, 1500], [RONG, CAO], [0, CAO]])], muc)
    return (anh * cv2.GaussianBlur(s, (0, 0), 25)[..., None]).astype(np.uint8)


def cac_dieu_kien() -> Iterator[tuple[str, np.ndarray]]:
    goc = tao_anh_chup()
    f, rng = goc.astype(np.float32), np.random.default_rng(1)
    yield "Đủ sáng", goc
    yield "Thiếu sáng (còn 35%)", (f * 0.35).astype(np.uint8)
    yield "Rất tối (còn 15%), nhiễu hạt", np.clip(f * 0.15 + rng.normal(0, 5, f.shape), 0, 255).astype(np.uint8)
    yield "Cháy sáng", np.clip(f * 1.25 + 25, 0, 255).astype(np.uint8)
    yield "Đèn vàng", (f * np.float32([0.55, 0.85, 1.0])).astype(np.uint8)
    yield "Sáng lệch một bên", (f * (1 - 0.7 * np.linspace(0, 1, RONG, dtype=np.float32))[None, :, None]).astype(np.uint8)
    yield "Bóng đổ vừa (còn 65%)", _bong(f, 0.65)
    yield "Bóng đổ đậm (còn 50%)", _bong(f, 0.5)
    yield "Mờ nhòe", cv2.GaussianBlur(goc, (0, 0), 4)
    yield "Ảnh nhỏ (640 px)", cv2.resize(goc, (480, 640), interpolation=cv2.INTER_AREA)
    yield "Giấy trắng trên nền trắng", tao_anh_chup((222, 222, 222))


def _cham(anh: np.ndarray, muc: dict | None, nhan: str | None, che_do: str, nguong: float = 0.9) -> dict:
    t = time.time()
    kq = hl.xu_ly_mot_anh(anh, che_do=che_do)
    dg = hl.cham_mot_anh(kq, muc, nguong) if muc is not None else None
    cer = None
    if nhan and kq.cac_to:
        cer = tinh_cer(nhan, "\n".join(d["text"] for to in kq.cac_to for d in nhan_dien_van_ban(to.anh)))
    elif nhan:
        cer = 100.0
    return {"goc_dung": None if dg is None else dg.dung, "iou": None if dg is None else dg.iou_thap_nhat,
            "cer": cer, "giay": time.time() - t, "loi": kq.loi}


def chay_gia_lap(che_do: str = "scan") -> dict[str, list[dict]]:
    muc = {"to": [(GOC / np.float32([RONG, CAO])).tolist()]}
    return {ten: [_cham(anh, muc, VAN_BAN, che_do)] for ten, anh in cac_dieu_kien()}


def chay_anh_that(thu_muc: Path, dap_an: hl.DapAn | None, che_do: str = "scan") -> dict[str, list[dict]]:
    kq: dict[str, list[dict]] = {}
    for p in sorted(thu_muc.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in hl.DUOI_ANH:
            continue
        ten = p.relative_to(thu_muc).parts[0] if p.parent != thu_muc else "(không phân loại)"
        raw = p.read_bytes()
        anh = hl.doc_anh_tu_bytes(raw)
        if anh is None:
            r = {"goc_dung": None, "iou": None, "cer": None, "giay": 0.0, "loi": "không đọc được ảnh"}
        else:
            r = _cham(anh, dap_an.tim(raw, p.name) if dap_an else None, doc_nhan(p), che_do,
                      dap_an.nguong if dap_an else 0.9)
        print(f"{ten} / {p.name}: {r}", file=sys.stderr)
        kq.setdefault(ten, []).append(r)
    return kq


def bang_markdown(kq: dict[str, list[dict]]) -> str:
    dong = ["| Điều kiện | Số ảnh | Góc đúng (IoU ≥ 0,9) | IoU trung bình | CER trung bình | Giây/ảnh | Lỗi |",
            "|---|---|---|---|---|---|---|"]
    so = lambda v, m: m.format(v).replace(".", ",")  # noqa: E731
    for ten, ds in kq.items():
        goc = [r["goc_dung"] for r in ds if r["goc_dung"] is not None]
        iou = [r["iou"] for r in ds if r["iou"] is not None]
        cer = [r["cer"] for r in ds if r["cer"] is not None]
        dong.append(f"| {ten} | {len(ds)} | {f'{sum(goc)}/{len(goc)}' if goc else '–'} | "
                    f"{so(np.mean(iou), '{:.3f}') if iou else '–'} | {so(np.mean(cer), '{:.1f}%') if cer else '–'} | "
                    f"{so(np.mean([r['giay'] for r in ds]), '{:.1f}')} | {sum(1 for r in ds if r['loi'])} |")
    return "\n".join(dong)


def main() -> None:
    ap = argparse.ArgumentParser(description="Kiểm thử theo điều kiện ánh sáng.")
    ap.add_argument("--anh-that", type=Path, help="thư mục ảnh chụp thật, mỗi điều kiện một thư mục con")
    ap.add_argument("--dap-an", help="tệp đáp án góc JSON dùng thêm")
    ap.add_argument("--che-do", default="scan", choices=["scan", "mau", "xam", "den_trang"])
    ap.add_argument("--ra", type=Path, default=Path("ket_qua_kiem_thu.md"))
    ts = ap.parse_args()
    if ts.anh_that is not None and not ts.anh_that.is_dir():
        ap.error(f"không tìm thấy thư mục: {ts.anh_that}")
    if ts.anh_that is not None:
        dap_an = hl.DapAn.nap(ts.dap_an)
        if ts.dap_an and dap_an is None:
            ap.error(f"không đọc được tệp đáp án: {ts.dap_an}")
        kq, nguon = chay_anh_that(ts.anh_that, dap_an, ts.che_do), f"ảnh chụp thật trong `{ts.anh_that}`"
    else:
        kq, nguon = chay_gia_lap(ts.che_do), "ảnh GIẢ LẬP trên máy, không thay được ảnh chụp thật"
    bang = bang_markdown(kq)
    ts.ra.write_text(f"# Kết quả kiểm thử theo ánh sáng\n\nNguồn: {nguon}. Chế độ ảnh: `{ts.che_do}`. "
                     "CER là tỉ lệ lỗi ký tự, càng thấp càng tốt.\n\n" + bang + "\n", encoding="utf-8")
    print(bang)
    print(f"\nĐã ghi {ts.ra}")


if __name__ == "__main__":
    main()
