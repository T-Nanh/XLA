"""Đo tỉ lệ đúng 4 góc, đúng logic hang_loat.xu_ly_mot_anh (phần dò khung) + cham_mot_anh.

python eval_goc.py <repo_dir> <out.json> [--workers 7] [--only list.txt]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

THU_MUC = {
    "Ảnh đủ góc": "1 tài liệu",
    "Ảnh thiếu góc": "1 tài liệu",
    "anh_du_goc": "1 tài liệu",
    "Nhiều tài liệu chung khung hình": "nhiều tài liệu",
    "nhieu_tai_lieu_de_nhau": "nhiều tài liệu",
}
TEP_DAP_AN = {"goc": "dap_an_goc.json", "doc_lap": "dap_an_doc_lap.json", "doc_lap_tg": "dap_an_doc_lap_thieu_goc.json"}
DUOI = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

REPO = None


def _init(repo):
    global REPO
    REPO = repo
    sys.path.insert(0, repo)
    import cv2
    cv2.setNumThreads(1)


def _xu_ly(job):
    import cv2
    import numpy as np
    import hang_loat as hl
    from tim_goc_giay import phat_hien_4_goc, phat_hien_nhieu_tai_lieu

    duong, thu_muc, muc_theo_nguon = job
    raw = Path(duong).read_bytes()
    t0 = time.time()
    rec = {"tep": duong, "thu_muc": thu_muc, "nhom": THU_MUC[thu_muc], "cham": {}}
    anh = hl.doc_anh_tu_bytes(raw)
    kq = hl.KetQuaAnh(ten=Path(duong).name)
    try:
        cao, rong = anh.shape[:2]
        he_so = min(1.0, 2560 / float(max(cao, rong)))
        if he_so < 1.0:
            anh = cv2.resize(anh, None, fx=he_so, fy=he_so, interpolation=cv2.INTER_AREA)
            cao, rong = anh.shape[:2]
        ds = phat_hien_nhieu_tai_lieu(anh)
        kq.tu_dong_tim_thay = len(ds)
        khung = [(t.bon_goc, t) for t in ds] if ds else [(phat_hien_4_goc(anh).bon_goc, None)]
        kq.kich_thuoc = (cao, rong)
        kq.khung_goc = [np.asarray(b, dtype=np.float64).reshape(4, 2).tolist() for b, _ in khung]
        kq.khung_bi_che = [bool(t is not None and t.bi_che) for _, t in khung]
    except Exception as e:  # noqa: BLE001
        kq.loi = f"{type(e).__name__}: {e}"
    rec["giay"] = round(time.time() - t0, 2)
    rec["so_khung"] = len(kq.khung_goc)
    rec["tu_dong"] = kq.tu_dong_tim_thay
    rec["bi_che"] = kq.khung_bi_che
    rec["loi"] = kq.loi
    rec["khung"] = [[[round(x / max(rong, 1), 5), round(y / max(cao, 1), 5)] for x, y in q] for q in kq.khung_goc] if not kq.loi else []
    for nguon, (muc, nguong) in muc_theo_nguon.items():
        dg = hl.cham_mot_anh(kq, muc, nguong)
        rec["cham"][nguon] = {"dung": dg.dung, "iou": [round(v, 4) for v in dg.iou_tung_to], "thua": dg.so_to_thua,
                              "so_to": dg.so_to_dap_an, "ly_do": dg.ly_do}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    repo = Path(a.repo)
    dap = {}
    for nguon, f in TEP_DAP_AN.items():
        d = json.loads((repo / f).read_text(encoding="utf-8"))
        dap[nguon] = (d["anh"], float(d.get("nguong_iou", 0.9)))
    chi = set(Path(a.only).read_text(encoding="utf-8").split("\n")) if a.only else None
    jobs = []
    da_co = set()
    for tm in THU_MUC:
        for p in sorted((repo / tm).rglob("*")):
            if not p.is_file() or p.suffix.lower() not in DUOI:
                continue
            if chi is not None and str(p) not in chi:
                continue
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            if md5 in da_co:
                continue  # ảnh trùng giữa các thư mục: chỉ chấm một lần
            da_co.add(md5)
            muc = {n: (v[0][md5], v[1]) for n, v in dap.items() if md5 in v[0]}
            if muc:
                jobs.append((str(p), tm, muc))
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(str(repo),)) as pool:
        recs = pool.map(_xu_ly, jobs, chunksize=2)
    Path(a.out).write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    print(f"{len(recs)} ảnh có đáp án, {time.time() - t0:.0f}s")
    tom_tat(recs)


def tom_tat(recs):
    bang = defaultdict(lambda: [0, 0])
    for r in recs:
        for nguon, c in r["cham"].items():
            nguon = "ĐỘC LẬP" if nguon.startswith("doc_lap") else "goc"
            for k in [("TỔNG", nguon), (r["nhom"], nguon), (r["thu_muc"], nguon),
                      (f"đáp án {c['so_to']} tờ", nguon)]:
                bang[k][0] += c["dung"]
                bang[k][1] += 1
    for k in sorted(bang):
        d, n = bang[k]
        print(f"{k[0]:<34} {k[1]:<11} {d:>4}/{n:<4} {100 * d / n:5.1f}%")


if __name__ == "__main__":
    main()
