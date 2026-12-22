"""Thống kê ca sai từ kết quả eval_goc.py. python phan_tich.py base.json [new.json]"""
import json
import sys
from collections import Counter
from pathlib import Path


def nap(p):
    return {(r["tep"]): r for r in json.loads(Path(p).read_text(encoding="utf-8"))}


def loai(r, c):
    if r["loi"]:
        return "lỗi"
    iou = min(c["iou"]) if c["iou"] else 0
    tu = "tự dò" if r["tu_dong"] else "fallback 1 tờ"
    if c["thua"] and iou >= 0.9:
        return f"{tu}: chỉ thừa tờ"
    if iou >= 0.8:
        k = "lệch nhẹ (0.8-0.9)"
    elif iou >= 0.5:
        k = "lệch vừa (0.5-0.8)"
    else:
        k = "sai hẳn (<0.5)"
    return f"{tu}: {k}" + (" + thừa" if c["thua"] else "")


base = nap(sys.argv[1])
if len(sys.argv) == 2:
    for nguon in ("goc", "doc_lap", "doc_lap_tg"):
        cnt = Counter()
        for r in base.values():
            c = r["cham"].get(nguon)
            if c and not c["dung"]:
                cnt[(r["nhom"], loai(r, c))] += 1
        print(f"== {nguon}")
        for k, v in sorted(cnt.items()):
            print(f"   {v:3d}  {k[0]:<15} {k[1]}")
    # thiếu số tờ / dư số tờ trong nhóm nhiều tài liệu
    cnt = Counter()
    for r in base.values():
        c = r["cham"].get("goc")
        if c and r["nhom"] == "nhiều tài liệu":
            cnt[(c["so_to"], r["so_khung"], sum(r["bi_che"]), c["dung"])] += 1
    print("== nhiều tài liệu: (tờ đáp án, khung app, khung bị che, đúng) -> số ảnh")
    for k, v in sorted(cnt.items()):
        print("  ", k, v)
    print("== thời gian: trung bình %.1fs, max %.1fs" % (
        sum(r["giay"] for r in base.values()) / len(base), max(r["giay"] for r in base.values())))
else:
    moi = nap(sys.argv[2])
    tot, xau = [], []
    for k, r in base.items():
        m = moi.get(k)
        if not m:
            continue
        for nguon, c in r["cham"].items():
            d0, d1 = c["dung"], m["cham"][nguon]["dung"]
            if d0 != d1:
                (tot if d1 else xau).append((nguon, Path(k).parent.name, Path(k).name, min(c["iou"] or [0]),
                                             min(m["cham"][nguon]["iou"] or [0])))
    print(f"+{len(tot)} đúng thêm, -{len(xau)} sai thêm")
    for t in tot:
        print("  +", t)
    for t in xau:
        print("  -", t)
