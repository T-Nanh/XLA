"""Kiểm tra Gemini trước khi dùng nút "Soát lỗi bằng Gemini" trong app.

Chạy:
    python kiem_tra_gemini.py              # liệt kê model dùng được + thử model đang cài đặt
    python kiem_tra_gemini.py gemini-xyz   # thử một model cụ thể

Cần biến môi trường GEMINI_API_KEY. Script chỉ gửi một ảnh nhỏ tự vẽ (một dòng chữ), không gửi ảnh của bạn.
"""
from __future__ import annotations

import os
import sys
import time

import cv2
import numpy as np


def _anh_thu() -> np.ndarray:
    anh = np.full((120, 900, 3), 255, np.uint8)
    cv2.putText(anh, "Smart Document Scanner 2026", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 3, cv2.LINE_AA)
    return anh


def main() -> int:
    if not os.getenv("GEMINI_API_KEY"):
        print("Chưa có GEMINI_API_KEY. Trong PowerShell:  $env:GEMINI_API_KEY = \"khóa-của-bạn\"")
        return 1
    try:
        from google import genai
    except ImportError:
        print("Chưa cài google-genai:  python -m pip install -U google-genai")
        return 1

    import doc_chu_gemini as g

    print(f"google-genai {getattr(genai, '__version__', '?')}")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    print("\nCác model Gemini đọc được ảnh mà khóa của bạn dùng được:")
    try:
        ten_dung_duoc = []
        for m in client.models.list():
            ten = (m.name or "").replace("models/", "")
            hanh_dong = getattr(m, "supported_actions", None) or []
            if "gemini" in ten and (not hanh_dong or "generateContent" in hanh_dong):
                ten_dung_duoc.append(ten)
        for ten in sorted(ten_dung_duoc):
            print("  -", ten)
    except Exception as loi:  # noqa: BLE001
        print("  (không liệt kê được:", loi, ")")
        ten_dung_duoc = []

    model = sys.argv[1] if len(sys.argv) > 1 else g.MODEL_MAC_DINH
    nguon = "tham số dòng lệnh" if len(sys.argv) > 1 else ("biến VLM_MODEL" if os.getenv("VLM_MODEL") else "mặc định trong doc_chu_gemini.py")
    print(f"\nModel app đang dùng: {model}  ({nguon})")
    if ten_dung_duoc and model not in ten_dung_duoc:
        print("  CẢNH BÁO: model này không có trong danh sách trên. Đặt model khác, ví dụ:")
        print(f"  $env:VLM_MODEL = \"{sorted(ten_dung_duoc)[-1]}\"")

    print("\nThử đọc một ảnh nhỏ tự vẽ...")
    t = time.time()
    try:
        van_ban = g.phan_tich_tai_lieu_vlm(_anh_thu(), model_name=model, so_lan_thu=2)
    except Exception as loi:  # noqa: BLE001
        print("  THẤT BẠI:", loi)
        return 2
    print(f"  Kết quả: {van_ban!r}  ({time.time() - t:.1f} giây)")
    print("  OK: nút \"Soát lỗi bằng Gemini\" trong app sẽ dùng được model này."
          if "Scanner" in van_ban else "  Đọc được nhưng kết quả lạ, nên thử model khác.")
    return 0


if __name__ == "__main__":
    sys.exit(main())