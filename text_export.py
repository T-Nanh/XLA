from __future__ import annotations
from io import BytesIO


def tao_file_txt(van_ban: str) -> bytes:
    return van_ban.replace("\r\n", "\n").encode("utf-8-sig")


def tao_file_docx(van_ban: str) -> bytes:
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError(
            "Lỗi: Không thể tải file Docx"
            # Chưa cài python-docx. Hãy chạy: pip install python-docx
        ) from exc

    doc = Document()

    for dong in van_ban.splitlines():
        doc.add_paragraph(dong)

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
