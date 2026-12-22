from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import replace

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from doc_chu_tesseract import nhan_dien_van_ban, ve_khung_ocr
try:
    from doc_chu_gemini import sua_loi_ocr_bang_vlm
except ImportError:  # doc_chu_gemini.py bản cũ: app vẫn chạy, chỉ tắt phần soát lỗi bằng Gemini
    sua_loi_ocr_bang_vlm = None
from xuat_van_ban import tao_file_docx, tao_file_txt
from nan_dong_chu import nan_thang_dong_chu
from doi_chieu import danh_dau_tu_khac
import luu_tru

from tim_goc_giay import (
    CANH_DAI_TOI_THIEU_KHI_NAN,
    KetQuaPhatHien,
    PHIEN_BAN_DO_GOC,
    chuan_hoa_4_goc_thu_cong,
    dem_goc_ngoai_bien,
    giai_ma_anh,
    ma_hoa_anh,
    nan_phoi_canh,
    nan_phoi_canh_to_trang_phan_bi_che,
    phat_hien_4_goc,
    phat_hien_nhieu_tai_lieu,
    TaiLieuPhatHien,
    sap_xep_4_goc,
    thu_nho_anh_de_tim_goc,
    tinh_4_goc_noi,
    trich_xuat_bien_dong,
    ve_khung_4_goc,
)
from cai_thien_anh import (
    CauHinhCaiThien,
    cai_thien_chat_luong_tai_lieu,
)

st.set_page_config(
    page_title="Smart Document Scanner",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _inject_modern_ui_css() -> None:
    """Tiêm CSS hiện đại, gọn gàng cho giao diện Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-app: #f8fafc;
            --bg-card: #ffffff;
            --text-primary: #0f172a;
            --text-secondary: #475569;
            --text-muted: #64748b;
            --border-subtle: #e2e8f0;
            --accent-blue: #2563eb;
            --accent-indigo: #4f46e5;
            --shadow-card: 0 4px 20px -2px rgba(15, 23, 42, 0.04), 0 1px 3px 0 rgba(15, 23, 42, 0.02);
            --shadow-hover: 0 8px 20px -4px rgba(37, 99, 235, 0.12);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
            color: var(--text-primary);
        }

        .stApp {
            background-color: var(--bg-app);
        }

        section[data-testid="stSidebar"],
        button[data-testid="stExpandSidebarButton"],
        div[data-testid="collapsedControl"] {
            display: none !important;
        }

        .block-container {
            padding-top: 1.25rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1440px !important;
        }

        /* Header ứng dụng */
        .sds-header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 16px;
            padding: 14px 20px;
            margin-bottom: 14px;
            box-shadow: var(--shadow-card);
        }
        .sds-brand {
            display: flex;
            align-items: center;
            gap: 13px;
        }
        .sds-logo {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #ffffff;
            font-size: 19px;
            box-shadow: 0 6px 14px rgba(37, 99, 235, 0.24);
            flex-shrink: 0;
        }
        .sds-title {
            font-size: 1.35rem !important;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            margin: 0;
            line-height: 1.2;
        }
        .sds-subtitle {
            font-size: 0.82rem;
            color: var(--text-muted);
            margin: 3px 0 0 0;
        }

        /* Card container */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--bg-card) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 16px !important;
            box-shadow: var(--shadow-card) !important;
            padding: 8px 10px !important;
            transition: border-color 0.2s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: #cbd5e1 !important;
        }

        /* Tiêu đề Card */
        .card-section-header {
            padding-bottom: 8px;
            margin-bottom: 10px;
            border-bottom: 1px solid #f1f5f9;
        }
        .card-section-title {
            font-size: 0.86rem;
            font-weight: 700 !important;
            color: #1e3a8a;
            letter-spacing: 0.06em;
            margin: 0;
            line-height: 1.25;
        }

        /* Cụm 4 thẻ chỉ số nhỏ gọn */
        div[data-testid="stMetric"] {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 8px 14px !important;
            box-shadow: var(--shadow-card);
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.72rem !important;
            font-weight: 600 !important;
            color: var(--text-muted) !important;
            margin-bottom: 2px !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.02rem !important;
            font-weight: 700 !important;
            color: var(--text-primary) !important;
            line-height: 1.25 !important;
        }

        /* File Uploader */
        section[data-testid="stFileUploaderDropzone"] {
            background-color: #f8fafc !important;
            border: 1.5px dashed #cbd5e1 !important;
            border-radius: 12px !important;
            padding: 10px 16px !important;
            transition: all 0.2s ease;
        }
        section[data-testid="stFileUploaderDropzone"]:hover {
            background-color: #eff6ff !important;
            border-color: var(--accent-blue) !important;
        }

        /* Nút bấm & Popover button */
        .stButton > button,
        .stDownloadButton > button,
        div[data-testid="stPopover"] > button {
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            padding: 0.45rem 0.88rem !important;
            border: 1px solid var(--border-subtle) !important;
            background-color: #ffffff !important;
            color: var(--text-primary) !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
            transition: all 0.18s ease !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        div[data-testid="stPopover"] > button:hover {
            border-color: #93c5fd !important;
            background-color: #f8fafc !important;
            color: var(--accent-blue) !important;
            transform: translateY(-1px);
            box-shadow: var(--shadow-hover) !important;
        }

        /* Nút đang khóa (vd. "Chạy" sau khi đã chạy xong) không mang màu nút chính */
        .stButton > button:disabled,
        .stButton > button:disabled:hover,
        .stButton > button[kind="primary"]:disabled,
        .stButton > button[kind="primary"]:disabled:hover {
            background: #e2e8f0 !important;
            color: #64748b !important;
            box-shadow: none !important;
            border: 1px solid #e2e8f0 !important;
            transform: none !important;
        }

        /* Hướng dẫn 3 bước khi chưa có ảnh */
        .sds-steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 4px; }
        .sds-step {
            background: #ffffff; border: 1px solid var(--border-subtle); border-radius: 14px;
            padding: 14px 16px; box-shadow: var(--shadow-card);
        }
        .sds-step b { display: block; font-size: 0.95rem; color: var(--text-primary); margin-bottom: 4px; }
        .sds-step span { font-size: 0.84rem; color: var(--text-secondary); line-height: 1.45; }
        .sds-step i {
            font-style: normal; display: inline-flex; width: 26px; height: 26px; border-radius: 50%;
            background: #dbeafe; color: #1d4ed8; font-weight: 700; align-items: center; justify-content: center;
            margin-bottom: 8px; font-size: 0.85rem;
        }
        @media (max-width: 800px) { .sds-steps { grid-template-columns: 1fr; } }

        /* Nút Primary */
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"] {
            background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%) !important;
            color: #ffffff !important;
            border: none !important;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.24) !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%) !important;
            color: #ffffff !important;
            box-shadow: 0 6px 16px rgba(37, 99, 235, 0.34) !important;
        }

        /* Tabs */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            color: var(--text-muted) !important;
            padding-bottom: 8px !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            font-weight: 900 !important;
            color: var(--accent-blue) !important;
        }
        div[data-baseweb="tab-highlight"] {
            background-color: var(--accent-blue) !important;
            height: 2.5px !important;
            border-radius: 2px;
        }

        /* Expander */
        details[data-testid="stExpander"] {
            background-color: #f8fafc !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: 12px !important;
        }
        details[data-testid="stExpander"] summary {
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            color: var(--text-secondary) !important;
        }

        /* Slider */
        div[data-baseweb="slider"] div[role="slider"] {
            background-color: var(--accent-blue) !important;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16) !important;
        }

        /* Khu vực OCR và tải tệp */
        div[data-testid="stDownloadButton"] > button {
            min-height: 2.8rem !important;
            white-space: normal !important;
        }
        div[data-testid="stTextArea"] textarea {
            border-radius: 11px !important;
            border: 1px solid #dbe3f0 !important;
            line-height: 1.55 !important;
            background: #ffffff !important;
        }

        /* Alert box */
        div[data-testid="stAlert"] {
            border-radius: 12px !important;
            border-width: 1px !important;
            padding: 10px 14px !important;
        }

        /* Ảnh xem trước */
        div[data-testid="stImage"] img {
            border-radius: 10px;
            border: 1px solid var(--border-subtle);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


_EDITOR_HTML = """
<div class="cw-wrapper">
  <div class="cw-toolbar">
    <div class="cw-legend">
      <span class="cw-dot" style="--dot:#ef4444">1. Trên-Trái</span>
      <span class="cw-dot" style="--dot:#f59e0b">2. Trên-Phải</span>
      <span class="cw-dot" style="--dot:#10b981">3. Dưới-Phải</span>
      <span class="cw-dot" style="--dot:#3b82f6">4. Dưới-Trái</span>
    </div>
    <div class="cw-badge" data-role="status-badge">Kéo 4 điểm góc để chỉnh vùng tài liệu</div>
  </div>
  <div class="cw-stage">
    <canvas class="cw-canvas"></canvas>
  </div>
  <div class="cw-hint">
    Mẹo: Khi ảnh bị mất góc ngoài khung hình, bạn có thể kéo điểm góc ra ngoài viền đứt nét vào vùng đệm xám xung quanh để tránh cắt mất chữ.
  </div>
</div>
"""

_EDITOR_CSS = """
.cw-wrapper {
  font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  border: 1px solid #1e293b;
  border-radius: 12px;
  padding: 12px;
  background: linear-gradient(180deg, #0f172a 0%, #131c31 100%);
  color: #e2e8f0;
  user-select: none;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06);
}
.cw-toolbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
  font-size: 12px;
}
.cw-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  background: rgba(30, 41, 59, 0.75);
  padding: 4px 10px;
  border-radius: 8px;
  border: 1px solid rgba(148, 163, 184, 0.15);
}
.cw-dot {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  color: #cbd5e1;
  font-weight: 500;
}
.cw-dot::before {
  content: "";
  width: 9px;
  height: 9px;
  border-radius: 50%;
  background: var(--dot);
  display: inline-block;
  border: 1.5px solid #ffffff;
}
.cw-badge {
  padding: 4px 10px;
  border-radius: 999px;
  background: rgba(16, 185, 129, 0.15);
  color: #6ee7b7;
  border: 1px solid rgba(16, 185, 129, 0.35);
  font-weight: 600;
  font-size: 11.5px;
}
.cw-badge.is-warn {
  background: rgba(245, 158, 11, 0.16);
  color: #fcd34d;
  border-color: rgba(245, 158, 11, 0.4);
}
.cw-badge.is-error {
  background: rgba(239, 68, 68, 0.18);
  color: #fca5a5;
  border-color: rgba(239, 68, 68, 0.45);
}
.cw-stage {
  width: 100%;
  display: flex;
  justify-content: center;
  background: #182234;
  border-radius: 10px;
  border: 1px solid rgba(148, 163, 184, 0.16);
  overflow: hidden;
}
.cw-canvas {
  display: block;
  max-width: 100%;
  touch-action: none;
  cursor: crosshair;
}
.cw-hint {
  margin-top: 9px;
  font-size: 11.5px;
  color: #94a3b8;
  line-height: 1.45;
}
"""

_EDITOR_JS = """
export default function (component) {
  const { data, parentElement, setStateValue } = component;
  if (!data || !data.image_b64) {
    return;
  }

  const canvas = parentElement.querySelector(".cw-canvas");
  const statusBadge = parentElement.querySelector('[data-role="status-badge"]');
  if (!canvas) {
    return;
  }

  const origW = Math.max(1, Number(data.orig_w || 1));
  const origH = Math.max(1, Number(data.orig_h || 1));
  const basePadRatio = Math.max(0, Number(data.pad_ratio ?? 0.25));
  const colors = ["#ef4444", "#f59e0b", "#10b981", "#3b82f6"];
  const shortLabels = ["1", "2", "3", "4"];

  let corners = (data.corners || []).map((pt) => [Number(pt[0]), Number(pt[1])]);
  if (corners.length !== 4) {
    corners = [
      [0, 0],
      [origW - 1, 0],
      [origW - 1, origH - 1],
      [0, origH - 1],
    ];
  }

  let neededPadX = origW * basePadRatio;
  let neededPadY = origH * basePadRatio;
  for (const [x, y] of corners) {
    if (x < 0) neededPadX = Math.max(neededPadX, -x + origW * 0.08);
    if (x > origW - 1) neededPadX = Math.max(neededPadX, x - (origW - 1) + origW * 0.08);
    if (y < 0) neededPadY = Math.max(neededPadY, -y + origH * 0.08);
    if (y > origH - 1) neededPadY = Math.max(neededPadY, y - (origH - 1) + origH * 0.08);
  }
  neededPadX = Math.min(neededPadX, origW * 1.45);
  neededPadY = Math.min(neededPadY, origH * 1.45);

  const worldW = origW + 2 * neededPadX;
  const worldH = origH + 2 * neededPadY;

  const containerW = Math.max(360, Math.min(820, parentElement.clientWidth || 720));
  const maxStageH = 540;
  const scale = Math.min(containerW / worldW, maxStageH / worldH);
  const canvasW = Math.max(260, Math.round(worldW * scale));
  const canvasH = Math.max(220, Math.round(worldH * scale));

  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(canvasW * dpr);
  canvas.height = Math.round(canvasH * dpr);
  canvas.style.width = `${canvasW}px`;
  canvas.style.height = `${canvasH}px`;

  const ctx = canvas.getContext("2d");
  const img = new Image();
  let imgLoaded = false;
  let activeIdx = -1;
  let hoverIdx = -1;

  const toCanvas = ([x, y]) => [(x + neededPadX) * scale, (y + neededPadY) * scale];
  const toImage = (cx, cy) => [cx / scale - neededPadX, cy / scale - neededPadY];

  const isConvexQuad = (pts) => {
    let sign = 0;
    for (let i = 0; i < 4; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % 4];
      const c = pts[(i + 2) % 4];
      const cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
      if (Math.abs(cross) < 1e-3) return false;
      const curSign = cross > 0 ? 1 : -1;
      if (sign === 0) sign = curSign;
      else if (sign !== curSign) return false;
    }
    return true;
  };

  const clampCorner = (x, y) => {
    const minX = -neededPadX + 4 / scale;
    const maxX = origW - 1 + neededPadX - 4 / scale;
    const minY = -neededPadY + 4 / scale;
    const maxY = origH - 1 + neededPadY - 4 / scale;
    return [
      Math.max(minX, Math.min(maxX, x)),
      Math.max(minY, Math.min(maxY, y)),
    ];
  };

  const updateBadge = (convex) => {
    if (!statusBadge) return;
    let outCount = 0;
    for (const [x, y] of corners) {
      if (x < -1 || x > origW || y < -1 || y > origH) {
        outCount += 1;
      }
    }
    statusBadge.classList.remove("is-warn", "is-error");
    if (!convex) {
      statusBadge.classList.add("is-error");
      statusBadge.textContent = "Tứ giác đang bị chéo cạnh — kéo lại 4 góc không giao nhau";
    } else if (outCount > 0) {
      statusBadge.classList.add("is-warn");
      statusBadge.textContent = `${outCount} góc nằm ngoài viền ảnh (tự bù nền trắng)`;
    } else {
      statusBadge.textContent = "4 góc hợp lệ — kéo thả điểm tròn để tinh chỉnh";
    }
  };

  const drawLoupe = (idx) => {
    if (idx < 0 || !imgLoaded) return;
    const [ix, iy] = corners[idx];
    const [cx, cy] = toCanvas([ix, iy]);
    const radius = 48;
    const margin = 14;
    const lx = cx < canvasW * 0.5 ? canvasW - radius - margin : margin + radius;
    const ly = margin + radius;
    const zoom = 2.2;

    ctx.save();
    ctx.beginPath();
    ctx.arc(lx, ly, radius, 0, Math.PI * 2);
    ctx.clip();

    ctx.fillStyle = "#182234";
    ctx.fillRect(lx - radius, ly - radius, radius * 2, radius * 2);

    const imgX = (neededPadX * scale - cx) * zoom + lx;
    const imgY = (neededPadY * scale - cy) * zoom + ly;
    ctx.drawImage(img, imgX, imgY, origW * scale * zoom, origH * scale * zoom);

    ctx.strokeStyle = "rgba(226, 232, 240, 0.7)";
    ctx.lineWidth = 1.2;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(imgX, imgY, origW * scale * zoom, origH * scale * zoom);
    ctx.setLineDash([]);

    ctx.strokeStyle = colors[idx];
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(lx - 12, ly);
    ctx.lineTo(lx + 12, ly);
    ctx.moveTo(lx, ly - 12);
    ctx.lineTo(lx, ly + 12);
    ctx.stroke();
    ctx.restore();

    ctx.beginPath();
    ctx.arc(lx, ly, radius, 0, Math.PI * 2);
    ctx.strokeStyle = colors[idx];
    ctx.lineWidth = 2.5;
    ctx.stroke();
  };

  const render = () => {
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = "#182234";
    ctx.fillRect(0, 0, canvasW, canvasH);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.1)";
    ctx.lineWidth = 1;
    const step = 22;
    for (let gx = 0; gx < canvasW; gx += step) {
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, canvasH);
      ctx.stroke();
    }
    for (let gy = 0; gy < canvasH; gy += step) {
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(canvasW, gy);
      ctx.stroke();
    }

    const [imgLeft, imgTop] = toCanvas([0, 0]);
    const imgDrawW = origW * scale;
    const imgDrawH = origH * scale;

    if (imgLoaded) {
      ctx.drawImage(img, imgLeft, imgTop, imgDrawW, imgDrawH);
    }

    ctx.save();
    ctx.strokeStyle = "rgba(226, 232, 240, 0.85)";
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(imgLeft, imgTop, imgDrawW, imgDrawH);
    ctx.restore();

    const canvasPts = corners.map(toCanvas);
    const convex = isConvexQuad(corners);
    updateBadge(convex);

    ctx.beginPath();
    ctx.moveTo(canvasPts[0][0], canvasPts[0][1]);
    for (let i = 1; i < 4; i++) {
      ctx.lineTo(canvasPts[i][0], canvasPts[i][1]);
    }
    ctx.closePath();
    ctx.fillStyle = convex ? "rgba(16, 185, 129, 0.16)" : "rgba(239, 68, 68, 0.18)";
    ctx.fill();
    ctx.strokeStyle = convex ? "#10b981" : "#ef4444";
    ctx.lineWidth = 2.4;
    ctx.stroke();

    for (let i = 0; i < 4; i++) {
      const [px, py] = canvasPts[i];
      const isFocus = i === activeIdx || i === hoverIdx;
      const r = isFocus ? 11 : 9;

      if (isFocus) {
        ctx.beginPath();
        ctx.arc(px, py, r + 5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255, 255, 255, 0.24)";
        ctx.fill();
      }

      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = colors[i];
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();

      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 11px Inter, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(shortLabels[i], px, py + 0.5);

      if (isFocus) {
        const coordText = `(${Math.round(corners[i][0])}, ${Math.round(corners[i][1])})`;
        ctx.font = "600 11px Inter, system-ui, sans-serif";
        const tw = ctx.measureText(coordText).width + 10;
        const tx = Math.min(Math.max(px + 14, 4), canvasW - tw - 4);
        const ty = Math.max(py - 26, 4);
        ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
        ctx.fillRect(tx, ty, tw, 18);
        ctx.strokeStyle = colors[i];
        ctx.lineWidth = 1;
        ctx.strokeRect(tx, ty, tw, 18);
        ctx.fillStyle = "#f8fafc";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(coordText, tx + 5, ty + 9);
      }
    }

    if (activeIdx >= 0) {
      drawLoupe(activeIdx);
    }

    ctx.restore();
  };

  const getPointerPos = (evt) => {
    const rect = canvas.getBoundingClientRect();
    return [
      ((evt.clientX - rect.left) * canvasW) / Math.max(1, rect.width),
      ((evt.clientY - rect.top) * canvasH) / Math.max(1, rect.height),
    ];
  };

  const findNearestCorner = (cx, cy) => {
    let best = -1;
    let bestDist = 24;
    for (let i = 0; i < 4; i++) {
      const [px, py] = toCanvas(corners[i]);
      const dist = Math.hypot(cx - px, cy - py);
      if (dist <= bestDist) {
        bestDist = dist;
        best = i;
      }
    }
    return best;
  };

  const ac = new AbortController();
  if (canvas.__cwAc) {
    canvas.__cwAc.abort();
  }
  canvas.__cwAc = ac;
  const sig = ac.signal;

  canvas.addEventListener(
    "pointerdown",
    (evt) => {
      const [cx, cy] = getPointerPos(evt);
      const hit = findNearestCorner(cx, cy);
      if (hit >= 0) {
        activeIdx = hit;
        canvas.setPointerCapture(evt.pointerId);
        canvas.style.cursor = "grabbing";
        render();
      }
    },
    { signal: sig }
  );

  canvas.addEventListener(
    "pointermove",
    (evt) => {
      const [cx, cy] = getPointerPos(evt);
      if (activeIdx >= 0) {
        const [ix, iy] = toImage(cx, cy);
        corners[activeIdx] = clampCorner(ix, iy);
        render();
        return;
      }
      const nextHover = findNearestCorner(cx, cy);
      if (nextHover !== hoverIdx) {
        hoverIdx = nextHover;
        canvas.style.cursor = hoverIdx >= 0 ? "grab" : "crosshair";
        render();
      }
    },
    { signal: sig }
  );

  const commitDrag = (evt) => {
    if (activeIdx < 0) return;
    if (canvas.hasPointerCapture(evt.pointerId)) {
      canvas.releasePointerCapture(evt.pointerId);
    }
    activeIdx = -1;
    canvas.style.cursor = hoverIdx >= 0 ? "grab" : "crosshair";
    render();
    const rounded = corners.map(([x, y]) => [
      Math.round(x * 100) / 100,
      Math.round(y * 100) / 100,
    ]);
    setStateValue("corners", rounded);
  };

  canvas.addEventListener("pointerup", commitDrag, { signal: sig });
  canvas.addEventListener("pointercancel", commitDrag, { signal: sig });

  img.onload = () => {
    imgLoaded = true;
    render();
  };
  img.src = data.image_b64;
  render();

  return () => {
    ac.abort();
  };
}
"""

_CORNER_EDITOR = st.components.v2.component(
    "document_corner_editor",
    html=_EDITOR_HTML,
    css=_EDITOR_CSS,
    js=_EDITOR_JS,
)

ENGINE_TESS = "Tesseract"
LOAI_ANH = ["jpg", "jpeg", "png", "webp", "heic", "heif", "bmp", "tif", "tiff"]


def _chay_nhan_dien(anh_ocr, anh_mau, engine=ENGINE_TESS):
    """Đọc chữ bằng Tesseract. Trả danh sách mục {'text', 'box', ...} theo từng dòng."""
    return nhan_dien_van_ban(anh_ocr)


def _van_ban_tu_ket_qua(ket_qua: list[dict]) -> str:
    """Văn bản để sửa/xuất tệp."""
    return "\n".join(muc["text"] for muc in ket_qua)


def _khu_sua_bang_gemini(anh_ocr: np.ndarray, anh_mau: np.ndarray | None, ket_qua: list[dict],
                         khoa_van_ban: str, khoa: str) -> None:
    """Bước tùy chọn sau khi đã duyệt văn bản Tesseract: nhờ Gemini soát lỗi theo ảnh, duyệt từng chỗ rồi áp dụng.

    Gemini soát đúng nội dung đang có trong ô văn bản (đã duyệt/sửa tay), không phải bản Tesseract thô.
    """
    import html as _html

    import pandas as pd

    sua_key, loi_key, nguon_key = f"{khoa}_kq", f"{khoa}_loi", f"{khoa}_nguon"
    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
    with st.expander("✨ Soát lỗi bằng Gemini (tùy chọn, sau khi đã duyệt văn bản)",
                     expanded=sua_key in st.session_state):
        st.caption(
            "Gemini nhìn ảnh và soát từng dòng trong ô văn bản phía trên; bạn duyệt từng chỗ sửa rồi mới áp dụng. "
            "Chỉ khi bấm nút, ảnh mới được gửi lên Google Gemini (cần GEMINI_API_KEY)."
        )
        if sua_loi_ocr_bang_vlm is None:
            st.warning("File doc_chu_gemini.py đang là bản cũ (thiếu hàm sua_loi_ocr_bang_vlm). "
                       "Chép đè doc_chu_gemini.py mới vào thư mục dự án rồi chạy lại app.")
            return
        if st.button("Nhờ Gemini soát lỗi" if sua_key not in st.session_state else "Soát lại bằng Gemini",
                     key=f"{khoa}_nut"):
            cac_dong_goc = st.session_state.get(khoa_van_ban, "").splitlines()
            try:
                with st.spinner("Gemini đang soát từng dòng..."):
                    st.session_state[sua_key] = sua_loi_ocr_bang_vlm(
                        anh_mau if anh_mau is not None else anh_ocr, cac_dong_goc
                    )
                st.session_state[nguon_key] = cac_dong_goc
                st.session_state.pop(loi_key, None)
            except Exception as loi:  # noqa: BLE001
                st.session_state[loi_key] = str(loi)
                luu_tru.ghi_loi("Gemini soát lỗi", loi)
        if loi_key in st.session_state:
            st.error("Chưa gọi được Gemini: " + st.session_state[loi_key])
        cac_dong = st.session_state.get(sua_key)
        nguon = st.session_state.get(nguon_key, [])
        if not cac_dong:
            return
        if nguon != st.session_state.get(khoa_van_ban, "").splitlines():
            st.caption("Ô văn bản đã đổi sau lần soát này. Bấm \"Soát lại bằng Gemini\" để soát bản mới.")

        # khung chữ chỉ dùng được khi số dòng vẫn khớp với kết quả Tesseract
        khung = [m.get("box") for m in ket_qua] if len(ket_qua) == len(nguon) else [None] * len(nguon)
        hang = []
        for ma, sua in cac_dong:
            if ma.endswith("+"):
                hang.append((ma, "", sua, None))
            else:
                i = int(ma) - 1
                hang.append((ma, nguon[i], sua, khung[i]))
        thay_doi = [h for h in hang if h[1].strip() != h[2].strip()]
        so_them = sum(1 for h in thay_doi if h[0].endswith("+"))
        so_bo = sum(1 for h in thay_doi if not h[0].endswith("+") and not h[2].strip())
        c1, c2, c3 = st.columns(3)
        c1.metric("Dòng được sửa", f"{len(thay_doi) - so_them - so_bo} / {len(nguon)}")
        c2.metric("Dòng bị sót", so_them)
        c3.metric("Dòng rác bị bỏ", so_bo)
        if not thay_doi:
            st.success("Gemini không thấy lỗi nào.")
            return

        if any(h[3] is not None for h in thay_doi):
            ve = anh_ocr.copy() if anh_ocr.ndim == 3 else cv2.cvtColor(anh_ocr, cv2.COLOR_GRAY2BGR)
            for ma, _, _, hop in thay_doi:
                if hop is None:
                    continue
                q = np.asarray(hop, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(ve, [q], True, (40, 40, 220), 2, cv2.LINE_AA)
                x0, y0 = q.reshape(-1, 2).min(axis=0)
                cv2.putText(ve, ma, (int(x0), max(16, int(y0) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (40, 40, 220), 2, cv2.LINE_AA)
            st.image(_chuyen_sang_rgb(ve), caption="Khung đỏ = dòng Gemini đề nghị sửa (số = số dòng)",
                     width="stretch")

        def _to_mau(tu: list[tuple[str, bool]]) -> str:
            return " ".join(
                f'<span style="color:#B91C1C;text-decoration:underline;font-weight:600">{_html.escape(w)}</span>'
                if khac else _html.escape(w) for w, khac in tu
            )

        dong_html = []
        for ma, cu, moi, _ in thay_doi:
            tu_c, tu_m = danh_dau_tu_khac(cu, moi)
            dong_html.append(
                f"<tr><td style='padding:4px 8px;color:#64748b'>{_html.escape(ma)}</td>"
                f"<td style='padding:4px 8px'>{_to_mau(tu_c) or '<i style=color:#94a3b8>(không có)</i>'}</td>"
                f"<td style='padding:4px 8px'>{_to_mau(tu_m) or '<i style=color:#94a3b8>(bỏ dòng)</i>'}</td></tr>"
            )
        st.html(
            "<table style='width:100%;border-collapse:collapse;font-size:14px'>"
            "<tr style='background:#f1f5f9'><th style='text-align:left;padding:4px 8px'>#</th>"
            "<th style='text-align:left;padding:4px 8px'>Đang có</th>"
            "<th style='text-align:left;padding:4px 8px'>Gemini sửa thành</th></tr>"
            + "".join(dong_html) + "</table>"
        )

        st.markdown("**Chọn chỗ sửa muốn nhận** (có thể sửa tiếp chữ ở cột Gemini)")
        bang = st.data_editor(
            pd.DataFrame({
                "#": [h[0] for h in thay_doi],
                "Đang có": [h[1] for h in thay_doi],
                "Gemini sửa": [h[2] for h in thay_doi],
                "Nhận": [True] * len(thay_doi),
            }),
            key=f"{khoa}_bang",
            hide_index=True,
            width="stretch",
            disabled=["#", "Đang có"],
            column_config={"Nhận": st.column_config.CheckboxColumn("Nhận", width="small")},
        )

        def _ap_dung(bang_chon: "pd.DataFrame") -> None:
            chon = {str(r["#"]): (bool(r["Nhận"]), str(r["Gemini sửa"] or "")) for _, r in bang_chon.iterrows()}
            ra = []
            for ma, cu, _, _ in hang:
                if ma not in chon:
                    ra.append(cu)
                    continue
                nhan, moi = chon[ma]
                if nhan:
                    if moi.strip():
                        ra.append(moi)  # chuỗi rỗng = nhận đề nghị bỏ dòng rác
                elif not ma.endswith("+"):
                    ra.append(cu)
            st.session_state[khoa_van_ban] = "\n".join(ra)
            for k in (sua_key, nguon_key):
                st.session_state.pop(k, None)
            st.session_state[f"{khoa}_da_ap"] = True

        st.button("✅ Áp dụng các chỗ đã chọn vào văn bản", type="primary", key=f"{khoa}_ap",
                  on_click=_ap_dung, args=(bang,))
    if st.session_state.pop(f"{khoa}_da_ap", False):
        st.success("Đã cập nhật ô văn bản phía trên.")


_OCR_REGION_HTML = """
<div class="ocr-select-wrap">
  <div class="ocr-select-help">Kéo chuột trên ảnh để khoanh một vùng văn bản.</div>
  <div class="ocr-select-stage"><canvas class="ocr-select-canvas"></canvas></div>
  <div class="ocr-select-status" data-role="ocr-select-status">Chưa chọn vùng</div>
</div>
"""

_OCR_REGION_CSS = """
.ocr-select-wrap {
  font-family: Inter, system-ui, sans-serif;
  width: 100%;
  color: #334155;
}
.ocr-select-help {
  font-size: 13px;
  margin: 0 0 9px 0;
  color: #64748b;
}
.ocr-select-stage {
  width: 100%;
  display: flex;
  justify-content: center;
  overflow: hidden;
  border: 1px solid #dbe3f0;
  border-radius: 10px;
  background: #e2e8f0;
}
.ocr-select-canvas {
  display: block;
  max-width: 100%;
  cursor: crosshair;
  touch-action: none;
}
.ocr-select-status {
  margin-top: 8px;
  font-size: 12px;
  color: #64748b;
}
"""

_OCR_REGION_JS = """
export default function(component) {
  const { data, parentElement, setStateValue } = component;
  if (!data || !data.image_b64) return;

  const canvas = parentElement.querySelector(".ocr-select-canvas");
  const status = parentElement.querySelector('[data-role="ocr-select-status"]');
  if (!canvas) return;

  const origW = Math.max(1, Number(data.orig_w || 1));
  const origH = Math.max(1, Number(data.orig_h || 1));
  const maxW = Math.max(280, Math.min(760, parentElement.clientWidth || 700));
  const maxH = 660;
  const scale = Math.min(maxW / origW, maxH / origH);
  const drawW = Math.max(1, Math.round(origW * scale));
  const drawH = Math.max(1, Math.round(origH * scale));
  const dpr = window.devicePixelRatio || 1;

  canvas.width = Math.round(drawW * dpr);
  canvas.height = Math.round(drawH * dpr);
  canvas.style.width = `${drawW}px`;
  canvas.style.height = `${drawH}px`;

  const ctx = canvas.getContext("2d");
  const img = new Image();
  let loaded = false;
  let dragging = false;
  let start = null;
  let current = null;
  let selection = data.selection || null;

  const draw = () => {
    if (!loaded) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, drawW, drawH);
    ctx.drawImage(img, 0, 0, drawW, drawH);

    if (selection && selection.w > 0 && selection.h > 0) {
      const x = selection.x * scale;
      const y = selection.y * scale;
      const w = selection.w * scale;
      const h = selection.h * scale;
      ctx.fillStyle = "rgba(37, 99, 235, 0.16)";
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = "#2563eb";
      ctx.lineWidth = 2;
      ctx.setLineDash([]);
      ctx.strokeRect(x, y, w, h);
    }

    if (dragging && start && current) {
      const x = Math.min(start.x, current.x);
      const y = Math.min(start.y, current.y);
      const w = Math.abs(current.x - start.x);
      const h = Math.abs(current.y - start.y);
      ctx.fillStyle = "rgba(37, 99, 235, 0.18)";
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = "#1d4ed8";
      ctx.lineWidth = 2;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
    }
  };

  const pos = (evt) => {
    const rect = canvas.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(drawW, evt.clientX - rect.left)),
      y: Math.max(0, Math.min(drawH, evt.clientY - rect.top))
    };
  };

  const ac = new AbortController();
  if (canvas.__ocrSelectAc) canvas.__ocrSelectAc.abort();
  canvas.__ocrSelectAc = ac;
  const sig = ac.signal;

  canvas.addEventListener("pointerdown", (evt) => {
    if (!loaded) return;
    evt.preventDefault();
    start = pos(evt);
    current = start;
    dragging = true;
    canvas.setPointerCapture(evt.pointerId);
    draw();
  }, { signal: sig });

  canvas.addEventListener("pointermove", (evt) => {
    if (!dragging) return;
    current = pos(evt);
    draw();
  }, { signal: sig });

  const finish = (evt) => {
    if (!dragging) return;
    current = pos(evt);
    dragging = false;
    if (canvas.hasPointerCapture(evt.pointerId)) canvas.releasePointerCapture(evt.pointerId);

    const left = Math.min(start.x, current.x);
    const top = Math.min(start.y, current.y);
    const width = Math.abs(current.x - start.x);
    const height = Math.abs(current.y - start.y);

    if (width >= 8 && height >= 8) {
      selection = {
        x: Math.max(0, Math.round(left / scale)),
        y: Math.max(0, Math.round(top / scale)),
        w: Math.max(1, Math.min(origW, Math.round(width / scale))),
        h: Math.max(1, Math.min(origH, Math.round(height / scale)))
      };
      selection.w = Math.min(selection.w, origW - selection.x);
      selection.h = Math.min(selection.h, origH - selection.y);
      setStateValue("selection", selection);
      if (status) status.textContent = "Đã chọn vùng.";
    } else {
      if (status) status.textContent = "Vùng chọn quá nhỏ. Hãy kéo lại.";
    }
    start = null;
    current = null;
    draw();
  };

  canvas.addEventListener("pointerup", finish, { signal: sig });
  canvas.addEventListener("pointercancel", finish, { signal: sig });

  img.onload = () => {
    loaded = true;
    draw();
    if (status) {
      status.textContent = selection
        ? "Đã có vùng chọn. Kéo lại nếu muốn thay đổi vùng."
        : "Chưa chọn vùng";
    }
  };
  img.src = data.image_b64;

  return () => ac.abort();
}
"""

_OCR_REGION_EDITOR = st.components.v2.component(
    "document_ocr_region_selector",
    html=_OCR_REGION_HTML,
    css=_OCR_REGION_CSS,
    js=_OCR_REGION_JS,
)



def _tao_preview_data_uri(anh_bgr: np.ndarray, kich_thuoc_toi_da: int = 840) -> str:
    """Nén ảnh xem trước sang Data URI JPEG để tải nhanh vào trình chỉnh 4 góc."""
    chieu_cao, chieu_rong = anh_bgr.shape[:2]
    canh_lon = max(chieu_cao, chieu_rong)
    if canh_lon > kich_thuoc_toi_da:
        ti_le = kich_thuoc_toi_da / float(canh_lon)
        anh_nho = cv2.resize(
            anh_bgr,
            (max(1, int(round(chieu_rong * ti_le))), max(1, int(round(chieu_cao * ti_le)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        anh_nho = anh_bgr
    du_lieu_jpg = ma_hoa_anh(anh_nho, ".jpg", chat_luong_jpeg=85)
    ma_b64 = base64.b64encode(du_lieu_jpg).decode("ascii")
    return f"data:image/jpeg;base64,{ma_b64}"


def _chuyen_sang_rgb(anh_bgr: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR của OpenCV sang RGB để hiển thị trên Streamlit."""
    return cv2.cvtColor(anh_bgr, cv2.COLOR_BGR2RGB)


def _dung_khung_bo_do_nhieu_to(ket_qua: KetQuaPhatHien, t, rong: int, cao: int) -> KetQuaPhatHien:
    """Ảnh chỉ có một tờ: dùng khung của bộ dò nhiều tờ, đúng như chế độ Hàng loạt (và như lúc chấm tỉ lệ đúng).

    Trước đây khung này bị bỏ qua, nên bộ dò một tờ mà bó tay thì app lấy cả ảnh dù tờ giấy đã được tìm thấy.
    """
    so_ngoai = dem_goc_ngoai_bien(t.bon_goc, rong, cao)
    lech = np.abs(np.asarray(t.bon_goc) - np.asarray(_lay_4_goc_toan_khung(rong, cao))) / [rong, cao]
    if lech.max() < 0.03:
        return ket_qua  # khung trùm cả ảnh thì không phải mép giấy tìm được: giữ cảnh báo của bộ dò một tờ
    if ket_qua.phuong_phap == "ngoai_suy_goc" and so_ngoai == 0 and ket_qua.so_goc_ngoai_bien > 0:
        return ket_qua  # giấy bị cắt ở mép ảnh: bộ dò một tờ đã dựng được góc nằm ngoài ảnh
    return replace(
        ket_qua, bon_goc=[list(p) for p in t.bon_goc], phuong_phap="ngoai_suy_goc" if so_ngoai else "tu_giac",
        do_tin_cay=t.do_tin_cay, ti_le_dien_tich=t.ti_le_dien_tich, cac_goc_noi=tinh_4_goc_noi(np.asarray(t.bon_goc)),
        goc_nghieng_deskew=None, thieu_goc=so_ngoai > 0, so_goc_ngoai_bien=so_ngoai, can_chinh_thu_cong=so_ngoai > 0,
        thong_bao="Đã tìm thấy tờ giấy." if not so_ngoai else "Tờ giấy bị cắt ở mép ảnh, đã ước lượng góc bị khuất.",
    )


def _lay_4_goc_toan_khung(chieu_rong: int, chieu_cao: int) -> list[list[float]]:
    """Trả về 4 góc toàn bộ khung ảnh gốc."""
    return [
        [0.0, 0.0],
        [float(chieu_rong - 1), 0.0],
        [float(chieu_rong - 1), float(chieu_cao - 1)],
        [0.0, float(chieu_cao - 1)],
    ]


def _dong_bo_goc_tu_canvas(editor_key: str) -> None:
    """Đồng bộ tọa độ 4 góc từ component canvas vào session_state trước khi render lại."""
    trang_thai = st.session_state.get(editor_key)
    if isinstance(trang_thai, dict):
        goc = trang_thai.get("corners")
        if isinstance(goc, (list, tuple)) and len(goc) == 4:
            goc_moi = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in goc]
            st.session_state["manual_corners"] = goc_moi
            st.session_state["user_edited_corners"] = True



@st.cache_data(show_spinner=False)
def _chay_cai_thien_anh(
    anh_bgr: np.ndarray,
    che_do: str,
    do_sang: float,
    do_net: float,
    muc_nguong: int,
    phuong_phap_bin: str,
    dung_closing_nen: bool,
    tuong_phan: float = 0.0,
) -> np.ndarray:
    cau_hinh = CauHinhCaiThien(
        che_do=che_do,  # type: ignore[arg-type]
        do_sang=do_sang,
        do_net=do_net,
        muc_nguong=muc_nguong,
        phuong_phap_bin=phuong_phap_bin,  # type: ignore[arg-type]
        dung_closing_nen=dung_closing_nen,
        tuong_phan=tuong_phan,
    )
    return cai_thien_chat_luong_tai_lieu(anh_bgr, cau_hinh)


CHE_DO_MAP = {
    "Scan (nền trắng, chữ đen)": "scan",
    "Màu (khử bóng)": "mau",
    "Xám (CLAHE)": "xam",
    "Đen trắng (Nhị phân)": "den_trang",
}


@st.cache_data(show_spinner=False, max_entries=32)
def _nan_dong_chu_cache(anh: np.ndarray, tu_xoay_chieu: bool = True, cho_lat_180: bool = True) -> tuple[np.ndarray, str]:
    """Nắn thẳng dòng chữ (đúng chiều đọc, giấy cong, nghiêng nhẹ) và mô tả ngắn kết quả."""
    kq = nan_thang_dong_chu(anh, tu_xoay_chieu=tu_xoay_chieu, cho_lat_180=cho_lat_180)
    if not kq.da_nan:
        return anh, f"không nắn dòng chữ: {kq.ly_do}"
    mo_ta = []
    if kq.xoay_chieu:
        mo_ta.append(f"tự xoay {kq.xoay_chieu}° cho đúng chiều chữ")
    if kq.goc_xoay_do:
        mo_ta.append(f"xoay {kq.goc_xoay_do:+.1f}°")
    if kq.ly_do:
        mo_ta.append(kq.ly_do)
    else:
        mo_ta.append(f"nắn cong theo {kq.so_dong} dòng chữ")
    return kq.anh, "đã " + ", ".join(mo_ta)


def _xoay_anh(anh: np.ndarray, goc_xoay: int) -> np.ndarray:
    if goc_xoay == 90:
        return cv2.rotate(anh, cv2.ROTATE_90_CLOCKWISE)
    if goc_xoay == 180:
        return cv2.rotate(anh, cv2.ROTATE_180)
    if goc_xoay == 270:
        return cv2.rotate(anh, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return anh


def _ten_tai_lieu(doc_id: str) -> str:
    return "Toàn ảnh (1 tài liệu)" if doc_id == "full" else f"Tài liệu {int(doc_id[1:]) + 1}"


def _chuyen_tai_lieu(moi: str, goc_tu_dong: dict[str, list]) -> None:
    """Lưu góc/cờ chỉnh tay của tài liệu đang chọn, rồi nạp của tài liệu mới vào trình chỉnh 4 góc."""
    if moi not in goc_tu_dong:
        return  # lựa chọn không còn hợp lệ (vd. ảnh vừa đổi): giữ nguyên tài liệu đang chọn
    cu = st.session_state.get("active_doc")
    goc_theo_tl = st.session_state.setdefault("corners_by_doc", {})
    da_sua_theo_tl = st.session_state.setdefault("edited_by_doc", {})
    if cu is not None and "manual_corners" in st.session_state:
        goc_theo_tl[cu] = st.session_state["manual_corners"]
        da_sua_theo_tl[cu] = st.session_state.get("user_edited_corners", False)
    st.session_state["manual_corners"] = [list(p) for p in goc_theo_tl.get(moi, goc_tu_dong[moi])]
    st.session_state["user_edited_corners"] = da_sua_theo_tl.get(moi, False)
    st.session_state["active_doc"] = moi
    st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1


def _thong_tin_tai_lieu(doc_id: str, ds_tai_lieu: list):
    return None if doc_id == "full" else ds_tai_lieu[int(doc_id[1:])]


def _chi_quet(doc_id: str, ds_tai_lieu: list) -> bool:
    """Tờ chồng lên / bị chồng bởi tờ khác: chỉ nắn phẳng như scan, không đọc chữ."""
    t = _thong_tin_tai_lieu(doc_id, ds_tai_lieu)
    return bool(t is not None and t.chong_tai_lieu_khac)


def _them_tai_lieu_tay(multi_key: str, anh_bgr: np.ndarray, goc_tu_dong: dict) -> None:
    """Thêm một tài liệu do người dùng tự đặt khung (khung gợi ý giữa ảnh), rồi chọn luôn nó để kéo góc."""
    cao, rong = anh_bgr.shape[:2]
    ds = list(st.session_state.get(multi_key, []))
    lech = 0.04 * (len(ds) % 4)  # các khung thêm liên tiếp không nằm chồng khít lên nhau
    goc = [[rong * (0.3 + lech), cao * (0.25 + lech)], [rong * (0.7 + lech), cao * (0.25 + lech)],
           [rong * (0.7 + lech), cao * (0.75 + lech)], [rong * (0.3 + lech), cao * (0.75 + lech)]]
    ds.append(TaiLieuPhatHien(bon_goc=goc, ti_le_dien_tich=0.16, do_bam_canh=0.0, do_phu_giay=0.0,
                              do_tin_cay=0.0, them_tay=True))
    st.session_state[multi_key] = ds
    moi = f"d{len(ds) - 1}"
    goc_tu_dong[moi] = [list(p) for p in goc]
    _chuyen_tai_lieu(moi, goc_tu_dong)
    st.session_state["corners_by_doc"][moi] = [list(p) for p in goc]


def _bo_tai_lieu(multi_key: str, doc_id: str, file_hash: str, goc_tu_dong: dict) -> None:
    """Bỏ một tài liệu nhận nhầm; dời mã các tài liệu sau nó (góc đã chỉnh và hướng xoay đi theo)."""
    ds = list(st.session_state.get(multi_key, []))
    bo = int(doc_id[1:])
    if not 0 <= bo < len(ds):
        return
    # lưu góc đang chỉnh của tài liệu đang chọn trước khi đổi mã
    goc_theo_tl = st.session_state.setdefault("corners_by_doc", {})
    da_sua = st.session_state.setdefault("edited_by_doc", {})
    del ds[bo]
    for i in range(bo, len(ds) + 1):
        cu, moi = f"d{i + 1}", f"d{i}"
        for bang in (goc_theo_tl, da_sua):
            if cu in bang:
                bang[moi] = bang.pop(cu)
            else:
                bang.pop(moi, None)
        k_cu, k_moi = f"rotation_angle_{file_hash}_{cu}", f"rotation_angle_{file_hash}_{moi}"
        st.session_state[k_moi] = st.session_state.pop(k_cu, 0)
    st.session_state[multi_key] = ds
    st.session_state["active_doc"] = None  # lần chạy sau chọn lại tài liệu đầu tiên


def _goc_cua_tai_lieu(doc_id: str, goc_tu_dong: dict[str, list]) -> list:
    if doc_id == st.session_state.get("active_doc"):
        return st.session_state["manual_corners"]
    return st.session_state.get("corners_by_doc", {}).get(doc_id, goc_tu_dong[doc_id])


def _ve_tong_quan_tai_lieu(anh_bgr: np.ndarray, ds_tai_lieu: list, goc_tu_dong: dict, doc_dang_chon: str) -> np.ndarray:
    """Ảnh thu nhỏ có khung từng tài liệu (theo góc hiện tại, kể cả góc đã chỉnh tay), tờ đang chọn tô đậm."""
    ti_le = 900.0 / max(anh_bgr.shape[:2])
    nho = cv2.resize(anh_bgr, None, fx=ti_le, fy=ti_le, interpolation=cv2.INTER_AREA)
    lop = nho.copy()
    for idx in range(len(ds_tai_lieu)):
        doc_id = f"d{idx}"
        q = np.round(np.asarray(_goc_cua_tai_lieu(doc_id, goc_tu_dong), dtype=np.float64) * ti_le).astype(np.int32)
        dang_chon = doc_id == doc_dang_chon
        mau = (40, 170, 40) if dang_chon else (235, 120, 30)
        if dang_chon:
            cv2.fillPoly(lop, [q], mau)
        cv2.polylines(nho, [q.reshape(-1, 1, 2)], True, mau, 5 if dang_chon else 3, cv2.LINE_AA)
        tam = tuple(int(v) for v in q.mean(axis=0))
        cv2.putText(nho, str(idx + 1), tam, cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 9, cv2.LINE_AA)
        cv2.putText(nho, str(idx + 1), tam, cv2.FONT_HERSHEY_SIMPLEX, 1.6, mau, 4, cv2.LINE_AA)
    return cv2.addWeighted(lop, 0.18, nho, 0.82, 0)


def _xu_ly_tat_ca_tai_lieu(
    anh_bgr: np.ndarray,
    ds_id: list[str],
    goc_tu_dong: dict,
    file_hash: str,
    tham_so_cai_thien: dict,
    mau_nen_bu: tuple,
    tu_dong_sap_xep: bool,
    ds_tai_lieu: list | None = None,
    to_trang_bi_che: bool = True,
    nan_dong: bool = True,
) -> list[tuple[str, np.ndarray | None, np.ndarray | None, str | None]]:
    """(doc_id, ảnh đã nắn+xoay, ảnh đã cải thiện, lỗi) cho từng tài liệu, theo góc và hướng xoay riêng của từng tờ."""
    cao, rong = anh_bgr.shape[:2]
    ket_qua = []
    for doc_id in ds_id:
        try:
            goc = chuan_hoa_4_goc_thu_cong(
                _goc_cua_tai_lieu(doc_id, goc_tu_dong), chieu_rong=rong, chieu_cao=cao,
                tu_dong_sap_xep=tu_dong_sap_xep, cho_phep_ngoai_bien=True,
            )
            phang = nan_phoi_canh(anh_bgr, goc, tu_dong_sap_xep=False, cho_phep_ngoai_bien=True, mau_nen=mau_nen_bu,
                                  canh_dai_toi_thieu=CANH_DAI_TOI_THIEU_KHI_NAN)
            t = _thong_tin_tai_lieu(doc_id, ds_tai_lieu or [])
            if to_trang_bi_che and t is not None and t.vung_thay:
                phang = nan_phoi_canh_to_trang_phan_bi_che(phang, goc, t.vung_thay, mau_nen=mau_nen_bu)
            phang = _xoay_anh(phang, int(st.session_state.get(f"rotation_angle_{file_hash}_{doc_id}", 0)))
            if nan_dong:
                # tự xoay đúng chiều chữ chỉ khi người dùng chưa tự xoay tờ này
                tu_xoay = int(st.session_state.get(f"rotation_angle_{file_hash}_{doc_id}", 0)) == 0
                phang, _ = _nan_dong_chu_cache(phang, tu_xoay)
            ket_qua.append((doc_id, phang, _chay_cai_thien_anh(phang, **tham_so_cai_thien), None))
        except ValueError as loi:
            ket_qua.append((doc_id, None, None, str(loi)))
    return ket_qua


def _tao_pdf_hoac_bao_loi(cac_anh: list[np.ndarray], ten_anh: str) -> tuple[bytes | None, str | None]:
    """(PDF, None) hoặc (None, lý do). Lỗi được ghi nhật ký, không làm dừng app."""
    try:
        return luu_tru.tao_pdf(cac_anh), None
    except luu_tru.LoiTaoPDF as loi:
        luu_tru.ghi_loi("Tạo PDF", loi, ten_anh)
        return None, str(loi)


def _tu_dong_luu(ten_anh: str, file_hash: str, cac_tep: dict[str, bytes | None]) -> None:
    """Ghi các tệp kết quả của một ảnh vào thư mục cố định; chỉ ghi lại tệp có nội dung vừa đổi."""
    if not st.session_state.get("tu_dong_luu", True):
        return
    da_ghi = st.session_state.setdefault(f"da_luu_{file_hash}", {})
    # giữ một thư mục cho cả phiên làm việc với ảnh, kể cả khi làm qua nửa đêm
    thu_muc = st.session_state.setdefault(f"thu_muc_luu_{file_hash}", luu_tru.thu_muc_cho_anh(ten_anh, file_hash))
    try:
        for ten, du_lieu in cac_tep.items():
            if du_lieu is None:  # vd. PDF lỗi: bỏ bản cũ để không lẫn với ảnh mới
                if da_ghi.pop(ten, None) is not None:
                    (thu_muc / ten).unlink(missing_ok=True)
                continue
            ma = hashlib.md5(du_lieu).hexdigest()
            if da_ghi.get(ten) != ma:
                luu_tru.ghi_tep(thu_muc / ten, du_lieu)
                da_ghi[ten] = ma
    except OSError as loi:
        luu_tru.ghi_loi("Lưu vào thư mục", loi, ten_anh)
        st.warning(f"Không lưu được vào {thu_muc}: {loi}. Hãy kiểm tra dung lượng ổ đĩa và quyền ghi, "
                   "hoặc dùng các nút tải về.")
        return
    st.caption(f"💾 Đã tự lưu vào `{thu_muc}`")


def _nut_tu_dong_luu(khoa: str) -> None:
    st.toggle(
        "Tự lưu kết quả vào thư mục cố định", value=True, key=khoa,
        help=f"Lưu vào: {luu_tru.thu_muc_luu()}. Đổi chỗ lưu bằng biến môi trường THU_MUC_LUU.",
    )


def _khu_nhat_ky() -> None:
    """Nút xem và tải nhật ký lỗi, chỉ hiện khi đã có lỗi."""
    noi_dung = luu_tru.doc_nhat_ky()
    if not noi_dung:
        return
    with st.expander("🧾 Nhật ký lỗi"):
        st.caption(f"Tệp: `{luu_tru.thu_muc_luu() / luu_tru.TEN_NHAT_KY}`")
        st.code("\n".join(noi_dung.splitlines()[-40:]), language=None)
        st.download_button("⬇️ Tải nhật ký lỗi", data=noi_dung.encode("utf-8"), file_name=luu_tru.TEN_NHAT_KY,
                           mime="text/plain", key="tai_nhat_ky", on_click="ignore")


def _giao_dien_hang_loat() -> None:
    """Chế độ hàng loạt: tải nhiều ảnh (hoặc cả thư mục), tách và làm sạch từng tờ, xem bảng ảnh gốc | kết quả,
    tải về Excel (cột ảnh gốc, cột ảnh kết quả) và ZIP (từng tờ đủ độ phân giải)."""
    import hashlib

    import hang_loat

    with st.container(border=True):
        c1, c2 = st.columns([3.4, 1.15], vertical_alignment="center")
        with c1:
            st.markdown("**Chạy hàng loạt nhiều ảnh**")
        with c2:
            with st.popover("⚙️ Tùy chọn", width="stretch"):
                kieu = st.radio(
                    "Kiểu ảnh kết quả",
                    ["Scan (nền trắng, chữ đen)", "Màu (khử bóng)", "Xám (CLAHE)", "Đen trắng (Nhị phân)",
                     "Chỉ nắn phẳng (giữ ảnh gốc)"],
                    key="hl_kieu",
                )
                tim_nhieu = st.toggle("Tự động tìm nhiều tài liệu trong một ảnh", value=True, key="hl_nhieu")
                to_trang = st.toggle("Tô trắng phần tờ bị tờ khác che", value=True, key="hl_to_trang")
                nan_dong = st.toggle("Tự xoay đúng chiều & nắn thẳng dòng chữ", value=True, key="hl_nan")
                _nut_tu_dong_luu("hl_tu_dong_luu")
                net_excel = st.radio(
                    "Độ nét ảnh trong Excel",
                    ["Nét (phóng to đọc được chữ)", "Rất nét (tệp nặng)", "Nhẹ (tệp nhỏ, chữ mờ)"],
                    key="hl_net",
                    help="Ô trong bảng vẫn cùng cỡ; chỉ khác độ phân giải ảnh được lưu bên trong. "
                         "ZIP luôn chứa từng tờ ở độ phân giải đầy đủ.",
                )
                tep_dap_an = st.file_uploader(
                    "Tệp đáp án 4 góc (JSON, không bắt buộc)", type=["json"], key="hl_dap_an",
                    help="Luôn có sẵn đáp án cho 3 bộ ảnh (Nhiều tài liệu chung khung hình, Ảnh đủ góc, Ảnh thiếu góc). "
                         "Nạp thêm tệp đáp án bạn đã tải về từ lần trước để chấm tự động cả ảnh mới. "
                         "Ảnh không có đáp án thì app tự chấm (ước lượng).",
                )
        ca_thu_muc = st.toggle(
            "Chọn cả thư mục", value=True, key="hl_thu_muc",
            help="Bật: chọn một thư mục, app lấy mọi ảnh trong đó. Tắt: chọn nhiều ảnh lẻ.",
        )
        tep = st.file_uploader(
            "Chọn thư mục ảnh" if ca_thu_muc else "Chọn nhiều ảnh",
            type=LOAI_ANH,
            accept_multiple_files="directory" if ca_thu_muc else True,
            max_upload_size=20,
            key=f"hl_tep_{'dir' if ca_thu_muc else 'files'}",
        )
    if not tep:
        st.info("Chọn một thư mục (hoặc nhiều ảnh) rồi bấm **Chạy**. Kết quả: bảng ảnh gốc | ảnh đã tách, "
                "tải về được dạng Excel và ZIP.")
        return

    tep = sorted(tep, key=lambda f: f.name)
    che_do = {"Scan (nền trắng, chữ đen)": "scan", "Màu (khử bóng)": "mau", "Xám (CLAHE)": "xam",
              "Đen trắng (Nhị phân)": "den_trang"}.get(kieu, "goc")
    cao_luu = {"Rất nét (tệp nặng)": 2000, "Nhẹ (tệp nhỏ, chữ mờ)": 520}.get(net_excel, 1400)
    raw_dap_an = tep_dap_an.getvalue() if tep_dap_an is not None else None
    dap_an = hang_loat.DapAn.nap(raw_dap_an)
    if raw_dap_an is not None and dap_an is None:
        st.error("Không đọc được tệp đáp án (cần JSON đúng định dạng dap_an_goc.json); sẽ chạy mà không chấm điểm.")
    chu_ky = hashlib.md5(
        ("|".join(f"{f.name}:{f.size}" for f in tep) + f"|{PHIEN_BAN_DO_GOC}|{che_do}|{tim_nhieu}|{to_trang}|{nan_dong}|{cao_luu}"
         + f"|{hashlib.md5(raw_dap_an).hexdigest() if raw_dap_an else 'mac_dinh'}").encode()
    ).hexdigest()
    da_chay = st.session_state.get("hl_ket_qua")
    co_san = da_chay is not None and da_chay[0] == chu_ky

    col_a, col_b = st.columns([1, 3], vertical_alignment="center")
    bam = col_a.button(f"✓ Đã chạy {len(tep)} ảnh" if co_san else f"▶️ Chạy {len(tep)} ảnh", type="primary",
                       width="stretch", disabled=co_san, key="hl_nut_chay")
    col_b.caption("Đã chạy xong với đúng các ảnh và tùy chọn này." if co_san
                  else "Mỗi ảnh mất vài giây; ảnh nền gỗ có thể lâu hơn.")
    if bam and not co_san:
        ds = []
        tien_do = st.progress(0.0, text="Bắt đầu...")
        for k, f in enumerate(tep, start=1):
            tien_do.progress((k - 1) / len(tep), text=f"Đang xử lý {k}/{len(tep)}: {f.name}")
            raw = f.getvalue()
            anh = hang_loat.doc_anh_tu_bytes(raw)
            kq = (hang_loat.xu_ly_mot_anh(anh, f.name, che_do, tim_nhieu, to_trang, nan_dong) if anh is not None
                  else hang_loat.KetQuaAnh(f.name, loi="không đọc được ảnh", uoc_luong=False))
            kq.md5 = hashlib.md5(raw).hexdigest()
            muc = dap_an.tim(raw, f.name) if dap_an is not None else None
            if muc is not None:
                kq.danh_gia = hang_loat.cham_mot_anh(kq, muc, dap_an.nguong)
                hang_loat.ve_dap_an(kq, muc)
            ds.append(kq)
        tien_do.progress(1.0, text="Đang tạo tệp Excel và ZIP...")
        excel = hang_loat.tao_excel(ds, cao_luu_px=cao_luu)
        nen = hang_loat.tao_zip(ds, excel)
        for kq in ds:
            if kq.loi:
                luu_tru.ghi_loi("Hàng loạt", kq.loi, kq.ten)
            elif kq.tu_dong_tim_thay == 0:
                luu_tru.ghi_loi("Hàng loạt", "không tự tìm thấy tờ nào, dùng khung một tài liệu", kq.ten, canh_bao=True)
        st.session_state["hl_noi_luu"] = None
        if st.session_state.get("hl_tu_dong_luu", True):
            try:
                st.session_state["hl_noi_luu"] = ("ok", str(luu_tru.luu_hang_loat(nen)))
            except OSError as loi:
                luu_tru.ghi_loi("Lưu hàng loạt", loi)
                st.session_state["hl_noi_luu"] = ("loi", str(loi))
        tien_do.empty()
        st.session_state["hl_ket_qua"] = (chu_ky, ds, excel, nen)
        st.rerun()  # vẽ lại trang: nút Chạy chuyển sang trạng thái đã chạy, kết quả hiện ngay bên dưới
    if not co_san:
        return

    _, ds, excel, nen = st.session_state["hl_ket_qua"]
    # ảnh không có đáp án: app tự chấm; người dùng chỉ cần gạt "Chấm nhầm" ở ảnh app chấm sai
    # (lưu riêng ngoài trạng thái widget, vì widget bị ẩn khi lọc sẽ mất trạng thái của nó)
    tien_to = f"hl_nham_{chu_ky[:10]}_"
    nham: dict = st.session_state.setdefault("hl_nham", {}).setdefault(chu_ky, {})
    for i, kq in enumerate(ds, start=1):
        if kq.danh_gia is None and not kq.loi:
            kq.duyet = (not kq.uoc_luong) if nham.get(i) else None

    def _ghi_nham(i: int) -> None:
        nham[i] = bool(st.session_state.get(f"{tien_to}{i}"))

    tk = hang_loat.tong_ket(ds)
    st.html(_html_tong_ket_hang_loat(tk, hang_loat.NGUONG_IOU_DUNG))

    tong_to = sum(len(k.cac_to) for k in ds)
    so_loi = sum(1 for k in ds if k.loi)
    can_xem = [k.ten for k in ds if not k.loi and k.tu_dong_tim_thay == 0]
    if so_loi:
        st.error(f"{so_loi} ảnh không xử lý được (xem dòng báo lỗi đỏ bên dưới).")
    if can_xem:
        st.warning("Không tự tìm thấy tờ nào (đã dùng khung một tài liệu), nên kiểm tra: " + ", ".join(can_xem))

    # Excel/ZIP tạo lúc bấm tải để có luôn phần bạn vừa sửa
    with st.container(border=True):
        st.markdown(f"**Tải kết quả** · {len(ds)} ảnh → {tong_to} tờ")
        noi_luu = st.session_state.get("hl_noi_luu")
        if noi_luu is not None and noi_luu[0] == "ok":
            st.caption(f"💾 Đã tự lưu vào `{noi_luu[1]}` (chưa gồm phần bạn sửa sau đó)")
        elif noi_luu is not None:
            st.warning(f"Không tự lưu được vào thư mục cố định: {noi_luu[1]}. Hãy dùng các nút tải bên dưới.")
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Excel (kèm đánh giá)", lambda: hang_loat.tao_excel(ds, cao_luu_px=cao_luu),
                           file_name="ket_qua_hang_loat.xlsx", on_click="ignore", type="primary",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           width="stretch")
        d2.download_button("⬇️ ZIP (từng tờ, đủ độ phân giải)",
                           lambda: hang_loat.tao_zip(ds, hang_loat.tao_excel(ds, cao_luu_px=cao_luu)),
                           file_name="ket_qua_hang_loat.zip", mime="application/zip", on_click="ignore",
                           width="stretch")
        d3.download_button("⬇️ Tệp đáp án (JSON)", lambda: hang_loat.xuat_dap_an(ds, dap_an),
                           file_name="dap_an_goc.json", mime="application/json", on_click="ignore",
                           width="stretch",
                           help="Đáp án đang dùng + ảnh bạn gạt từ SAI thành ĐÚNG. Ảnh app tự chấm ĐÚNG không được "
                                "ghi vào, vì app không thể tự làm đáp án cho mình. Lần sau nạp "
                                "tệp này trong ⚙️ Tùy chọn (hoặc thay dap_an_goc.json) thì các ảnh đó được chấm tự động.")

    so_theo_loc = {
        "Tất cả": len(ds),
        "Ảnh SAI": sum(1 for k in ds if not k.ket_luan),
        "Ảnh ĐÚNG": sum(1 for k in ds if k.ket_luan),
    }
    nhan_loc = {k: f"{k} ({v})" for k, v in so_theo_loc.items()}
    loc_nhan = st.segmented_control("Lọc ảnh", list(nhan_loc.values()), default=nhan_loc["Tất cả"],
                                    key=f"hl_loc_{chu_ky[:10]}")
    loc = next((k for k, v in nhan_loc.items() if v == loc_nhan), "Tất cả")

    CAO_HIEN_THI = 340  # px: mọi dòng cùng chiều cao, dễ lướt qua nhiều ảnh
    for i, kq in enumerate(ds, start=1):
        if (loc == "Ảnh SAI" and kq.ket_luan) or (loc == "Ảnh ĐÚNG" and not kq.ket_luan):
            continue
        dg = kq.danh_gia
        with st.container(border=True):
            c_ten, c_dg = st.columns([1.6, 1], vertical_alignment="center")
            with c_ten:
                so_to = f" · {len(kq.cac_to)} tờ" if kq.cac_to else ""
                ten = "".join("\\" + c if c in "\\`*_[]#<>|~$" else c for c in kq.ten)
                st.markdown(f"**{i}. {ten}**{so_to}")
            with c_dg:
                if dg is not None:
                    nhan = ":green-badge[✅ ĐÚNG]" if dg.dung else ":red-badge[❌ SAI]"
                    st.markdown(f"{nhan} IoU **{dg.iou_thap_nhat:.3f}** · {dg.so_to_app}/{dg.so_to_dap_an} tờ "
                                f"· {dg.ly_do}")
                elif not kq.loi:
                    nhan = ":green-badge[✅ ĐÚNG]" if kq.ket_luan else ":red-badge[❌ SAI]"
                    st.markdown(f"{nhan} " + ("bạn sửa lại" if nham.get(i) else f"app tự chấm · {kq.ly_do_uoc_luong}"))
                    st.toggle("Chấm nhầm", value=bool(nham.get(i)), key=f"{tien_to}{i}", on_change=_ghi_nham, args=(i,),
                              help="Gạt nếu app chấm sai ảnh này: kết quả đổi ngược lại và tỉ lệ được tính lại.")
            if kq.loi:
                st.error(kq.loi)
                continue
            c_goc, c_kq = st.columns([1, 2.2], vertical_alignment="top")
            with c_goc:
                if kq.anh_khung is not None:
                    h, w = kq.anh_khung.shape[:2]
                    st.image(_chuyen_sang_rgb(kq.anh_khung), width=max(80, min(380, int(CAO_HIEN_THI * w / h))),
                             caption="Ảnh gốc" + (" · xanh lá mảnh = đáp án" if dg is not None else ""))
            with c_kq:
                if kq.cac_to:
                    dai = hang_loat.ghep_ngang([t.anh for t in kq.cac_to], cao=900, khe=24)
                    ghi_chu = "; ".join(f"Tờ {j + 1}: {t.ghi_chu}" for j, t in enumerate(kq.cac_to) if t.ghi_chu)
                    rong = max(80, min(860, int(CAO_HIEN_THI * dai.shape[1] / dai.shape[0])))
                    st.image(_chuyen_sang_rgb(dai), width=rong,
                             caption="Các tờ tách ra" + (f" · {ghi_chu}" if ghi_chu else ""))


def _html_tong_ket_hang_loat(tk: dict, nguong_iou: float) -> str:
    """Khối tổng kết ở đầu kết quả hàng loạt. Tỉ lệ theo đáp án và phần app tự ước lượng để riêng, không cộng lẫn."""
    import html as _html

    def _khoi(tieu_de: str, so_dung: int, so_anh: int, tl: float, phu: str) -> str:
        mau = "#16a34a" if tl >= 90 else "#d97706" if tl >= 70 else "#dc2626"
        return (
            "<div class='sds-hero-top'>"
            f"<div><div class='sds-hero-label'>{tieu_de}</div>"
            f"<div class='sds-pct' style='color:{mau}'>{tl:.1f}%</div></div>"
            f"<div class='sds-hero-count'><b>{so_dung}</b> đúng · <b>{so_anh - so_dung}</b> sai / {so_anh} ảnh</div></div>"
            f"<div class='sds-bar'><div style='width:{tl:.1f}%;background:{mau}'></div></div>"
            f"<div class='sds-hero-sub'>{phu}</div>"
        )

    ra = ""
    if tk["so_anh"]:
        chip = "".join(
            f"<span class='sds-chip'>{_html.escape(b)} <b>{v['so_dung']}/{v['so_anh']}</b> · {v['ti_le']:.1f}%</span>"
            for b, v in tk["theo_bo"].items()
        )
        ra += "<div class='sds-hero'>" + _khoi(
            "🎯 Tỉ lệ đúng theo đáp án", tk["so_dung"], tk["so_anh"], tk["ti_le"],
            f"IoU trung bình {tk['iou_tb']:.3f}. Ảnh ĐÚNG khi mỗi tờ có khung app trùng với IoU ≥ {nguong_iou:g} và app "
            "không tìm thừa tờ (tờ nằm dưới bị che không tính là thừa). "
            f"Nếu để app tự chấm các ảnh này thì khớp đáp án ở <b>{tk['tu_cham_khop']}/{tk['so_anh']}</b> ảnh."
        ) + (f"<div class='sds-chips'>{chip}</div>" if len(tk["theo_bo"]) > 1 else "") + "</div>"
    u = tk["uoc"]
    if u["so_anh"]:
        ra += "<div class='sds-hero' style='margin-top:10px'>" + _khoi(
            "🤖 Tỉ lệ đúng do app tự chấm (ước lượng)", u["so_dung"], u["so_anh"], u["ti_le"],
            "Các ảnh này không có đáp án nên app tự xét: trong khung có đúng là giấy trắng không, cạnh khung có nằm trên mép giấy không, "
            "ngoài khung có sót tờ nào không. App có thể chấm nhầm; gặp ảnh nhầm thì gạt <b>Chấm nhầm</b> ở ảnh đó."
            + (f" Bạn đã sửa <b>{u['da_sua']}</b> ảnh." if u["da_sua"] else "")
        ) + "</div>"
    return ra + _CSS_HERO


_CSS_HERO = """
<style>
.sds-hero { font-family: Inter, system-ui, sans-serif; background: #fff; border: 1px solid #e2e8f0;
  border-radius: 16px; padding: 18px 22px; box-shadow: 0 4px 20px -2px rgba(15,23,42,.05); color: #0f172a; }
.sds-hero-top { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; }
.sds-hero-label { font-size: .85rem; font-weight: 600; color: #64748b; }
.sds-pct { font-size: 3rem; font-weight: 800; line-height: 1.05; letter-spacing: -.02em; }
.sds-hero-count { font-size: 1.05rem; color: #334155; padding-bottom: 6px; }
.sds-hero-count b { font-size: 1.4rem; }
.sds-bar { height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin: 12px 0 10px; }
.sds-bar > div { height: 100%; border-radius: 999px; }
.sds-hero-sub { font-size: .9rem; color: #334155; line-height: 1.6; }
.sds-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.sds-chip { background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 999px; padding: 4px 12px;
  font-size: .84rem; color: #334155; }
</style>
"""


def main() -> None:
    _inject_modern_ui_css()

    # --- Header gọn, không badge ---
    st.markdown(
        """
        <div class="sds-header">
            <div class="sds-brand">
                <div class="sds-logo">📄</div>
                <div>
                    <div class="sds-title">Smart Document Scanner</div>
                    <p class="sds-subtitle">Tách và nắn phẳng tài liệu • Đọc chữ bằng Tesseract • Chạy hàng loạt và chấm tỉ lệ đúng</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    che_do_lam_viec = st.segmented_control(
        "Chế độ", ["Một ảnh", "Hàng loạt (nhiều ảnh / thư mục)"], default="Một ảnh",
        key="che_do_lam_viec", label_visibility="collapsed",
    )
    if che_do_lam_viec and che_do_lam_viec.startswith("Hàng loạt"):
        _giao_dien_hang_loat()
        return

    # --- Khu vực Upload + Cài đặt nâng cao thu gọn bên phải ---
    with st.container(border=True):
        top_left, top_right = st.columns([3.4, 1.15], vertical_alignment="center")
        with top_left:
            st.markdown("**Tải ảnh tài liệu lên**")
        with top_right:
            with st.popover("⚙️ Cài đặt nâng cao", width="stretch"):
                st.markdown("**Thiết lập xử lý**")
                st.caption(f"Bản dò góc: {PHIEN_BAN_DO_GOC}")
                tu_dong_canny = st.toggle(
                    "Tự động chọn ngưỡng Canny (khuyên dùng)",
                    value=True,
                )
                if tu_dong_canny:
                    nguong_duoi: int | None = None
                    nguong_tren: int | None = None
                else:
                    nguong_duoi = st.slider("Ngưỡng dưới Canny", 0, 255, 50)
                    nguong_tren = st.slider("Ngưỡng trên Canny", 0, 255, 150)

                le_keo_ngoai_phan_tram = st.slider(
                    "Vùng đệm kéo góc ngoài ảnh (%)",
                    min_value=0,
                    max_value=60,
                    value=30,
                    step=5,
                    help="Mở rộng vùng xám quanh ảnh để kéo các góc giấy bị cắt ra ngoài viền ảnh.",
                )
                tu_dong_sap_xep = st.toggle(
                    "Tự động sắp xếp 4 góc (TL → TR → BR → BL)",
                    value=True,
                )
                lua_chon_mau_nen = st.radio(
                    "Màu bù phần góc ngoài viền ảnh",
                    options=["Trắng (khuyên dùng)", "Đen"],
                    index=0,
                )
                mau_nen_bu = (255, 255, 255) if lua_chon_mau_nen.startswith("Trắng") else (0, 0, 0)
                tim_nhieu_tai_lieu = st.toggle(
                    "Tự động tìm nhiều tài liệu trong một ảnh",
                    value=True,
                    help="Khi ảnh có từ 2 tờ trở lên, cho chọn và xử lý từng tờ riêng.",
                )
                _nut_tu_dong_luu("tu_dong_luu")
                to_trang_bi_che = st.toggle(
                    "Tô trắng phần tờ bị tờ khác che",
                    value=True,
                    help="Với tờ nằm dưới, phần bị che (và phần nằm ngoài ảnh) để trắng như bản scan.",
                )

        uploaded_file = st.file_uploader(
            "Tải ảnh tài liệu lên",
            type=LOAI_ANH,
            max_upload_size=20,
            help="Dung lượng tối đa: 20 MB. Nhận JPG, PNG, WebP, HEIC (iPhone), BMP, TIFF.",
            label_visibility="collapsed",
        )

    if uploaded_file is None:
        st.html(
            "<div class='sds-steps'>"
            "<div class='sds-step'><i>1</i><b>Tải ảnh lên</b><span>Ảnh chụp tài liệu (.jpg, .png, .webp, .heic, .bmp, .tif). "
            "Ảnh có nhiều tờ thì app tự tách từng tờ.</span></div>"
            "<div class='sds-step'><i>2</i><b>Kiểm tra 4 góc</b><span>Kéo các điểm tròn nếu khung chưa khít mép "
            "giấy; có thể kéo ra ngoài viền ảnh khi ảnh bị mất góc.</span></div>"
            "<div class='sds-step'><i>3</i><b>Tải kết quả</b><span>Ảnh kiểu bản scan (JPG/PNG/PDF) ở tab "
            "<i style='all:unset;font-weight:600'>Quét tài liệu</i>, chữ đọc được (TXT/Word) ở tab "
            "<i style='all:unset;font-weight:600'>Quét văn bản</i>.</span></div></div>"
        )
        return

    du_lieu_anh = uploaded_file.getvalue()
    try:
        anh_bgr = giai_ma_anh(du_lieu_anh)
    except ValueError as loi:
        luu_tru.ghi_loi("Đọc ảnh", loi, uploaded_file.name)
        goi_y = (" Ảnh HEIC cần thư viện pillow-heif: chạy `python -m pip install pillow-heif` rồi mở lại app."
                 if uploaded_file.name.lower().endswith((".heic", ".heif")) else "")
        st.error(f"Không đọc được ảnh **{uploaded_file.name}**. Tệp có thể bị hỏng, tải dở hoặc không phải ảnh. "
                 f"Hãy mở thử bằng trình xem ảnh, lưu lại dạng JPG rồi tải lên lần nữa.{goi_y}")
        return

    chieu_cao_goc, chieu_rong_goc = anh_bgr.shape[:2]
    file_hash = hashlib.md5(du_lieu_anh).hexdigest()[:12]
    # kèm phiên bản bộ dò: chép mã nguồn mới thì ảnh đang mở được dò lại, không giữ góc của bản cũ
    canny_sig = PHIEN_BAN_DO_GOC + ("_auto" if tu_dong_canny else f"_{nguong_duoi}_{nguong_tren}")

    try:
        ket_qua = phat_hien_4_goc(
            anh_bgr,
            nguong_canny_duoi=nguong_duoi,
            nguong_canny_tren=nguong_tren,
        )
    except Exception as loi:  # noqa: BLE001  # dò lỗi thì dùng cả ảnh để người dùng kéo góc tay
        luu_tru.ghi_loi("Dò 4 góc", loi, uploaded_file.name)
        ket_qua = KetQuaPhatHien(
            bon_goc=_lay_4_goc_toan_khung(chieu_rong_goc, chieu_cao_goc),
            kich_thuoc_goc={"rong": chieu_rong_goc, "cao": chieu_cao_goc}, ti_le_quy_doi={"x": 1.0, "y": 1.0},
            phuong_phap="toan_bo_anh", do_tin_cay=0.0, ti_le_dien_tich=1.0, cac_goc_noi=[90.0] * 4,
            thong_bao=f"Lỗi khi dò góc: {loi}", thieu_goc=True, can_chinh_thu_cong=True,
        )

    # --- Nhiều tài liệu trong một ảnh: tìm một lần cho mỗi ảnh ---
    multi_key = f"multi_docs_{file_hash}_{PHIEN_BAN_DO_GOC}"
    if tim_nhieu_tai_lieu and multi_key not in st.session_state:
        with st.spinner("Đang tìm các tài liệu trong ảnh..."):
            try:
                st.session_state[multi_key] = phat_hien_nhieu_tai_lieu(anh_bgr)
            except Exception as loi:  # noqa: BLE001  # lỗi bất ngờ thì quay về chế độ một tài liệu
                luu_tru.ghi_loi("Tìm nhiều tài liệu", loi, uploaded_file.name)
                st.session_state[multi_key] = []
    ds_tai_lieu = st.session_state.get(multi_key, []) if tim_nhieu_tai_lieu else []
    if tu_dong_canny and len(ds_tai_lieu) == 1 and not ds_tai_lieu[0].them_tay:
        ket_qua = _dung_khung_bo_do_nhieu_to(ket_qua, ds_tai_lieu[0], chieu_rong_goc, chieu_cao_goc)

    if st.session_state.get("active_file_hash") != file_hash:
        st.session_state["active_file_hash"] = file_hash
        st.session_state["active_canny_sig"] = canny_sig
        st.session_state["manual_corners"] = [list(diem) for diem in ket_qua.bon_goc]
        st.session_state["user_edited_corners"] = False
        st.session_state["editor_reset_gen"] = 0
        st.session_state["preview_uri"] = _tao_preview_data_uri(anh_bgr)
        st.session_state["active_doc"] = None
        if ket_qua.phuong_phap == "toan_bo_anh" and ket_qua.can_chinh_thu_cong:
            luu_tru.ghi_loi("Dò 4 góc", ket_qua.thong_bao, uploaded_file.name, canh_bao=True)
        st.session_state["corners_by_doc"] = {}
        st.session_state["edited_by_doc"] = {}
    elif st.session_state.get("active_canny_sig") != canny_sig:
        st.session_state["active_canny_sig"] = canny_sig
        # ngưỡng Canny chỉ ảnh hưởng chế độ một tài liệu ("full")
        if st.session_state.get("active_doc") in (None, "full"):
            if not st.session_state.get("user_edited_corners", False):
                st.session_state["manual_corners"] = [list(diem) for diem in ket_qua.bon_goc]
                st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1
        elif not st.session_state.get("edited_by_doc", {}).get("full", False):
            st.session_state.get("corners_by_doc", {}).pop("full", None)

    che_do_nhieu = len(ds_tai_lieu) >= 2 or any(t.them_tay for t in ds_tai_lieu)
    goc_tu_dong: dict[str, list] = {"full": [list(p) for p in ket_qua.bon_goc]}
    goc_tu_dong.update({f"d{i}": [list(p) for p in t.bon_goc] for i, t in enumerate(ds_tai_lieu)})
    ds_doc_id = [f"d{i}" for i in range(len(ds_tai_lieu))] if che_do_nhieu else []
    tuy_chon_doc = ds_doc_id + ["full"]
    if st.session_state.get("active_doc") not in tuy_chon_doc:
        _chuyen_tai_lieu(tuy_chon_doc[0], goc_tu_dong)
    doc_dang_chon = st.session_state["active_doc"]

    if che_do_nhieu:
        # --- Chọn tài liệu khi ảnh có nhiều tờ ---
        with st.container(border=True):
            col_tq, col_chon = st.columns([1.25, 1], vertical_alignment="top")
            with col_tq:
                tong_quan = _ve_tong_quan_tai_lieu(anh_bgr, ds_tai_lieu, goc_tu_dong, doc_dang_chon)
                # ảnh dọc không chiếm cả màn hình: giới hạn cao khoảng 560 px
                st.image(
                    _chuyen_sang_rgb(tong_quan),
                    caption="Khung xanh lá = tài liệu đang chỉnh",
                    width=max(200, min(760, int(560 * tong_quan.shape[1] / tong_quan.shape[0]))),
                )
            with col_chon:
                st.markdown(f"**Phát hiện {len(ds_tai_lieu)} tài liệu trong ảnh**")
                picker_key = f"doc_picker_{file_hash}"

                def _nhan_lua_chon(doc_id: str) -> str:
                    # Nhãn phải CỐ ĐỊNH trong suốt phiên làm việc với ảnh: một số bản Streamlit lưu giá trị ô chọn
                    # theo chữ hiển thị, nhãn đổi giữa chừng sẽ làm mất lựa chọn.
                    if doc_id == "full":
                        return _ten_tai_lieu(doc_id)
                    t = ds_tai_lieu[int(doc_id[1:])]
                    if t.them_tay:
                        return f"{_ten_tai_lieu(doc_id)} (thêm tay)"
                    ghi_chu = [f"tin cậy {t.do_tin_cay:.0%}"]
                    if t.bi_che:
                        ghi_chu.append("bị che một phần")
                    elif t.cham_vien_anh:
                        ghi_chu.append("chạm viền ảnh")
                    if t.chong_tai_lieu_khac:
                        ghi_chu.append("chỉ quét")
                    return f"{_ten_tai_lieu(doc_id)} ({', '.join(ghi_chu)})"

                nhan_theo_id = {d: _nhan_lua_chon(d) for d in tuy_chon_doc}
                id_theo_nhan = {v: k for k, v in nhan_theo_id.items()}

                def _khi_chon_tai_lieu() -> None:
                    # Giá trị trong session_state có thể là chữ hiển thị (tùy bản Streamlit): tra ngược ra mã tài liệu.
                    gia_tri = st.session_state.get(picker_key)
                    moi = gia_tri if gia_tri in goc_tu_dong else id_theo_nhan.get(gia_tri)
                    if moi is not None:
                        _chuyen_tai_lieu(moi, goc_tu_dong)

                if st.session_state.get(picker_key) != nhan_theo_id[doc_dang_chon]:
                    st.session_state[picker_key] = nhan_theo_id[doc_dang_chon]
                st.radio(
                    "Chọn tài liệu để chỉnh và xử lý",
                    options=[nhan_theo_id[d] for d in tuy_chon_doc],
                    key=picker_key,
                    on_change=_khi_chon_tai_lieu,
                )
                da_chinh = [
                    _ten_tai_lieu(d) for d in ds_doc_id
                    if st.session_state.get("edited_by_doc", {}).get(d)
                    or (d == doc_dang_chon and st.session_state.get("user_edited_corners"))
                ]
                if da_chinh:
                    st.caption("Đã chỉnh góc tay: " + ", ".join(da_chinh))
                b_them, b_xoa = st.columns(2)
                if b_them.button("➕ Thêm tài liệu", key=f"them_tl_{file_hash}", width="stretch",
                                 help="App tìm sót một tờ (hoặc gộp hai tờ làm một)? Thêm khung mới rồi kéo 4 góc."):
                    _them_tai_lieu_tay(multi_key, anh_bgr, goc_tu_dong)
                    st.rerun()
                if doc_dang_chon != "full" and b_xoa.button(
                        "🗑️ Bỏ tài liệu này", key=f"xoa_tl_{file_hash}", width="stretch",
                        help="Khung này không phải một tờ giấy (app nhận nhầm)."):
                    _bo_tai_lieu(multi_key, doc_dang_chon, file_hash, goc_tu_dong)
                    st.rerun()
                if doc_dang_chon != "full":
                    t_chon = ds_tai_lieu[int(doc_dang_chon[1:])]
                    if t_chon.them_tay:
                        st.info("Khung do bạn thêm: kéo 4 góc vào đúng mép tờ giấy.")
                    m1, m2 = st.columns(2)
                    m1.metric("Độ tin cậy", f"{t_chon.do_tin_cay:.0%}")
                    m2.metric("Tỉ lệ diện tích", f"{t_chon.ti_le_dien_tich:.0%}")
                    if t_chon.bi_che:
                        st.warning(
                            "Tờ này bị tờ khác đè: khung được dựng lại từ phần nhìn thấy"
                            + (", phần bị che để trắng." if to_trang_bi_che else ".")
                            + " Kiểm tra 4 góc."
                        )
                    elif t_chon.cham_vien_anh:
                        st.warning("Tờ này chạm viền ảnh nên có thể đã bị cắt mất một phần. Kiểm tra 4 góc.")
                    if t_chon.chong_tai_lieu_khac:
                        st.info("Tờ này chồng lên tờ khác nên chỉ nắn phẳng như bản scan, không đọc chữ.")
                st.caption(
                    "Mỗi tờ giữ góc và hướng xoay riêng; thiết lập cải thiện ảnh dùng chung. "
                    "Tờ đứng riêng mới đọc chữ; tờ chồng lên nhau chỉ quét. "
                    "Xuất PDF nhiều trang và đọc chữ tất cả các tờ ở tab Kết quả."
                )
    else:
        if tim_nhieu_tai_lieu and st.button(
                "➕ Ảnh có nhiều tờ mà app chỉ thấy một? Thêm tài liệu", key=f"them_tl0_{file_hash}",
                help="Tách thủ công: thêm khung cho từng tờ rồi kéo 4 góc của mỗi khung."):
            if not ds_tai_lieu:
                # chưa có tờ nào: giữ khung toàn ảnh hiện tại làm tờ thứ nhất
                st.session_state[multi_key] = [TaiLieuPhatHien(
                    bon_goc=[list(map(float, p)) for p in _goc_cua_tai_lieu("full", goc_tu_dong)],
                    ti_le_dien_tich=0.0, do_bam_canh=0.0, do_phu_giay=0.0, do_tin_cay=0.0, them_tay=True)]
            _them_tai_lieu_tay(multi_key, anh_bgr, goc_tu_dong)
            st.rerun()
        # --- Thông báo cảnh báo gọn ---
        if ket_qua.phuong_phap == "toan_bo_anh" and ket_qua.can_chinh_thu_cong:
            st.warning(
                "⚠️ Không phát hiện được mép tài liệu nên app đang giữ cả ảnh. Hãy kéo 4 góc ở tab Chỉnh góc, "
                "hoặc chụp lại trên nền tối hơn giấy, đủ sáng và thấy đủ 4 góc."
            )
        elif ket_qua.thieu_goc or ket_qua.can_chinh_thu_cong:
            st.warning(
                "⚠️ Ảnh chụp không đủ 4 góc giấy hoặc chụp sát nội dung bên trong.\n"
                "Vui lòng tự chỉnh 4 góc thủ công (có thể kéo ra ngoài viền ảnh) để không bị mất chữ."
            )
        else:
            st.success(f"✅ {ket_qua.thong_bao}")

        # --- Cụm 4 thẻ chỉ số nhỏ gọn ---
        ten_phuong_phap = {
            "tu_giac": "Tứ giác (Canny)",
            "ngoai_suy_goc": "Ngoại suy góc ngoài biên",
            "min_area_rect": "Hình chữ nhật bao nhỏ nhất",
            "toan_bo_anh": "Giữ toàn bộ khung ảnh",
        }.get(ket_qua.phuong_phap, ket_qua.phuong_phap)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Phương pháp", ten_phuong_phap)
        c2.metric("Độ tin cậy", f"{ket_qua.do_tin_cay:.0%}")
        c3.metric("Tỉ lệ diện tích", f"{ket_qua.ti_le_dien_tich:.0%}")
        c4.metric("Góc ngoài viền ảnh", str(ket_qua.so_goc_ngoai_bien))

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    # --- Khởi tạo trước các giá trị điều khiển để nắn phẳng & cải thiện luôn hoạt động dù đang ở tab nào ---
    bon_goc_hien_tai = st.session_state["manual_corners"]
    rotation_key = f"rotation_angle_{file_hash}_{doc_dang_chon}"
    if rotation_key not in st.session_state:
        st.session_state[rotation_key] = 0

    che_do_key = f"enhance_mode_{file_hash}"
    sang_key = f"enhance_bright_{file_hash}"
    net_key = f"enhance_sharp_{file_hash}"
    tuong_phan_key = f"enhance_contrast_{file_hash}"
    nguong_key = f"enhance_thresh_{file_hash}"
    bin_key = f"enhance_bin_method_{file_hash}"
    closing_key = f"enhance_closing_{file_hash}"
    nan_dong_key = f"enhance_nan_dong_{file_hash}"
    if nan_dong_key not in st.session_state:
        st.session_state[nan_dong_key] = True

    if che_do_key not in st.session_state:
        st.session_state[che_do_key] = "Scan (nền trắng, chữ đen)"
    if sang_key not in st.session_state:
        st.session_state[sang_key] = 0
    if tuong_phan_key not in st.session_state:
        st.session_state[tuong_phan_key] = 0
    if net_key not in st.session_state:
        st.session_state[net_key] = 1.0
    if nguong_key not in st.session_state:
        st.session_state[nguong_key] = 10
    if bin_key not in st.session_state:
        st.session_state[bin_key] = "Adaptive Threshold"
    if closing_key not in st.session_state:
        st.session_state[closing_key] = False

    # --- Khu vực làm việc 2 cột: Trái = Chỉnh sửa (Chỉnh góc, Xoay ảnh, Cải thiện ảnh) | Phải = Kết quả + Xuất tệp ---
    col_edit, col_preview = st.columns([1.06, 1.0], gap="medium")

    with col_edit:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-section-header">
                    <div class="card-section-title">CHỈNH SỬA TÀI LIỆU</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            tab_goc, tab_xoay, tab_cai_thien = st.tabs(
                ["✥ Chỉnh góc", "↻ Xoay ảnh", "✦ Cải thiện ảnh"]
            )

            with tab_goc:
                b1, b2, b3 = st.columns(3)
                if b1.button("🔄 Khôi phục", width="stretch"):
                    st.session_state["manual_corners"] = [list(diem) for diem in goc_tu_dong[doc_dang_chon]]
                    st.session_state["user_edited_corners"] = False
                    st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1
                    st.rerun()

                if b2.button("⬜ Toàn ảnh", width="stretch"):
                    st.session_state["manual_corners"] = _lay_4_goc_toan_khung(chieu_rong_goc, chieu_cao_goc)
                    st.session_state["user_edited_corners"] = True
                    st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1
                    st.rerun()

                if b3.button("📐 Sắp xếp góc", width="stretch"):
                    try:
                        goc_sap_xep = sap_xep_4_goc(st.session_state["manual_corners"]).tolist()
                        st.session_state["manual_corners"] = [
                            [round(float(x), 2), round(float(y), 2)] for x, y in goc_sap_xep
                        ]
                        st.session_state["user_edited_corners"] = True
                        st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1
                        st.rerun()
                    except Exception as loi:
                        st.error(f"Không thể sắp xếp 4 góc: {loi}")

                editor_key = f"corner_editor_{file_hash}_{st.session_state.get('editor_reset_gen', 0)}"
                preview_uri = st.session_state.get("preview_uri") or _tao_preview_data_uri(anh_bgr)

                editor_res = _CORNER_EDITOR(
                    key=editor_key,
                    data={
                        "image_b64": preview_uri,
                        "orig_w": int(chieu_rong_goc),
                        "orig_h": int(chieu_cao_goc),
                        "corners": st.session_state["manual_corners"],
                        "pad_ratio": float(le_keo_ngoai_phan_tram) / 100.0,
                    },
                    on_corners_change=lambda: _dong_bo_goc_tu_canvas(editor_key),
                )

                if editor_res.corners is not None and len(editor_res.corners) == 4:
                    goc_moi = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in editor_res.corners]
                    if goc_moi != st.session_state["manual_corners"]:
                        st.session_state["manual_corners"] = goc_moi
                        st.session_state["user_edited_corners"] = True

                bon_goc_hien_tai = st.session_state["manual_corners"]


            with tab_xoay:
                st.markdown("**Xoay tài liệu**")
                r1, r2, r3 = st.columns(3)
                if r1.button("↶ Xoay trái 90°", key=f"rotate_left_{file_hash}", width="stretch"):
                    st.session_state[rotation_key] = (st.session_state[rotation_key] - 90) % 360
                if r2.button("⟲ Đặt lại", key=f"rotate_reset_{file_hash}", width="stretch"):
                    st.session_state[rotation_key] = 0
                if r3.button("↷ Xoay phải 90°", key=f"rotate_right_{file_hash}", width="stretch"):
                    st.session_state[rotation_key] = (st.session_state[rotation_key] + 90) % 360
                st.caption(f"Hướng xoay hiện tại: {int(st.session_state[rotation_key])}°")

            with tab_cai_thien:
                st.toggle(
                    "Tự xoay đúng chiều & nắn thẳng dòng chữ",
                    key=nan_dong_key,
                    help=(
                        "Dò các dòng chữ: xoay trang về đúng chiều đọc (nếu chưa xoay tay ở tab Xoay ảnh), "
                        "xoay theo độ nghiêng chung rồi kéo phẳng chỗ giấy cong để dòng chữ nằm ngang."
                    ),
                )
                st.radio(
                    "Chế độ hiển thị tài liệu",
                    options=list(CHE_DO_MAP.keys()),
                    horizontal=True,
                    key=che_do_key,
                )

                c_sang, c_tuong_phan = st.columns(2)
                c_sang.slider("Độ sáng", -100, 100, step=5, key=sang_key)
                la_den_trang = st.session_state[che_do_key] == "Đen trắng (Nhị phân)"
                c_tuong_phan.slider(
                    "Tương phản", -100, 100, step=5, key=tuong_phan_key, disabled=la_den_trang,
                    help="Ảnh đen trắng chỉ có 2 mức nên không chỉnh được tương phản; hãy dùng Mức ngưỡng."
                    if la_den_trang else "Tăng: chữ đậm và nền sáng tách nhau rõ hơn. Giảm: ảnh dịu hơn.",
                )
                c_param2, c_param3 = st.columns(2)
                c_param2.slider("Độ nét", 0.0, 3.0, step=0.2, key=net_key)

                if st.session_state[che_do_key] == "Scan (nền trắng, chữ đen)":
                    c_param3.slider("Độ đậm chữ", 2, 30, step=1, key=nguong_key)
                elif st.session_state[che_do_key] == "Đen trắng (Nhị phân)":
                    c_param3.slider(
                        "Mức ngưỡng", 2, 30, step=1, key=nguong_key,
                        help="Adaptive: cao hơn thì ít điểm đen hơn (chữ mảnh, sạch nền). Otsu: cao hơn thì chữ đậm hơn.",
                    )
                    st.radio(
                        "Thuật toán nhị phân hóa",
                        options=["Adaptive Threshold", "Otsu"],
                        horizontal=True,
                        key=bin_key,
                    )
                else:
                    c_param3.caption("Mức ngưỡng chỉ áp dụng ở chế độ Đen trắng / Scan.")

                # Scan / Đen trắng tự ước lượng nền bằng phép đóng bên trong, nên tùy chọn này chỉ có ở Màu / Xám
                if st.session_state[che_do_key] in ("Màu (khử bóng)", "Xám (CLAHE)"):
                    st.checkbox(
                        "Dùng Morphological Closing ước lượng nền (khử bóng đậm tốt hơn)",
                        key=closing_key,
                    )

    # --- Tính toán nắn phẳng & cải thiện ảnh ---
    so_goc_ngoai = dem_goc_ngoai_bien(bon_goc_hien_tai, chieu_rong_goc, chieu_cao_goc)
    scanned_bgr: np.ndarray | None = None
    goc_da_chuan_hoa = None
    loi_nan_goc: str | None = None

    try:
        goc_da_chuan_hoa = chuan_hoa_4_goc_thu_cong(
            bon_goc_hien_tai,
            chieu_rong=chieu_rong_goc,
            chieu_cao=chieu_cao_goc,
            tu_dong_sap_xep=tu_dong_sap_xep,
            cho_phep_ngoai_bien=True,
        )
        scanned_bgr = nan_phoi_canh(
            anh_bgr,
            goc_da_chuan_hoa,
            tu_dong_sap_xep=False,
            cho_phep_ngoai_bien=True,
            mau_nen=mau_nen_bu,
            canh_dai_toi_thieu=CANH_DAI_TOI_THIEU_KHI_NAN,
        )
        t_dang_chon = _thong_tin_tai_lieu(doc_dang_chon, ds_tai_lieu)
        if to_trang_bi_che and t_dang_chon is not None and t_dang_chon.vung_thay:
            scanned_bgr = nan_phoi_canh_to_trang_phan_bi_che(
                scanned_bgr, goc_da_chuan_hoa, t_dang_chon.vung_thay, mau_nen=mau_nen_bu
            )
    except ValueError as loi:
        loi_nan_goc = str(loi)

    ket_qua_anh: np.ndarray | None = None
    anh_hien_thi = None
    trang_thai_nan_dong: str | None = None
    che_do_label = st.session_state[che_do_key]

    if scanned_bgr is not None:
        scanned_bgr = _xoay_anh(scanned_bgr, int(st.session_state[rotation_key]))
        if st.session_state[nan_dong_key]:
            scanned_bgr, trang_thai_nan_dong = _nan_dong_chu_cache(
                scanned_bgr, int(st.session_state[rotation_key]) == 0,  # đã xoay tay thì không tự xoay chiều
                # không tìm được mép giấy, còn lẫn cả nền: không đoán chữ ngược hay xuôi
                not (ket_qua.phuong_phap == "toan_bo_anh" and ket_qua.can_chinh_thu_cong
                     and bon_goc_hien_tai == ket_qua.bon_goc),
            )
        che_do_chon = CHE_DO_MAP[che_do_label]
        phuong_phap_bin = (
            "adaptive" if str(st.session_state[bin_key]).startswith("Adaptive") else "otsu"
        )

        ket_qua_anh = _chay_cai_thien_anh(
            scanned_bgr,
            che_do=che_do_chon,
            do_sang=float(st.session_state[sang_key]),
            do_net=float(st.session_state[net_key]),
            muc_nguong=int(st.session_state[nguong_key]),
            phuong_phap_bin=phuong_phap_bin,
            dung_closing_nen=bool(st.session_state[closing_key]),
            tuong_phan=float(st.session_state[tuong_phan_key]),
        )
        anh_hien_thi = (
            _chuyen_sang_rgb(ket_qua_anh)
            if ket_qua_anh.ndim == 3
            else ket_qua_anh
        )
    else:
        che_do_chon = "mau"

    tham_so_cai_thien = {
        "che_do": CHE_DO_MAP[che_do_label],
        "do_sang": float(st.session_state[sang_key]),
        "do_net": float(st.session_state[net_key]),
        "muc_nguong": int(st.session_state[nguong_key]),
        "phuong_phap_bin": "adaptive" if str(st.session_state[bin_key]).startswith("Adaptive") else "otsu",
        "dung_closing_nen": bool(st.session_state[closing_key]),
        "tuong_phan": float(st.session_state[tuong_phan_key]),
    }
    # chữ ký trạng thái của mọi tờ: đổi góc / xoay / thiết lập thì kết quả "tất cả tài liệu" cũ hết hiệu lực
    chu_ky_tat_ca = hashlib.md5(repr((
        [_goc_cua_tai_lieu(d, goc_tu_dong) for d in ds_doc_id],
        [st.session_state.get(f"rotation_angle_{file_hash}_{d}", 0) for d in ds_doc_id],
        sorted(tham_so_cai_thien.items()), mau_nen_bu, tu_dong_sap_xep, to_trang_bi_che,
        bool(st.session_state[nan_dong_key]),
    )).encode()).hexdigest()[:12]
    chi_quet = che_do_nhieu and _chi_quet(doc_dang_chon, ds_tai_lieu)
    ds_doc_doc_chu = [d for d in ds_doc_id if not _chi_quet(d, ds_tai_lieu)]

    # --- Cột phải: Kết quả (Quét tài liệu, So sánh Trước / Sau, Các bước xử lý) + Xuất tệp ở dưới ---
    with col_preview:
        with st.container(border=True):
            st.markdown(
                """
                <div class="card-section-header">
                    <div class="card-section-title">KẾT QUẢ</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if so_goc_ngoai > 0:
                st.info(
                    f"Đang nắn phẳng với {so_goc_ngoai} góc nằm ngoài viền ảnh; "
                    f"phần khuyết góc được tự động bù nền {lua_chon_mau_nen.split(' ')[0].lower()} để giữ trọn chữ."
                )

            if loi_nan_goc is not None:
                st.error(f"Không thể nắn phối cảnh với 4 góc hiện tại: {loi_nan_goc}")

            tab_anh_chinh, tab_ocr, tab_phan_tich = st.tabs(
                ["Quét tài liệu", "Quét văn bản", "Phân tích ảnh"],
                on_change="rerun",
                key=f"result_tabs_{file_hash}",
            )

            # Tab 1: Kết quả quét tài liệu và tải ảnh/PDF.
            with tab_anh_chinh:
                if anh_hien_thi is not None and scanned_bgr is not None:
                    st.image(
                        anh_hien_thi,
                        caption=(
                            (f"{_ten_tai_lieu(doc_dang_chon)} • " if che_do_nhieu else "")
                            + f"Kết quả • {che_do_label} • {scanned_bgr.shape[1]} × {scanned_bgr.shape[0]} px"
                            + (f" • {trang_thai_nan_dong}" if trang_thai_nan_dong else "")
                        ),
                        width="stretch",
                    )

                if ket_qua_anh is not None:
                    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                    with st.container(border=True):
                        st.markdown("**Xuất tệp**")

                        du_lieu_pdf, loi_pdf = _tao_pdf_hoac_bao_loi([ket_qua_anh], uploaded_file.name)
                        du_lieu_jpg = ma_hoa_anh(ket_qua_anh, ".jpg", chat_luong_jpeg=95)
                        if loi_pdf is not None:
                            st.error(f"Không tạo được PDF: {loi_pdf}. Bạn vẫn tải được JPG/PNG; "
                                     "chi tiết ở mục Nhật ký lỗi cuối trang.")

                        dl1, dl2, dl3 = st.columns(3)
                        dl1.download_button(
                            "📥 Tải JPG",
                            data=du_lieu_jpg,
                            file_name=f"scanned_{che_do_chon}.jpg",
                            mime="image/jpeg",
                            type="primary",
                            width="stretch",
                        )
                        dl2.download_button(
                            "📥 Tải PNG",
                            data=ma_hoa_anh(ket_qua_anh, ".png"),
                            file_name=f"scanned_{che_do_chon}.png",
                            mime="image/png",
                            width="stretch",
                        )
                        dl3.download_button(
                            "📄 Tải PDF",
                            data=du_lieu_pdf or b"",
                            file_name=f"scanned_{che_do_chon}.pdf",
                            mime="application/pdf",
                            width="stretch",
                            disabled=du_lieu_pdf is None,
                        )
                        ten_to = "scan" if doc_dang_chon == "full" else f"to_{int(doc_dang_chon[1:]) + 1}"
                        _tu_dong_luu(uploaded_file.name, file_hash,
                                     {f"{ten_to}.jpg": du_lieu_jpg, f"{ten_to}.pdf": du_lieu_pdf})

                if che_do_nhieu:
                    with st.container(border=True):
                        st.markdown(f"**Xuất tất cả {len(ds_doc_id)} tài liệu**")
                        pdf_all_key = f"pdf_all_{file_hash}"
                        if st.button("Tạo PDF nhiều trang (mỗi tờ một trang)", key=f"btn_{pdf_all_key}"):
                            with st.spinner("Đang nắn phẳng và cải thiện từng tờ..."):
                                xu_ly = _xu_ly_tat_ca_tai_lieu(
                                    anh_bgr, ds_doc_id, goc_tu_dong, file_hash,
                                    tham_so_cai_thien, mau_nen_bu, tu_dong_sap_xep,
                                    ds_tai_lieu, to_trang_bi_che, bool(st.session_state[nan_dong_key]),
                                )
                            loi = [f"{_ten_tai_lieu(d)}: {e}" for d, _, _, e in xu_ly if e]
                            anh_ok = [a for _, _, a, e in xu_ly if a is not None]
                            pdf_all = None
                            if anh_ok:
                                pdf_all, loi_pdf_all = _tao_pdf_hoac_bao_loi(anh_ok, uploaded_file.name)
                                if loi_pdf_all is not None:
                                    loi.append(f"PDF tất cả tài liệu: {loi_pdf_all}")
                            for dong_loi in loi:
                                luu_tru.ghi_loi("Xuất tất cả tài liệu", dong_loi, uploaded_file.name)
                            st.session_state[pdf_all_key] = (chu_ky_tat_ca, pdf_all, loi)
                        da_luu = st.session_state.get(pdf_all_key)
                        if da_luu is not None:
                            for dong_loi in da_luu[2]:
                                st.error(f"Lỗi: {dong_loi}")
                            if da_luu[0] != chu_ky_tat_ca:
                                st.caption("Góc, hướng xoay hoặc thiết lập đã đổi: bấm lại để tạo PDF mới.")
                            elif da_luu[1] is not None:
                                st.download_button(
                                    "📄 Tải PDF tất cả tài liệu",
                                    data=da_luu[1],
                                    file_name=f"tat_ca_tai_lieu_{che_do_chon}.pdf",
                                    mime="application/pdf",
                                    type="primary",
                                    width="stretch",
                                )
                                _tu_dong_luu(uploaded_file.name, file_hash, {"tat_ca_tai_lieu.pdf": da_luu[1]})

            # Tab 2: Cho phép chọn OCR toàn ảnh hoặc khoanh một vùng duy nhất.
            if tab_ocr.open and chi_quet:
                with tab_ocr:
                    st.info(
                        f"{_ten_tai_lieu(doc_dang_chon)} chồng lên tờ khác nên chỉ quét (nắn phẳng), không đọc chữ. "
                        "Ảnh đã nắn ở tab Quét tài liệu."
                        + (
                            f" Chọn một tờ đứng riêng ({', '.join(_ten_tai_lieu(d) for d in ds_doc_doc_chu)}) để đọc chữ."
                            if ds_doc_doc_chu else " Ảnh này không có tờ nào đứng riêng để đọc chữ."
                        )
                    )
            elif tab_ocr.open:
                with tab_ocr:
                    anh_ocr = ket_qua_anh if ket_qua_anh is not None else anh_bgr
                    nguon_ocr = "Ảnh đã xử lý" if ket_qua_anh is not None else "Ảnh gốc"
                    ocr_image_hash = hashlib.md5(
                        ma_hoa_anh(anh_ocr, ".png")
                    ).hexdigest()[:10]
                    mode_key = f"ocr_mode_{file_hash}_{ocr_image_hash}"
                    if mode_key not in st.session_state:
                        st.session_state[mode_key] = "Toàn bộ ảnh"

                    with st.container(border=True):
                        info_col, mode_col = st.columns([1.5, 1.4], vertical_alignment="center")
                        with info_col:
                            st.markdown(f"**Nguồn nhận diện:** {nguon_ocr}")
                            st.caption(
                                f"Kích thước ảnh: {anh_ocr.shape[1]} × "
                                f"{anh_ocr.shape[0]} px"
                            )
                        with mode_col:
                            st.radio(
                                "Phạm vi nhận diện",
                                options=["Toàn bộ ảnh", "Khoanh một vùng"],
                                horizontal=True,
                                key=mode_key,
                                label_visibility="visible",
                            )

                        # Tesseract đọc chính (offline); Gemini chỉ là bước soát lỗi tùy chọn sau khi đã có kết quả.
                        engine_ocr = ENGINE_TESS
                        engine_slug = "t"
                        anh_mau = (
                            scanned_bgr
                            if scanned_bgr is not None and scanned_bgr.shape[:2] == anh_ocr.shape[:2]
                            else None
                        )
                        if st.session_state[mode_key] == "Toàn bộ ảnh":
                            # OCR toàn trang tự chạy một lần cho mỗi ảnh; giữ kết quả khi đổi tab.
                            full_result_key = f"ocr_full_result_{file_hash}_{ocr_image_hash}{engine_slug}"
                            full_status_key = f"ocr_full_status_{file_hash}_{ocr_image_hash}{engine_slug}"
                            full_error_key = f"ocr_full_error_{file_hash}_{ocr_image_hash}{engine_slug}"

                            if full_status_key not in st.session_state:
                                try:
                                    with st.spinner("Đang nhận diện văn bản trên toàn bộ ảnh..."):
                                        full_result = _chay_nhan_dien(anh_ocr, anh_mau, engine_ocr)
                                    st.session_state[full_result_key] = full_result
                                    st.session_state[full_status_key] = "done" if full_result else "empty"
                                except ImportError as loi:
                                    st.session_state[full_status_key] = "error"
                                    st.session_state[full_error_key] = str(loi)
                                    luu_tru.ghi_loi("Đọc chữ", loi, uploaded_file.name)
                                except Exception as loi:
                                    st.session_state[full_status_key] = "error"
                                    st.session_state[full_error_key] = str(loi)
                                    luu_tru.ghi_loi("Đọc chữ", loi, uploaded_file.name)

                            if st.session_state.get(full_status_key) == "error":
                                st.error(
                                    "Chưa thể nhận diện văn bản. Chi tiết: "
                                    + st.session_state.get(full_error_key, "Lỗi không xác định.")
                                )
                            else:
                                full_result = st.session_state.get(full_result_key, [])
                                if not full_result:
                                    st.warning("Không tìm thấy văn bản phù hợp trên ảnh. Hãy thử ảnh rõ nét hơn.")
                                else:
                                    st.markdown("**Vùng văn bản được phát hiện**")
                                    full_preview = ve_khung_ocr(anh_ocr, full_result)
                                    st.image(
                                        _chuyen_sang_rgb(full_preview),
                                        caption=f"Đã phát hiện {len(full_result)} dòng/vùng văn bản trên toàn ảnh",
                                        width="stretch",
                                    )
                                    full_text_key = f"ocr_full_text_{file_hash}_{ocr_image_hash}{engine_slug}"
                                    if full_text_key not in st.session_state:
                                        st.session_state[full_text_key] = _van_ban_tu_ket_qua(full_result)
                                    st.markdown("**Kiểm tra và chỉnh sửa nội dung**")
                                    st.text_area(
                                        "Văn bản nhận diện",
                                        height=230,
                                        key=full_text_key,
                                        placeholder="Văn bản nhận diện sẽ xuất hiện ở đây...",
                                    )
                                    full_edited_text = st.session_state.get(full_text_key, "")
                                    ten_vb = "van_ban" if doc_dang_chon == "full" else f"van_ban_to_{int(doc_dang_chon[1:]) + 1}"
                                    _tu_dong_luu(uploaded_file.name, file_hash,
                                                 {f"{ten_vb}.txt": tao_file_txt(full_edited_text)})
                                    full_ex1, full_ex2 = st.columns(2)
                                    full_ex1.download_button(
                                        "📄 Tải tệp TXT",
                                        data=tao_file_txt(full_edited_text),
                                        file_name="van_ban_nhan_dien_toan_anh.txt",
                                        mime="text/plain",
                                        width="stretch",
                                    )
                                    try:
                                        full_docx = tao_file_docx(full_edited_text)
                                        full_ex2.download_button(
                                            "📝 Tải tệp Word",
                                            data=full_docx,
                                            file_name="van_ban_nhan_dien_toan_anh.docx",
                                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                            type="primary",
                                            width="stretch",
                                        )
                                    except ImportError:
                                        full_ex2.warning("Chưa cài thư viện python-docx.")
                                    _khu_sua_bang_gemini(
                                        anh_ocr, anh_mau, full_result, full_text_key,
                                        f"suagem_{file_hash}_{ocr_image_hash}",
                                    )

                        else:
                            # Chọn đúng một vùng; vùng mới thay thế vùng cũ.
                            region_key = f"ocr_region_{file_hash}_{ocr_image_hash}"
                            region_editor_key = f"ocr_region_editor_{file_hash}_{ocr_image_hash}"
                            status_key = f"ocr_region_status_{file_hash}_{ocr_image_hash}"
                            error_key = f"ocr_region_error_{file_hash}_{ocr_image_hash}"
                            text_key = f"ocr_region_text_{file_hash}_{ocr_image_hash}"

                            preview_uri = _tao_preview_data_uri(anh_ocr, kich_thuoc_toi_da=1000)
                            current_region = st.session_state.get(region_key)
                            region_res = _OCR_REGION_EDITOR(
                                key=region_editor_key,
                                data={
                                    "image_b64": preview_uri,
                                    "orig_w": int(anh_ocr.shape[1]),
                                    "orig_h": int(anh_ocr.shape[0]),
                                    "selection": current_region,
                                },
                            )

                            selected_region = getattr(region_res, "selection", None)
                            if isinstance(selected_region, dict):
                                try:
                                    selected_region = {
                                        "x": max(0, int(selected_region["x"])),
                                        "y": max(0, int(selected_region["y"])),
                                        "w": max(1, int(selected_region["w"])),
                                        "h": max(1, int(selected_region["h"])),
                                    }
                                    if selected_region != current_region:
                                        st.session_state[region_key] = selected_region
                                        st.session_state.pop(status_key, None)
                                        st.session_state.pop(error_key, None)
                                        st.session_state.pop(text_key, None)
                                except (KeyError, TypeError, ValueError):
                                    selected_region = current_region
                            else:
                                selected_region = current_region

                            if not selected_region:
                                st.info("Khoanh một hình chữ nhật quanh vùng văn bản cần nhận diện.")
                            else:
                                x = max(0, min(int(selected_region["x"]), anh_ocr.shape[1] - 1))
                                y = max(0, min(int(selected_region["y"]), anh_ocr.shape[0] - 1))
                                w = max(1, min(int(selected_region["w"]), anh_ocr.shape[1] - x))
                                h = max(1, min(int(selected_region["h"]), anh_ocr.shape[0] - y))
                                crop_ocr = anh_ocr[y:y + h, x:x + w]

                                if crop_ocr.size == 0:
                                    st.warning("Vùng chọn không hợp lệ. Hãy khoanh lại vùng khác.")
                                else:
                                    crop_hash = hashlib.md5(ma_hoa_anh(crop_ocr, ".png")).hexdigest()[:10] + engine_slug
                                    result_key = f"ocr_region_result_{file_hash}_{ocr_image_hash}_{crop_hash}"
                                    crop_status_key = f"{status_key}_{crop_hash}"
                                    crop_error_key = f"{error_key}_{crop_hash}"
                                    crop_text_key = f"{text_key}_{crop_hash}"

                                    crop_mau = anh_mau[y:y + h, x:x + w] if anh_mau is not None else None
                                    if crop_status_key not in st.session_state:
                                        try:
                                            with st.spinner("Đang nhận diện vùng văn bản đã chọn..."):
                                                region_result = _chay_nhan_dien(crop_ocr, crop_mau, engine_ocr)
                                            st.session_state[result_key] = region_result
                                            st.session_state[crop_status_key] = "done" if region_result else "empty"
                                        except ImportError as loi:
                                            st.session_state[crop_status_key] = "error"
                                            st.session_state[crop_error_key] = str(loi)
                                            luu_tru.ghi_loi("Đọc chữ", loi, uploaded_file.name)
                                        except Exception as loi:
                                            st.session_state[crop_status_key] = "error"
                                            st.session_state[crop_error_key] = str(loi)
                                            luu_tru.ghi_loi("Đọc chữ", loi, uploaded_file.name)

                                    if st.session_state.get(crop_status_key) == "error":
                                        st.error(
                                            "Chưa thể nhận diện vùng đã chọn. Chi tiết: "
                                            + st.session_state.get(crop_error_key, "Lỗi không xác định.")
                                        )
                                    else:
                                        region_result = st.session_state.get(result_key, [])
                                        if not region_result:
                                            st.warning("Không tìm thấy văn bản trong vùng đã chọn. Hãy khoanh lại vùng rõ nét hơn.")
                                        else:
                                            st.markdown("**Vùng được chọn để nhận diện**")
                                            st.image(
                                                _chuyen_sang_rgb(crop_ocr),
                                                caption=f"Vùng cắt • {w} × {h} px",
                                                width="stretch",
                                            )
                                            recognized_text = _van_ban_tu_ket_qua(region_result)
                                            if crop_text_key not in st.session_state:
                                                st.session_state[crop_text_key] = recognized_text
                                            st.markdown("**Kiểm tra và chỉnh sửa nội dung**")
                                            st.text_area(
                                                "Văn bản nhận diện",
                                                height=230,
                                                key=crop_text_key,
                                                placeholder="Văn bản nhận diện sẽ xuất hiện ở đây...",
                                            )
                                            edited_text = st.session_state.get(crop_text_key, "")
                                            ex1, ex2 = st.columns(2)
                                            ex1.download_button(
                                                "📄 Tải tệp TXT",
                                                data=tao_file_txt(edited_text),
                                                file_name="van_ban_nhan_dien_vung_chon.txt",
                                                mime="text/plain",
                                                width="stretch",
                                            )
                                            try:
                                                docx_data = tao_file_docx(edited_text)
                                                ex2.download_button(
                                                    "📝 Tải tệp Word",
                                                    data=docx_data,
                                                    file_name="van_ban_nhan_dien_vung_chon.docx",
                                                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                                    type="primary",
                                                    width="stretch",
                                                )
                                            except ImportError:
                                                ex2.warning("Chưa cài thư viện python-docx.")
                                            _khu_sua_bang_gemini(
                                                crop_ocr, crop_mau, region_result, crop_text_key, f"suagem_{crop_hash}",
                                            )

                    if che_do_nhieu and len(ds_doc_doc_chu) >= 2:
                        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                        with st.container(border=True):
                            st.markdown(f"**Đọc chữ tất cả {len(ds_doc_doc_chu)} tờ đứng riêng**")
                            if len(ds_doc_doc_chu) < len(ds_doc_id):
                                st.caption("Bỏ qua các tờ chồng lên nhau (chỉ quét).")
                            st.caption("Đọc bằng Tesseract, mỗi tờ đọc riêng.")
                            ocr_all_key = f"ocr_all_{file_hash}_{engine_slug}"
                            if st.button("Đọc tất cả tài liệu", key=f"btn_{ocr_all_key}", type="primary"):
                                xu_ly = _xu_ly_tat_ca_tai_lieu(
                                    anh_bgr, ds_doc_doc_chu, goc_tu_dong, file_hash,
                                    tham_so_cai_thien, mau_nen_bu, tu_dong_sap_xep,
                                    ds_tai_lieu, to_trang_bi_che, bool(st.session_state[nan_dong_key]),
                                )
                                phan: list[str] = []
                                tien_do = st.progress(0.0, text="Đang đọc...")
                                for so, (doc_id, phang, da_xu_ly, loi_tl) in enumerate(xu_ly, start=1):
                                    tieu_de = f"===== {_ten_tai_lieu(doc_id)} ====="
                                    if loi_tl:
                                        phan.append(f"{tieu_de}\n[Không nắn phẳng được: {loi_tl}]")
                                    else:
                                        try:
                                            kq_tl = _chay_nhan_dien(da_xu_ly, phang, engine_ocr)
                                            phan.append(f"{tieu_de}\n{_van_ban_tu_ket_qua(kq_tl)}")
                                        except Exception as loi:  # noqa: BLE001
                                            phan.append(f"{tieu_de}\n[Lỗi nhận diện: {loi}]")
                                            luu_tru.ghi_loi("Đọc chữ", loi, uploaded_file.name)
                                    tien_do.progress(so / len(xu_ly), text=f"Đã đọc {so}/{len(xu_ly)} tài liệu")
                                tien_do.empty()
                                st.session_state[ocr_all_key] = chu_ky_tat_ca
                                st.session_state[f"{ocr_all_key}_text"] = "\n\n".join(phan)
                            if f"{ocr_all_key}_text" in st.session_state:
                                if st.session_state.get(ocr_all_key) != chu_ky_tat_ca:
                                    st.caption("Góc, hướng xoay hoặc thiết lập đã đổi sau lần đọc này: bấm lại để cập nhật.")
                                st.text_area("Văn bản tất cả tài liệu", height=260, key=f"{ocr_all_key}_text")
                                van_ban_all = st.session_state.get(f"{ocr_all_key}_text", "")
                                _tu_dong_luu(uploaded_file.name, file_hash,
                                             {"van_ban_tat_ca.txt": tao_file_txt(van_ban_all)})
                                a1, a2 = st.columns(2)
                                a1.download_button(
                                    "📄 Tải TXT (tất cả)",
                                    data=tao_file_txt(van_ban_all),
                                    file_name="van_ban_tat_ca_tai_lieu.txt",
                                    mime="text/plain",
                                    width="stretch",
                                    key=f"dl_txt_{ocr_all_key}",
                                )
                                try:
                                    a2.download_button(
                                        "📝 Tải Word (tất cả)",
                                        data=tao_file_docx(van_ban_all),
                                        file_name="van_ban_tat_ca_tai_lieu.docx",
                                        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                                        width="stretch",
                                        key=f"dl_docx_{ocr_all_key}",
                                    )
                                except ImportError:
                                    a2.warning("Chưa cài python-docx.")

            # Tab 3: Gom phần so sánh và các bước xử lý ảnh vào cùng một tab.
            if tab_phan_tich.open:
                with tab_phan_tich:
                    tab_so_sanh, tab_cac_buoc = st.tabs(
                        ["So sánh Trước / Sau", "Các bước xử lý"]
                    )

                    with tab_so_sanh:
                        if anh_hien_thi is not None and scanned_bgr is not None:
                            col_b, col_a = st.columns(2)
                            col_b.image(
                                _chuyen_sang_rgb(scanned_bgr),
                                caption="Ngay sau nắn phẳng",
                                width="stretch",
                            )
                            col_a.image(
                                anh_hien_thi,
                                caption="Sau khi cải thiện chất lượng",
                                width="stretch",
                            )
                            if goc_da_chuan_hoa is not None:
                                khung_ve = ve_khung_4_goc(
                                    anh_bgr, goc_da_chuan_hoa, le_hien_thi=20
                                )
                                st.image(
                                    _chuyen_sang_rgb(khung_ve),
                                    caption="4 góc áp dụng",
                                    width="stretch",
                                )

                    with tab_cac_buoc:
                        anh_resize, _, _ = thu_nho_anh_de_tim_goc(anh_bgr)
                        gray = cv2.cvtColor(anh_resize, cv2.COLOR_BGR2GRAY)
                        blur = cv2.GaussianBlur(gray, (5, 5), 0)
                        edges = cv2.Canny(
                            blur,
                            50 if nguong_duoi is None else int(nguong_duoi),
                            150 if nguong_tren is None else int(nguong_tren),
                        )
                        closed_edges = trich_xuat_bien_dong(
                            anh_resize,
                            nguong_canny_duoi=nguong_duoi,
                            nguong_canny_tren=nguong_tren,
                        )
                        _, paper_mask = cv2.threshold(
                            blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                        )

                        s1, s2 = st.columns(2)
                        with s1:
                            st.image(
                                _chuyen_sang_rgb(anh_bgr),
                                caption="Ảnh gốc (EXIF)",
                                width="stretch",
                            )
                            st.image(blur, caption="Gaussian Blur", width="stretch")
                            st.image(
                                closed_edges,
                                caption="Morphological Closing",
                                width="stretch",
                            )
                        with s2:
                            st.image(gray, caption="Grayscale", width="stretch")
                            st.image(edges, caption="Canny Edge", width="stretch")
                            st.image(
                                paper_mask,
                                caption="Phân ngưỡng Otsu",
                                width="stretch",
                            )


def _chay_app() -> None:
    try:
        main()
    except Exception as loi:  # noqa: BLE001  # lỗi chưa lường trước: ghi nhật ký, báo dễ hiểu thay vì màn hình lỗi đỏ
        luu_tru.ghi_loi("Lỗi chưa xử lý", loi)
        st.error(f"App gặp lỗi ngoài dự kiến: {type(loi).__name__}: {loi}. Hãy tải lại trang và thử ảnh khác; "
                 "nếu vẫn lỗi, gửi kèm nhật ký bên dưới khi báo lỗi.")
    _khu_nhat_ky()


if __name__ == "__main__":
    _chay_app()