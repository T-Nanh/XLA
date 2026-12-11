from __future__ import annotations

import base64
import hashlib
import io

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from corner_warp import (
    chuan_hoa_4_goc_thu_cong,
    dem_goc_ngoai_bien,
    giai_ma_anh,
    ma_hoa_anh,
    nan_phoi_canh,
    phat_hien_4_goc,
    sap_xep_4_goc,
    thu_nho_anh_de_tim_goc,
    trich_xuat_bien_dong,
    ve_khung_4_goc,
)
from enhance import (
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
            font-size: 1.28rem;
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
            font-size: 1.05rem;
            font-weight: 1.5rem !important;
            color: #0f172a;
            letter-spacing: -0.015em;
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


def _lay_4_goc_toan_khung(chieu_rong: int, chieu_cao: int) -> list[list[float]]:
    """Trả về 4 góc toàn bộ khung ảnh gốc."""
    return [
        [0.0, 0.0],
        [float(chieu_rong - 1), 0.0],
        [float(chieu_rong - 1), float(chieu_cao - 1)],
        [0.0, float(chieu_cao - 1)],
    ]


def _dong_bo_goc_tu_canvas(editor_key: str, file_hash: str) -> None:
    """Đồng bộ tọa độ 4 góc từ component canvas vào session_state trước khi render lại."""
    trang_thai = st.session_state.get(editor_key)
    if isinstance(trang_thai, dict):
        goc = trang_thai.get("corners")
        if isinstance(goc, (list, tuple)) and len(goc) == 4:
            goc_moi = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in goc]
            st.session_state["manual_corners"] = goc_moi
            st.session_state["user_edited_corners"] = True
            for idx, (xv, yv) in enumerate(goc_moi):
                st.session_state[f"num_x_{file_hash}_{idx}"] = float(xv)
                st.session_state[f"num_y_{file_hash}_{idx}"] = float(yv)


def _cap_nhat_o_nhap_toa_do(file_hash: str, bon_goc: list[list[float]]) -> None:
    """Cập nhật giá trị các ô nhập số theo danh sách 4 góc hiện tại."""
    for idx, (xv, yv) in enumerate(bon_goc):
        st.session_state[f"num_x_{file_hash}_{idx}"] = float(xv)
        st.session_state[f"num_y_{file_hash}_{idx}"] = float(yv)


@st.cache_data(show_spinner=False)
def _chay_cai_thien_anh(
    anh_bgr: np.ndarray,
    che_do: str,
    do_sang: float,
    do_net: float,
    muc_nguong: int,
    phuong_phap_bin: str,
    dung_closing_nen: bool,
) -> np.ndarray:
    cau_hinh = CauHinhCaiThien(
        che_do=che_do,  # type: ignore[arg-type]
        do_sang=do_sang,
        do_net=do_net,
        muc_nguong=muc_nguong,
        phuong_phap_bin=phuong_phap_bin,  # type: ignore[arg-type]
        dung_closing_nen=dung_closing_nen,
    )
    return cai_thien_chat_luong_tai_lieu(anh_bgr, cau_hinh)


def main() -> None:
    _inject_modern_ui_css()

    # --- Header gọn, không badge ---
    st.markdown(
        """
        <div class="sds-header">
            <div class="sds-brand">
                <div class="sds-logo">📄</div>
                <div>
                    <h1 class="sds-title">Smart Document Scanner</h1>
                    <p class="sds-subtitle">Quét tài liệu • Chỉnh vùng giấy • Cải thiện hình ảnh • Xuất tệp</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Khu vực Upload + Cài đặt nâng cao thu gọn bên phải ---
    with st.container(border=True):
        top_left, top_right = st.columns([3.4, 1.15], vertical_alignment="center")
        with top_left:
            st.markdown("**Tải ảnh tài liệu lên**")
        with top_right:
            with st.popover("⚙️ Cài đặt nâng cao", width="stretch"):
                st.markdown("**Thiết lập xử lý**")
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
                hien_buoc_trung_gian = st.checkbox(
                    "Hiển thị các bước xử lý ảnh trung gian",
                    value=False,
                )

        uploaded_file = st.file_uploader(
            "Tải ảnh tài liệu lên",
            type=["jpg", "jpeg", "png"],
            max_upload_size=20,
            help="Dung lượng tối đa: 20 MB.",
            label_visibility="collapsed",
        )

    if uploaded_file is None:
        st.info("Hãy tải lên một ảnh tài liệu (.jpg, .jpeg, .png) để bắt đầu.")
        return

    du_lieu_anh = uploaded_file.getvalue()
    try:
        anh_bgr = giai_ma_anh(du_lieu_anh)
    except ValueError as loi:
        st.error(f"Không đọc được file ảnh: {loi}")
        return

    chieu_cao_goc, chieu_rong_goc = anh_bgr.shape[:2]
    file_hash = hashlib.md5(du_lieu_anh).hexdigest()[:12]
    canny_sig = "auto" if tu_dong_canny else f"{nguong_duoi}_{nguong_tren}"

    ket_qua = phat_hien_4_goc(
        anh_bgr,
        nguong_canny_duoi=nguong_duoi,
        nguong_canny_tren=nguong_tren,
    )

    if st.session_state.get("active_file_hash") != file_hash:
        st.session_state["active_file_hash"] = file_hash
        st.session_state["active_canny_sig"] = canny_sig
        st.session_state["manual_corners"] = [list(diem) for diem in ket_qua.bon_goc]
        st.session_state["user_edited_corners"] = False
        st.session_state["editor_reset_gen"] = 0
        st.session_state["preview_uri"] = _tao_preview_data_uri(anh_bgr)
        _cap_nhat_o_nhap_toa_do(file_hash, st.session_state["manual_corners"])
    elif st.session_state.get("active_canny_sig") != canny_sig:
        st.session_state["active_canny_sig"] = canny_sig
        if not st.session_state.get("user_edited_corners", False):
            st.session_state["manual_corners"] = [list(diem) for diem in ket_qua.bon_goc]
            st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1
            _cap_nhat_o_nhap_toa_do(file_hash, st.session_state["manual_corners"])

    # --- Thông báo cảnh báo gọn ---
    if ket_qua.thieu_goc or ket_qua.can_chinh_thu_cong:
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
    rotation_key = f"rotation_angle_{file_hash}"
    if rotation_key not in st.session_state:
        st.session_state[rotation_key] = 0

    che_do_key = f"enhance_mode_{file_hash}"
    sang_key = f"enhance_bright_{file_hash}"
    net_key = f"enhance_sharp_{file_hash}"
    nguong_key = f"enhance_thresh_{file_hash}"
    bin_key = f"enhance_bin_method_{file_hash}"
    closing_key = f"enhance_closing_{file_hash}"

    if che_do_key not in st.session_state:
        st.session_state[che_do_key] = "Màu (khử bóng)"
    if sang_key not in st.session_state:
        st.session_state[sang_key] = 0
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
                    st.session_state["manual_corners"] = [list(diem) for diem in ket_qua.bon_goc]
                    st.session_state["user_edited_corners"] = False
                    st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1
                    _cap_nhat_o_nhap_toa_do(file_hash, st.session_state["manual_corners"])
                    st.rerun()

                if b2.button("⬜ Toàn ảnh", width="stretch"):
                    st.session_state["manual_corners"] = _lay_4_goc_toan_khung(chieu_rong_goc, chieu_cao_goc)
                    st.session_state["user_edited_corners"] = True
                    st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1
                    _cap_nhat_o_nhap_toa_do(file_hash, st.session_state["manual_corners"])
                    st.rerun()

                if b3.button("📐 Sắp xếp góc", width="stretch"):
                    try:
                        goc_sap_xep = sap_xep_4_goc(st.session_state["manual_corners"]).tolist()
                        st.session_state["manual_corners"] = [
                            [round(float(x), 2), round(float(y), 2)] for x, y in goc_sap_xep
                        ]
                        st.session_state["user_edited_corners"] = True
                        st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1
                        _cap_nhat_o_nhap_toa_do(file_hash, st.session_state["manual_corners"])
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
                    on_corners_change=lambda: _dong_bo_goc_tu_canvas(editor_key, file_hash),
                )

                if editor_res.corners is not None and len(editor_res.corners) == 4:
                    goc_moi = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in editor_res.corners]
                    if goc_moi != st.session_state["manual_corners"]:
                        st.session_state["manual_corners"] = goc_moi
                        st.session_state["user_edited_corners"] = True

                bon_goc_hien_tai = st.session_state["manual_corners"]

                st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
                with st.expander("🔢 Tinh chỉnh tọa độ 4 góc bằng số (px)"):
                    ten_goc = ["1. Trên-Trái", "2. Trên-Phải", "3. Dưới-Phải", "4. Dưới-Trái"]
                    goc_nhap_tay: list[list[float]] = []
                    for idx, nhan in enumerate(ten_goc):
                        cx, cy = st.columns(2)
                        x_key = f"num_x_{file_hash}_{idx}"
                        y_key = f"num_y_{file_hash}_{idx}"
                        if x_key not in st.session_state:
                            st.session_state[x_key] = float(bon_goc_hien_tai[idx][0])
                        if y_key not in st.session_state:
                            st.session_state[y_key] = float(bon_goc_hien_tai[idx][1])
                        x_val = cx.number_input(f"{nhan} — X", step=5.0, key=x_key)
                        y_val = cy.number_input(f"{nhan} — Y", step=5.0, key=y_key)
                        goc_nhap_tay.append([float(x_val), float(y_val)])

                    if st.button("✅ Áp dụng tọa độ vừa nhập", type="primary", width="stretch"):
                        st.session_state["manual_corners"] = goc_nhap_tay
                        st.session_state["user_edited_corners"] = True
                        st.session_state["editor_reset_gen"] = st.session_state.get("editor_reset_gen", 0) + 1
                        st.rerun()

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
                st.radio(
                    "Chế độ hiển thị tài liệu",
                    options=["Màu (khử bóng)", "Xám (CLAHE)", "Đen trắng (Nhị phân)"],
                    horizontal=True,
                    key=che_do_key,
                )

                c_param1, c_param2, c_param3 = st.columns(3)
                c_param1.slider("Độ sáng", -100, 100, step=5, key=sang_key)
                c_param2.slider("Độ nét", 0.0, 3.0, step=0.2, key=net_key)

                if st.session_state[che_do_key] == "Đen trắng (Nhị phân)":
                    c_param3.slider("Mức ngưỡng", 2, 30, step=1, key=nguong_key)
                    st.radio(
                        "Thuật toán nhị phân hóa",
                        options=["Adaptive Threshold", "Otsu"],
                        horizontal=True,
                        key=bin_key,
                    )
                else:
                    c_param3.caption("Mức ngưỡng chỉ áp dụng ở chế độ Đen trắng.")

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
        )
    except ValueError as loi:
        loi_nan_goc = str(loi)

    ket_qua_anh: np.ndarray | None = None
    anh_hien_thi = None
    che_do_label = st.session_state[che_do_key]

    if scanned_bgr is not None:
        goc_xoay = int(st.session_state[rotation_key])
        if goc_xoay == 90:
            scanned_bgr = cv2.rotate(scanned_bgr, cv2.ROTATE_90_CLOCKWISE)
        elif goc_xoay == 180:
            scanned_bgr = cv2.rotate(scanned_bgr, cv2.ROTATE_180)
        elif goc_xoay == 270:
            scanned_bgr = cv2.rotate(scanned_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)

        che_do_map = {
            "Màu (khử bóng)": "mau",
            "Xám (CLAHE)": "xam",
            "Đen trắng (Nhị phân)": "den_trang",
        }
        che_do_chon = che_do_map[che_do_label]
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
        )
        anh_hien_thi = (
            _chuyen_sang_rgb(ket_qua_anh)
            if ket_qua_anh.ndim == 3
            else ket_qua_anh
        )
    else:
        che_do_chon = "mau"

    # --- Cột phải: Kết quả (Ảnh đã chỉnh, So sánh Trước / Sau, Các bước xử lý) + Xuất tệp ở dưới ---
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

            tab_anh_chinh, tab_so_sanh, tab_cac_buoc = st.tabs(
                ["Ảnh đã chỉnh", "So sánh Trước / Sau", "Các bước xử lý"]
            )

            with tab_anh_chinh:
                if anh_hien_thi is not None and scanned_bgr is not None:
                    st.image(
                        anh_hien_thi,
                        caption=f"Kết quả • {che_do_label} • {scanned_bgr.shape[1]} × {scanned_bgr.shape[0]} px",
                        width="stretch",
                    )

            with tab_so_sanh:
                if anh_hien_thi is not None and scanned_bgr is not None:
                    col_b, col_a = st.columns(2)
                    col_b.image(_chuyen_sang_rgb(scanned_bgr), caption="Ngay sau nắn phẳng", width="stretch")
                    col_a.image(anh_hien_thi, caption="Sau khi cải thiện chất lượng", width="stretch")
                    if goc_da_chuan_hoa is not None:
                        khung_ve = ve_khung_4_goc(anh_bgr, goc_da_chuan_hoa, le_hien_thi=20)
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
                _, paper_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                s1, s2 = st.columns(2)
                with s1:
                    st.image(_chuyen_sang_rgb(anh_bgr), caption="Ảnh gốc (EXIF)", width="stretch")
                    st.image(blur, caption="Gaussian Blur", width="stretch")
                    st.image(closed_edges, caption="Morphological Closing", width="stretch")
                with s2:
                    st.image(gray, caption="Grayscale", width="stretch")
                    st.image(edges, caption="Canny Edge", width="stretch")
                    st.image(paper_mask, caption="Phân ngưỡng Otsu", width="stretch")

        if ket_qua_anh is not None:
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                st.markdown("**Xuất tệp**")

                if len(ket_qua_anh.shape) == 2:
                    anh_pdf = Image.fromarray(ket_qua_anh)
                else:
                    anh_rgb = cv2.cvtColor(ket_qua_anh, cv2.COLOR_BGR2RGB)
                    anh_pdf = Image.fromarray(anh_rgb)

                pdf_buffer = io.BytesIO()
                anh_pdf.save(pdf_buffer, format="PDF", resolution=150)

                dl1, dl2, dl3 = st.columns(3)
                dl1.download_button(
                    "📥 Tải JPG",
                    data=ma_hoa_anh(ket_qua_anh, ".jpg", chat_luong_jpeg=95),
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
                    data=pdf_buffer.getvalue(),
                    file_name=f"scanned_{che_do_chon}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )

    # --- Bước trung gian khi bật tùy chọn trong Cài đặt nâng cao ---
    if hien_buoc_trung_gian:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("**Các bước tiền xử lý ảnh trung gian**")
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
            _, paper_mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            s1, s2 = st.columns(2)
            with s1:
                st.image(_chuyen_sang_rgb(anh_bgr), caption="Ảnh gốc (đã chuẩn hóa hướng EXIF)", width="stretch")
                st.image(gray, caption="Ảnh Grayscale", width="stretch")
                st.image(blur, caption="Ảnh Gaussian Blur", width="stretch")
            with s2:
                st.image(edges, caption="Ảnh Canny Edge", width="stretch")
                st.image(closed_edges, caption="Ảnh sau Morphological Closing", width="stretch")
                st.image(paper_mask, caption="Ảnh phân ngưỡng Otsu", width="stretch")


if __name__ == "__main__":
    main()