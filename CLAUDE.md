# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Smart Document Scanner: a Streamlit app (Python 3.12, Windows) that finds document corners in photos (one or several sheets per photo, including overlapped sheets), perspective-warps them, cleans them up to look scanned, and OCRs them with Tesseract 5 (`vie+eng`). Gemini can optionally proofread the OCR output. The whole codebase is in Vietnamese: identifiers, comments, UI strings and README. Keep new code in the same style (e.g. `phat_hien_*`, `nan_*`, `anh_bgr`, `bon_goc`).

## Commands (PowerShell)

```powershell
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt          # optional: pillow-heif for HEIC

python -m streamlit run app.py                      # run from repo root so .streamlit/config.toml applies

# Batch corner detection + accuracy against the answer key (the main regression check)
python hang_loat.py <image_dir> out.xlsx [--zip out.zip] [--che-do scan|mau|xam|den_trang|goc] [--dap-an extra.json]

# OCR quality (CER/WER) over a folder of image + same-named .txt/.json labels
python danh_gia_ocr.py <dir> --so-luong 10 [--vlm --vlm-tren goc|sau|ca_hai] [--doi-chieu]

python kiem_tra_gemini.py [model]                   # check GEMINI_API_KEY / model availability
```

`python -m pytest test_app.py -q` runs the automated tests (image cleanup, storage, PDF, UI via Streamlit AppTest). `python kiem_thu_anh_sang.py` prints a table per lighting condition (synthetic photos, or real ones with `--anh-that`). There is no linter config. To check a change to detection or warping, run `hang_loat.py` on the sample folders (`Ảnh đủ góc`, `Ảnh thiếu góc`, `Nhiều tài liệu chung khung hình`, `anh_du_goc`, `nhieu_tai_lieu_de_nhau`, …) and compare the printed `Tỉ lệ đúng` (accuracy) before and after. `TEST/` is a bundled Tesseract binary install, not tests.

Environment variables: `TESSERACT_CMD` (otherwise PATH and `C:\Program Files\Tesseract-OCR` are searched), `GEMINI_API_KEY`, `VLM_MODEL` (default `gemini-2.5-flash`).

## Architecture

Processing pipeline, shared by the web UI and the batch CLI:

1. **Decode**: EXIF-transposed via PIL (`giai_ma_anh` / `doc_anh_tu_bytes`); HEIC is supported if `pillow-heif` is installed. Batch mode first downscales images to 2560 px on the long side, which is the size the detector was tuned and scored at.
2. **Corner detection** (`tim_goc_giay.py`, about 140 KB, the core of the project):
   - Main detector: `_to_theo_mep` -> `_tim_to_bang_mep`. It builds quads from candidate lines and keeps one only when each side is verified as a paper edge (`_bang_chung_mep`: colour differs right at the line, paper side is flat). The older bright-mask detectors (`_phat_hien_nhieu_theo_mang`, `_phat_hien_4_goc_co_ban`) are the fallback, and their frames must pass `_khung_co_mep`; otherwise the whole image is used.
   - White-paper map: `_ban_do_giay_trang` (paper colour taken from the photo itself) gates every candidate and drives `diem_khop_giay`, which picks between the straight-edge and curved-edge passes and is also the self-grading signal in `hang_loat.tu_cham`. Synthetic photos alone are misleading (99% there was about 34% on real ones): always check real photos too.
   - After any change here run `python kiem_thu_tong_hop.py --so 128` and `--so 144 --kho`, also with `--tu 5000` (unseen photos), and compare the totals.
   - `phat_hien_nhieu_tai_lieu` handles multiple sheets. It merges LSD segments into lines, builds quadrilaterals from them, and keeps only quads whose real edge (gradient perpendicular to the side) covers most of the perimeter and whose interior is paper. It then reconstructs partially covered sheets that lie under found ones. It returns `TaiLieuPhatHien` objects with flags `bi_che` (sheet is under another) and `chong_tai_lieu_khac` (sheet overlaps another: scan only, no OCR), plus `vung_thay` (the visible region).
   - `phat_hien_4_goc` is the single-document fallback (Canny/contour, with extrapolation when corners fall outside the image). It returns `KetQuaPhatHien`.
   - When the detector would return the whole image, `_ngoai_suy_sau_khi_lam_sach` retries with texture-robust paper masks and snaps edges with `_ep_canh_vao_mep` (stone/marble backgrounds, sheets cut by the image border).
   - Post-processing in `phat_hien_nhieu_tai_lieu`: `_ghep_manh_cua_mot_trang` re-merges a page split along a text line; `_tach_hai_to_dinh_nhau` separates two white overlapping sheets when both detectors fail; `_sua_canh_khuat` / `_to_duoi_cung_mat_phang` place the hidden side of the lower sheet using the top sheet's perspective.
   - One-image mode uses the multi-sheet detector's frame when it finds exactly one sheet (same as batch mode).
   - Bump `PHIEN_BAN_DO_GOC` whenever detection changes: the app uses it to re-detect the photo that is already open.
   - Many tuned thresholds are module-level constants (around lines 1363–1380). Any change to them must be re-scored with `hang_loat.py`.
3. **Warp**: `nan_phoi_canh` allows corners outside the image and fills with white. `nan_phoi_canh_to_trang_phan_bi_che` whites out the covered part of an underlying sheet.
4. **Text-line straightening** (`nan_dong_chu.py`, `nan_thang_dong_chu`): picks the 0/90/180/270° rotation, deskews by the median line angle, and fits a smooth surface to flatten curved pages. If the fit is poor, the page is left unchanged (check `da_nan`).
5. **Cleanup** (`cai_thien_anh.py`): `cai_thien_chat_luong_tai_lieu(anh, CauHinhCaiThien(che_do=...))`. The default `scan` mode is `anh_kieu_scan`, which divides by the estimated paper background.
6. **OCR** (`doc_chu_tesseract.py`, `nhan_dien_van_ban`): `--oem 1 --psm 3`. Images under 2000 px are upscaled, and boxes are mapped back to input coordinates. Line order keeps Tesseract's reading order on purpose, so columns don't get mixed.
7. **Optional Gemini** (`doc_chu_gemini.py`): `sua_loi_ocr_bang_vlm` proofreads the current text box line by line. `doi_chieu.py` diffs Gemini and Tesseract lines. Images go to Google only when the user clicks.

Results are auto-saved by `luu_tru.py` to `tai_lieu_da_quet/` (override with `THU_MUC_LUU`), one folder per source photo, overwritten on edits. It also owns PDF creation (`tao_pdf`, raises `LoiTaoPDF`) and the error log (`ghi_loi`). In `anh_kieu_scan`, dark regions touching the edge are whitened as table background only if `_bo_mang_co_chu` finds no ink in them; never drop that check, it prevents losing text in shadows.

`app.py` (about 130 KB) is a single Streamlit script with two modes: **Một ảnh** (one image) and **Hàng loạt** (batch). Batch mode delegates to `hang_loat.py`.

- In one-image mode, `st.session_state` drives the state: `manual_corners`, `corners_by_doc` / `edited_by_doc` (separate corners and rotation for each detected sheet), `active_doc`, and `editor_reset_gen`. Incrementing `editor_reset_gen` forces the corner-editor component to remount. Heavy steps use `@st.cache_data`.
- The UI CSS is injected in `_inject_modern_ui_css`. It must match the theme colours in `.streamlit/config.toml`.

## Answer key / scoring

- `dap_an_goc.json` is the answer key: the four corners of every sheet in the sample sets. Entries are keyed by the **md5 of the file contents**, with the unique filename as a fallback, so renamed images still match.
- `hang_loat.cham_mot_anh` marks an image correct when every answer sheet has an app quad with IoU ≥ 0.9 (`NGUONG_IOU_DUNG`) and the app finds no extra sheets. Covered sheets (`khung_bi_che`) don't count as extra.
- Images without an answer key are self-graded by `hang_loat.tu_cham` (an estimate). Keep it separate from the answer-key accuracy in `tong_ket`, and never export self-graded images as answers.
- `DapAn.nap` merges extra key files over the default one.
- `danh_dau_dap_an.html` is a standalone browser tool for hand-labelling corners. It exports `dap_an_doc_lap*.json` in the same format, with coordinates normalised to 0–1 on the EXIF-rotated image.

Large generated files (`ket_qua_hang_loat*.xlsx`, `output/`) and the image folders are data, not source. Don't read them wholesale.