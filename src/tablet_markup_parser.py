from blank_geometry_scanner import (
    align_and_validate_blank, is_similar, run_ocr
)
from config_loader import (
    DUMPS_DIR, IMAGES_DIR, TABLET_EXAMPLES_DIR, ensure_dirs
)
import json
import os
import re
import tempfile
import traceback
import cv2
import numpy as np
from PIL import Image

OUTPUT_TABLET_JSON = "tablet_markup_data.json"

# Полная карта всех числовых ячеек на эталоне example_tablet.png (1745x503)
# Точные пиксельно-пропорциональные координаты плашек на example_tablet.png
TABLET_ZONES = {
    # Даль
    "far_pd_right": (0.060, 0.335, 0.125, 0.430),
    "far_pd_left": (0.060, 0.460, 0.125, 0.555),
    "far_pd_bino": (0.135, 0.585, 0.200, 0.680),
    "far_fh_right": (0.135, 0.335, 0.200, 0.430),
    "far_fh_left": (0.135, 0.460, 0.200, 0.555),
    # Промежуточный
    "mid_fh_right": (0.278, 0.335, 0.343, 0.430),
    "mid_fh_left": (0.278, 0.460, 0.343, 0.555),
    # Ближний
    "near_pd_right": (0.430, 0.335, 0.495, 0.430),
    "near_pd_left": (0.430, 0.460, 0.495, 0.555),
    "near_inset_right": (0.506, 0.335, 0.571, 0.430),
    "near_inset_left": (0.506, 0.460, 0.571, 0.555),
    "reading_dist": (0.506, 0.710, 0.571, 0.805),
    # Оправа
    "frame_a": (0.761, 0.210, 0.826, 0.305),
    "frame_b": (0.761, 0.335, 0.826, 0.430),
    "frame_dbl": (0.761, 0.460, 0.826, 0.555),
    # Посадка
    "panto_angle": (0.923, 0.210, 0.988, 0.305),
    "vertex_dist": (0.923, 0.335, 0.988, 0.430),
    "wrap_angle": (0.923, 0.460, 0.988, 0.555),
}

# Широкая плашка «Тип» (Металл / Ацетат / Без ободка)
TABLET_TYPE_ZONE = (0.648, 0.585, 0.778, 0.680)

# Квадратный чекбокс «Асферическая децентрация» (справа внутри рамки внизу по центру)
TABLET_ASPHERIC_CHECKBOX = (0.538, 0.892, 0.562, 0.955)

def load_tablet_templates():
  """Загружает эталон(ы) нижней панели планшета из examples/tablet/ с кэшированием ORB-признаков."""
  templates = []
  if not os.path.exists(TABLET_EXAMPLES_DIR):
    return templates

  ensure_dirs()
  img_files = sorted([
      f for f in os.listdir(TABLET_EXAMPLES_DIR)
      if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
  ])
  if not img_files:
    return templates

  from datetime import datetime
  latest_mtime = max(
      os.stat(os.path.join(TABLET_EXAMPLES_DIR, f)).st_mtime for f in img_files
  )
  date_tag = datetime.fromtimestamp(latest_mtime).strftime("%Y-%m")
  orb = getattr(cv2, "ORB_create")(nfeatures=2500)

  for fname in img_files:
    fpath = os.path.join(TABLET_EXAMPLES_DIR, fname)
    st = os.stat(fpath)
    sig = f"{fname}:{st.st_size}:{int(st.st_mtime)}"
    cache_npz = DUMPS_DIR / f"tablet_cache_{date_tag}_{os.path.splitext(fname)[0]}.npz"

    img_arr = np.fromfile(fpath, dtype=np.uint8)
    tpl_img = cv2.imdecode(img_arr, cv2.IMREAD_GRAYSCALE)
    if tpl_img is None:
      continue
    h_t, w_t = tpl_img.shape[:2]

    kp, des = None, None
    if cache_npz.exists():
      try:
        data = np.load(cache_npz, allow_pickle=False)
        if str(data["sig"]) == sig:
          pts = data["pts"]
          des = data["des"]
          kp = [cv2.KeyPoint(float(x), float(y), 31) for x, y in pts]
      except Exception:
        kp, des = None, None

    if kp is None or des is None:
      kp, des = orb.detectAndCompute(tpl_img, None)
      if des is not None and len(kp) >= 30:
        for old_f in DUMPS_DIR.glob(f"tablet_cache_*_{os.path.splitext(fname)[0]}.npz"):
          old_f.unlink(missing_ok=True)
        pts = np.array([k.pt for k in kp], dtype=np.float32)
        np.savez_compressed(cache_npz, sig=np.array(sig), pts=pts, des=des)

    if des is not None and len(kp) >= 30:
      templates.append({
          "name": fname,
          "w": w_t,
          "h": h_t,
          "gray": tpl_img,
          "kp": kp,
          "des": des,
          "grid_cells": [],
      })
  return templates


def _prepare_tablet_cell_gray(crop_bgr):
  """Готовит вырезанную серую плашку планшета для печатного OCR (увеличение 2.5x, чистый контраст)."""
  gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
  h, w = gray.shape
  px = max(2, int(w * 0.08))
  py_top = max(2, int(h * 0.10))
  py_bot = max(2, int(h * 0.22))
  if w > 16 and h > 16:
    gray = gray[py_top : h - py_bot, px : w - px]

  if gray.size == 0 or float(np.std(gray)) < 4.5:
    return None

  p_low = float(np.percentile(gray, 2))
  p_high = float(np.percentile(gray, 82))
  if p_high - p_low < 15:
    return None

  norm = np.clip((gray.astype(np.float32) - p_low) * 255.0 / (p_high - p_low), 0, 255).astype(np.uint8)
  enlarged = cv2.resize(norm, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
  padded = cv2.copyMakeBorder(enlarged, 12, 12, 24, 24, cv2.BORDER_CONSTANT, value=255)
  return padded


def _parse_tablet_float(raw_txt, min_v, max_v, is_int=False, has_degree=False):
  if not raw_txt:
    return None
  cleaned = raw_txt.replace(",", ".").replace("°", "").strip()
  if has_degree:
    re.sub(r"[a-zA-Z*]+$", "", cleaned)

  # Находим все числа в строке (на случай дубля вроде "31.31.0.11")
  matches = re.findall(r"\d+(?:\.\d+)?", cleaned)
  if not matches:
    return None

  candidates = []
  for m_str in matches:
    try:
      val = float(m_str)
    except ValueError:
      continue

    if val > max_v and (val / 10.0) <= max_v and (val / 10.0) >= min_v:
      val = round(val / 10.0, 1)
    elif has_degree and val > max_v:
      s_int = str(int(round(val)))
      if len(s_int) >= 2:
        alt_deg = float(s_int[:-1])
        if min_v <= alt_deg <= max_v:
          val = alt_deg

    if min_v <= val <= max_v:
      candidates.append(int(round(val)) if is_int else val)

  if not candidates:
    return None

  # Предпочитаем значения, кратные шагу 0.5 (стандарт планшета HOYA)
  for c in candidates:
    if abs((c * 10) % 5) < 0.01:
      return c
  return candidates[0]


def _check_aspheric_checkbox(img_bgr, ocr_words):
  """Проверяет, есть ли на панели надпись 'Асферическая децентрация' и закрашен ли её чекбокс."""
  full_txt = " ".join([w["text"].lower() for w in ocr_words])
  is_single_vision_ui = "асферическ" in full_txt or "децентрац" in full_txt
  if not is_single_vision_ui:
    return False, None

  h_img, w_img = img_bgr.shape[:2]
  x1, y1, x2, y2 = TABLET_ASPHERIC_CHECKBOX
  cb = img_bgr[int(h_img * y1) : int(h_img * y2), int(w_img * x1) : int(w_img * x2)]
  if cb.size == 0:
    return True, False

  gray = cv2.cvtColor(cb, cv2.COLOR_BGR2GRAY)
  # Закрашенный синий/тёмный квадратик имеет среднюю яркость значительно ниже светло-серого фона (< 155)
  mean_brightness = float(np.mean(gray))
  is_checked = mean_brightness < 155.0
  return True, is_checked


def _extract_single_tablet_photo(aligned_path, fname, ocr_words):
  img = cv2.imread(aligned_path)
  if img is None:
    return None

  debug_dir = DUMPS_DIR / "debug_crops"
  debug_dir.mkdir(parents=True, exist_ok=True)
  clean_pref = os.path.splitext(fname)[0]
  cv2.imwrite(str(debug_dir / f"tablet_{clean_pref}_FULL.jpg"), img)

  h_img, w_img = img.shape[:2]
  prepared_strips = []
  for key, (x1_r, y1_r, x2_r, y2_r) in TABLET_ZONES.items():
    crop = img[
        int(h_img * y1_r) : int(h_img * y2_r),
        int(w_img * x1_r) : int(w_img * x2_r),
    ]
    if crop.size > 0:
      cv2.imwrite(str(debug_dir / f"tablet_{clean_pref}_{key}.jpg"), crop)
    strip = _prepare_tablet_cell_gray(crop)
    if strip is not None:
      prepared_strips.append((key, strip))

  # Склеиваем все непустые ячейки в единый вертикальный лист для одного быстрого прохода печатного OCR
  ocr_res = {}
  if prepared_strips:
    max_w = max(s.shape[1] for _, s in prepared_strips)
    gap = 24
    total_h = sum(s.shape[0] + gap for _, s in prepared_strips) + gap
    sheet = np.full((total_h, max_w + 40), 255, dtype=np.uint8)

    y_cursor = gap
    y_ranges = []
    for key, strip in prepared_strips:
      sh, sw = strip.shape
      sheet[y_cursor : y_cursor + sh, 20 : 20 + sw] = strip
      y_ranges.append((key, y_cursor, y_cursor + sh))
      y_cursor += sh + gap

    fd, tmp_sheet = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
      cv2.imwrite(tmp_sheet, sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
      sheet_words = run_ocr(tmp_sheet)
      for key, y1, y2 in y_ranges:
        matched = [
            w for w in sheet_words
            if y1 - 6 <= ((w["y1"] + w["y2"]) / 2.0) <= y2 + 6
        ]
        matched.sort(key=lambda item: item["x1"])
        ocr_res[key] = " ".join([w["text"] for w in matched]).strip()
    finally:
      if os.path.exists(tmp_sheet):
        os.remove(tmp_sheet)

  # Поле «Тип» (Металл / Ацетат / Без ободка)
  tx1, ty1, tx2, ty2 = TABLET_TYPE_ZONE
  type_crop = img[
      int(h_img * ty1) : int(h_img * ty2),
      int(w_img * tx1) : int(w_img * tx2),
  ]
  frame_type_str = ""
  if type_crop.size > 0:
    enlarged_t = cv2.resize(
        type_crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC
    )
    fd, tmp_t = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
      cv2.imwrite(tmp_t, enlarged_t, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
      t_words = run_ocr(tmp_t)
      raw_t = " ".join([w["text"] for w in t_words]).lower()
      if "ацет" in raw_t:
        frame_type_str = "Ацетат"
      elif "метал" in raw_t:
        frame_type_str = "Металл"
      elif any(k in raw_t for k in ("без", "обод", "езо", "дка")):
        frame_type_str = "Без ободка"
      else:
        frame_type_str = re.sub(r"[><\|/\\]+", "", raw_t).strip().capitalize()
    finally:
      if os.path.exists(tmp_t):
        os.remove(tmp_t)

  is_sv_mode, aspheric_checked = _check_aspheric_checkbox(img, ocr_words)

  ranges = {
      "far_pd_right": (20.0, 45.0, False, False),
      "far_pd_left": (20.0, 45.0, False, False),
      "far_pd_bino": (45.0, 80.0, False, False),
      "far_fh_right": (10.0, 40.0, False, False),
      "far_fh_left": (10.0, 40.0, False, False),
      "mid_fh_right": (10.0, 40.0, False, False),
      "mid_fh_left": (10.0, 40.0, False, False),
      "near_pd_right": (20.0, 45.0, False, False),
      "near_pd_left": (20.0, 45.0, False, False),
      "near_inset_right": (0.0, 10.0, False, False),
      "near_inset_left": (0.0, 10.0, False, False),
      "reading_dist": (25.0, 60.0, False, False),
      "frame_a": (35.0, 70.0, False, False),
      "frame_b": (20.0, 60.0, False, False),
      "frame_dbl": (10.0, 30.0, False, False),
      "panto_angle": (0.0, 20.0, False, True),
      "vertex_dist": (10.0, 20.0, True, False),
      "wrap_angle": (0.0, 10.0, False, True),
  }

  parsed_vals = {}
  for k, (lo, hi, is_int, has_deg) in ranges.items():
    parsed_vals[k] = _parse_tablet_float(
        ocr_res.get(k, ""), lo, hi, is_int=is_int, has_degree=has_deg
    )

  return {
      "file": fname,
      "single_vision_mode": is_sv_mode,
      "aspheric_decentration_checked": aspheric_checked,
      "frame_type": frame_type_str or None,
      "values": parsed_vals,
      "raw_ocr": ocr_res,
  }


def analyze_tablet_images():
  """Находит ВСЕ скриншоты/фото разметки с планшета в downloaded_images и извлекает параметры."""
  ensure_dirs()
  out_path = str(DUMPS_DIR / OUTPUT_TABLET_JSON)

  if not os.path.exists(IMAGES_DIR):
    return {"found": False, "markups": []}

  templates = load_tablet_templates()
  if not templates:
    print(
        "   -> [Планшет] Эталон в examples/tablet/ не найден, анализ разметки"
        " пропущен.",
        flush=True,
    )
    return {"found": False, "markups": []}

  tablet_phrases = [
      "промежуточный",
      "переносица",
      "пантоскопический",
      "вертекс",
      "цефалометр",
      "асферическая децентрация",
      "руководство по толщине",
      "роговичное отражение",
  ]

  files = sorted([
      f
      for f in os.listdir(IMAGES_DIR)
      if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
  ])

  markups = []
  for fname in files:
    fpath = os.path.join(IMAGES_DIR, fname)
    aligned_jpg, align_info = align_and_validate_blank(fpath, templates)
    if isinstance(align_info, dict) and aligned_jpg:
      try:
        ocr_w = run_ocr(aligned_jpg)
        full_txt = " ".join([w["text"] for w in ocr_w])
        hits = sum(
            1 for p in tablet_phrases if is_similar(p, full_txt, threshold=0.70)
        )
        if hits >= 2 or align_info.get("inliers", 0) >= 25:
          print(
              f"   -> [Планшет] Найдена разметка: {fname} (точек:"
              f" {align_info.get('inliers')}, фраз: {hits})",
              flush=True,
          )
          extracted = _extract_single_tablet_photo(aligned_jpg, fname, ocr_w)
          if extracted:
            markups.append(extracted)
      finally:
        if os.path.exists(aligned_jpg):
          os.remove(aligned_jpg)

  result = {
      "found": len(markups) > 0,
      "count": len(markups),
      "markups": markups,
  }
  with open(out_path, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

  return result

if __name__ == "__main__":
  try:
    res = analyze_tablet_images()
    print(json.dumps(res, ensure_ascii=False, indent=2))
  except Exception:
    traceback.print_exc()
