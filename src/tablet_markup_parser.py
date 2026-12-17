from blank_geometry_scanner import align_and_validate_blank, is_similar, run_ocr
from config_loader import DUMPS_DIR, IMAGES_DIR, TABLET_EXAMPLES_DIR, ensure_dirs
from handwriting_ocr import run_parseq_batch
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
TABLET_ZONES = {
    # Даль (верхний ряд 0.305..0.435, нижний ряд 0.450..0.580)
    "far_pd_right": (0.064, 0.305, 0.128, 0.435),
    "far_pd_left": (0.064, 0.450, 0.128, 0.580),
    "far_pd_bino": (0.135, 0.620, 0.198, 0.750),
    "far_fh_right": (0.135, 0.305, 0.198, 0.435),
    "far_fh_left": (0.135, 0.450, 0.198, 0.580),
    # Промежуточный
    "mid_pd_right": (0.215, 0.305, 0.279, 0.435),
    "mid_pd_left": (0.215, 0.450, 0.279, 0.580),
    "mid_fh_right": (0.286, 0.305, 0.350, 0.435),
    "mid_fh_left": (0.286, 0.450, 0.350, 0.580),
    # Ближний
    "near_pd_right": (0.366, 0.305, 0.430, 0.435),
    "near_pd_left": (0.366, 0.450, 0.430, 0.580),
    "near_fh_right": (0.437, 0.305, 0.501, 0.435),
    "near_fh_left": (0.437, 0.450, 0.501, 0.580),
    "near_inset_right": (0.508, 0.305, 0.572, 0.435),
    "near_inset_left": (0.508, 0.450, 0.572, 0.580),
    "reading_dist": (0.508, 0.620, 0.572, 0.750),
    # Оправа (верхний A из 1-го запуска 0.215..0.345, B и мост из 2-го)
    "frame_a": (0.761, 0.215, 0.825, 0.345),
    "frame_b": (0.761, 0.340, 0.825, 0.470),
    "frame_dbl": (0.761, 0.485, 0.825, 0.615),
    "frame_facet": (0.761, 0.775, 0.825, 0.905),
    # Посадка
    "panto_angle": (0.928, 0.215, 0.992, 0.345),
    "vertex_dist": (0.928, 0.340, 0.992, 0.470),
    "wrap_angle": (0.928, 0.485, 0.992, 0.615),
}

# Широкая плашка «Тип» (Металл / Ацетат / Без ободка)
TABLET_TYPE_ZONE = (0.648, 0.625, 0.778, 0.755)

# Квадратный чекбокс «Асферическая децентрация» слева снизу (в однофокальном режиме)
TABLET_ASPHERIC_CHECKBOX = (0.146, 0.855, 0.168, 0.925)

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


def _prepare_tablet_cell_pil(crop_bgr):
  """Готовит вырезанную серую плашку планшета для PARSeq."""
  gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
  h, w = gray.shape
  px = max(1, int(w * 0.05))
  py = max(1, int(h * 0.06))
  if w > 12 and h > 12:
    gray = gray[py : h - int(h * 0.14), px : w - px]

  # Пустая серая плашка имеет почти однородный фон (std < 10)
  if gray.size == 0 or float(np.std(gray)) < 10.0:
    return None

  norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
  padded = cv2.copyMakeBorder(
      norm, 10, 10, 14, 14, cv2.BORDER_CONSTANT, value=255
  )
  rgb = cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)
  return Image.fromarray(rgb)

def _parse_tablet_float(raw_txt, min_v, max_v, is_int=False):
  if not raw_txt:
    return None
  cleaned = raw_txt.replace(",", ".").replace("°", "")
  m = re.search(r"(\d+(?:\.\d+)?)", cleaned)
  if not m:
    return None
  try:
    val = float(m.group(1))
  except ValueError:
    return None

  if not is_int and val > max_v and (val / 10.0) <= max_v and (val / 10.0) >= min_v:
    val = round(val / 10.0, 1)

  if min_v <= val <= max_v:
    return int(round(val)) if is_int else val
  return None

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

  h_img, w_img = img.shape[:2]
  pil_dict = {}
  for key, (x1_r, y1_r, x2_r, y2_r) in TABLET_ZONES.items():
    crop = img[
        int(h_img * y1_r) : int(h_img * y2_r),
        int(w_img * x1_r) : int(w_img * x2_r),
    ]
    pil_img = _prepare_tablet_cell_pil(crop)
    if pil_img is not None:
      pil_dict[key] = pil_img

  ocr_res = run_parseq_batch(pil_dict) or {}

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
      "far_pd_right": (20.0, 45.0, False),
      "far_pd_left": (20.0, 45.0, False),
      "far_pd_bino": (45.0, 80.0, False),
      "far_fh_right": (10.0, 40.0, False),
      "far_fh_left": (10.0, 40.0, False),
      "mid_pd_right": (20.0, 45.0, False),
      "mid_pd_left": (20.0, 45.0, False),
      "mid_fh_right": (10.0, 40.0, False),
      "mid_fh_left": (10.0, 40.0, False),
      "near_pd_right": (20.0, 45.0, False),
      "near_pd_left": (20.0, 45.0, False),
      "near_fh_right": (10.0, 40.0, False),
      "near_fh_left": (10.0, 40.0, False),
      "near_inset_right": (0.0, 10.0, False),
      "near_inset_left": (0.0, 10.0, False),
      "reading_dist": (25.0, 60.0, False),
      "frame_a": (35.0, 70.0, False),
      "frame_b": (20.0, 60.0, False),
      "frame_dbl": (10.0, 30.0, False),
      "frame_facet": (0.0, 1.5, False),
      "panto_angle": (0.0, 20.0, False),
      "vertex_dist": (10.0, 20.0, True),
      "wrap_angle": (0.0, 10.0, False),
  }

  parsed_vals = {}
  for k, (lo, hi, is_int) in ranges.items():
    parsed_vals[k] = _parse_tablet_float(ocr_res.get(k, ""), lo, hi, is_int=is_int)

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
