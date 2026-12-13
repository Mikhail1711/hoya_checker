from config_loader import DUMPS_DIR, EXAMPLES_DIR, IMAGES_DIR, ensure_dirs, get_rules_config
from difflib import SequenceMatcher
from handwriting_ocr import fix_ocr_number
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import cv2
import numpy as np


def prepare_temp_resized_image(image_path, max_side=1600):
  img_array = np.fromfile(image_path, dtype=np.uint8)
  img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
  if img is None:
    return None, 0, 0

  h, w = img.shape[:2]
  if max(w, h) > max_side:
    scale = max_side / float(max(w, h))
    img = cv2.resize(
        img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
    )
    h, w = img.shape[:2]

  tmp_fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
  os.close(tmp_fd)
  cv2.imwrite(tmp_path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
  return tmp_path, w, h


def run_windows_ocr(image_path):
  safe_path = image_path.replace("'", "''")

  ps_script = f"""
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
    $null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
    $null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime]

    function Await($WinRtTask, $ResultType) {{
        $asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' }})[0]
        $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
        $netTask = $asTask.Invoke($null, @($WinRtTask))
        $netTask.Wait(-1) | Out-Null
        return $netTask.Result
    }}

    $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{safe_path}')) ([Windows.Storage.StorageFile])
    $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])

    $engine = $null
    $availLangs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    foreach ($l in $availLangs) {{
        if ($l.LanguageTag -like 'ru*') {{ $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($l); break }}
    }}
    if ($null -eq $engine -and $availLangs.Count -gt 0) {{
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($availLangs[0])
    }}
    if ($null -eq $engine) {{ throw "No OCR language" }}

    $ocrResult = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    $wordsOut = @()
    foreach ($line in $ocrResult.Lines) {{
        foreach ($w in $line.Words) {{
            $r = $w.BoundingRect
            $wordsOut += [PSCustomObject]@{{
                text = $w.Text
                x1 = [int]$r.X; y1 = [int]$r.Y
                x2 = [int]($r.X + $r.Width); y2 = [int]($r.Y + $r.Height)
            }}
        }}
    }}
    if ($wordsOut.Count -eq 0) {{ "[]" }} else {{ $wordsOut | ConvertTo-Json -Compress }}
    """

  cmd = [
      "powershell",
      "-NoProfile",
      "-ExecutionPolicy",
      "Bypass",
      "-Command",
      "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; " + ps_script,
  ]
  try:
    res = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", timeout=15
    )
  except subprocess.TimeoutExpired:
    return []

  if res.returncode != 0:
    return []

  raw = res.stdout.strip()
  if not raw or raw == "[]":
    return []
  data = json.loads(raw)
  return data if isinstance(data, list) else [data]


def run_linux_tesseract_ocr(image_path):
  """Фолбэк-OCR для тестирования на Linux (если установлен tesseract-ocr с rus+eng)."""
  if not shutil.which("tesseract"):
    print(
        "   -> [Linux] Tesseract не установлен, текстовый OCR пропущен (работает"
        " поиск чекбоксов)."
    )
    return []

  cmd = ["tesseract", image_path, "stdout", "-l", "rus+eng", "tsv"]
  try:
    res = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", timeout=20
    )
  except Exception:
    return []

  if res.returncode != 0:
    return []

  words_out = []
  for line in res.stdout.splitlines()[1:]:
    cols = line.split("\t")
    if len(cols) >= 12 and cols[11].strip():
      x, y, w, h = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
      words_out.append({
          "text": cols[11].strip(),
          "x1": x,
          "y1": y,
          "x2": x + w,
          "y2": y + h,
      })
  return words_out


def run_ocr(image_path):
  if sys.platform == "win32":
    return run_windows_ocr(image_path)
  return run_linux_tesseract_ocr(image_path)


def detect_checkboxes_by_scale(image_path, debug_boxes=False):
  img = cv2.imread(image_path)
  if img is None:
    return 0, 0, [], []

  h_img, w_img = img.shape[:2]
  gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

  thresh = cv2.adaptiveThreshold(
      gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11
  )

  contours, _ = cv2.findContours(
      thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
  )

  min_side = w_img * 0.011
  max_side = w_img * 0.045
  split_threshold = w_img * 0.0205

  all_boxes = []
  rejected_log = []

  for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    aspect_ratio = w / float(h) if h > 0 else 0

    if not (min_side <= w <= max_side and min_side <= h <= max_side):
      continue

    if not (0.78 <= aspect_ratio <= 1.28):
      if debug_boxes:
        rejected_log.append(f"  [отсеян по пропорциям {w}x{h} at ({x},{y})]")
      continue

    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.05 * peri, True)
    if len(approx) < 4 or len(approx) > 6:
      if debug_boxes:
        rejected_log.append(
            f"  [отсеян по углам={len(approx)} {w}x{h} at ({x},{y})]"
        )
      continue

    pad_x = max(3, int(w * 0.30))
    pad_y = max(3, int(h * 0.30))
    inner = thresh[y + pad_y : y + h - pad_y, x + pad_x : x + w - pad_x]
    if inner.size == 0:
      continue

    fill_ratio = cv2.countNonZero(inner) / float(inner.size)
    gray_inner = gray[y + pad_y : y + h - pad_y, x + pad_x : x + w - pad_x]
    std_dev = float(np.std(gray_inner))
    box_type = "large_lens" if w >= split_threshold else "small_option"

    is_duplicate = False
    for existing in all_boxes:
      if abs(existing["x"] - x) < 10 and abs(existing["y"] - y) < 10:
        is_duplicate = True
        if fill_ratio > existing["fill_ratio"]:
          existing["fill_ratio"] = fill_ratio
        break

    if not is_duplicate:
      all_boxes.append({
          "type": box_type,
          "x": x,
          "y": y,
          "w": w,
          "h": h,
          "cx": x + w // 2,
          "cy": y + h // 2,
          "fill_ratio": round(fill_ratio, 3),
          "std_dev": round(std_dev, 1),
      })

  if debug_boxes:
    all_boxes_sorted = sorted(all_boxes, key=lambda b: (b["y"] // 15, b["x"]))
    print(
        f"\n--- ДЕБАГ КВАДРАТОВ ({os.path.basename(image_path)}, {w_img}x{h_img},"
        f" порог крупн. >= {split_threshold:.1f}px) ---",
        flush=True,
    )
    print(f"Принято квадратов: {len(all_boxes_sorted)}", flush=True)
    for b in all_boxes_sorted:
      print(
          f"  [{b['type']}] x={b['x']}, y={b['y']}, size={b['w']}x{b['h']},"
          f" fill={b['fill_ratio']}, std={b['std_dev']}",
          flush=True,
      )
    if rejected_log:
      print(f"Отсеяно кандидатов: {len(rejected_log)}", flush=True)
      for r_line in rejected_log[:15]:
        print(r_line, flush=True)
    print("--- КОНЕЦ ДЕБАГА ---\n", flush=True)

  checked = [
      b
      for b in all_boxes
      if 0.20 <= b["fill_ratio"] <= 0.62 and b.get("std_dev", 0) > 36.0
  ]
  return w_img, h_img, all_boxes, checked


def is_similar(target_phrase, text_line, threshold=0.72):
  clean_t = re.sub(r"[^а-яa-z0-9]", "", target_phrase.lower())
  clean_l = re.sub(r"[^а-яa-z0-9]", "", text_line.lower())
  if not clean_t or not clean_l:
    return False
  if clean_t in clean_l:
    return True
  win = len(clean_t)
  if len(clean_l) <= win:
    return SequenceMatcher(None, clean_t, clean_l).ratio() >= threshold
  best_r = max(
      SequenceMatcher(None, clean_t, clean_l[i : i + win + 3]).ratio()
      for i in range(len(clean_l) - win + 1)
  )
  return best_r >= threshold


def find_lens_headers(box, ocr_words):
  """Для крупного квадрата ищет заголовок 1 уровня (категория линз) и 2 уровня (Люкс/Премиум/Бизнес)."""
  cy = box["cy"]
  cx = box["cx"]

  cat_headers = [
      ("Однофокальные линзы", ["однофокальн"]),
      ("Прогрессивные линзы", ["прогрессив"]),
      ("Офисные линзы", ["офисн"]),
      ("С поддержкой аккомодации", ["аккомодац"]),
  ]
  col_headers = [
      ("ЛЮКС", ["люкс"]),
      ("ПРЕМИУМ", ["премиум", "пр€миум"]),
      ("БИЗНЕС", ["бизнес", "бизн€с"]),
  ]

  best_cat = "Не определено"
  min_cat_dist = 999999
  best_col = "Не определено"
  min_col_dist = 999999

  for w in ocr_words:
    wy = (w["y1"] + w["y2"]) / 2
    wx = (w["x1"] + w["x2"]) / 2
    t_low = w["text"].lower()

    if wy < cy:
      dist_y = cy - wy
      for cat_name, keys in cat_headers:
        if any(k in t_low for k in keys) and dist_y < min_cat_dist:
          min_cat_dist = dist_y
          best_cat = cat_name

      # Заголовок 2 уровня находится выше и чуть левее правого края квадрата
      for col_name, keys in col_headers:
        if (
            any(k in t_low for k in keys)
            and abs(wx - (cx - 60)) < 180
            and dist_y < min_col_dist
        ):
          min_col_dist = dist_y
          best_col = col_name

  return best_cat, best_col


def resolve_small_option_label(box, ocr_words, w_img):
  """Для мелкого квадрата читает подпись СПРАВА. Если это SUN Pro — смотрит строку выше для уточнения."""
  cy = box["cy"]
  bx_right = box["x"] + box["w"]

  row_words = [
      w
      for w in ocr_words
      if abs(((w["y1"] + w["y2"]) / 2) - cy) <= box["h"] * 1.15
  ]
  # Берём слова строго справа от квадратика (до 14% ширины бланка, чтобы не цеплять соседнюю колонку)
  right_words = [
      w for w in row_words if 0 <= (w["x1"] - bx_right) <= w_img * 0.14
  ]
  right_words.sort(key=lambda item: item["x1"])
  label = " ".join([w["text"] for w in right_words]).strip()
  # Убираем распознанные пустые квадратики в начале подписи (вроде [], [0], () и т.п.)
  label = re.sub(r"^[\[\]\(\)0оОoO\|]+\s*", "", label).strip()

  # Если это SUN Pro, ищем родительскую опцию строкой выше (СОЛНЦЕЗАЩИТНЫЕ / ФОТОХРОМ / ПОЛЯРИЗАЦИЯ)
  if "sun" in label.lower() or "pro" in label.lower():
    above_words = [
        w
        for w in ocr_words
        if 0 < (cy - ((w["y1"] + w["y2"]) / 2)) <= box["h"] * 3.5
        and abs(w["x1"] - bx_right) <= w_img * 0.12
    ]
    above_str = " ".join([w["text"].lower() for w in above_words])
    if "солнц" in above_str:
      return f"СОЛНЦЕЗАЩИТНЫЕ -> {label}"
    elif "фотохром" in above_str:
      return f"ФОТОХРОМ -> {label}"
    elif "поляриз" in above_str:
      return f"ПОЛЯРИЗАЦИЯ -> {label}"

  return label


def build_template_grid_map(tpl_path, w_t, h_t):
  """Строит точную карту из 15/17 крупных и 12 мелких пустых квадратов эталона."""
  ocr_words = run_ocr(tpl_path)
  _, _, all_boxes, _ = detect_checkboxes_by_scale(tpl_path, debug_boxes=False)

  cat_keywords = [
      ("Однофокальные линзы", ["однофокальн"]),
      ("Прогрессивные линзы", ["прогрессив"]),
      ("Офисные линзы", ["офисн"]),
      ("С поддержкой аккомодации", ["аккомодац"]),
  ]
  col_keywords = [
      ("ЛЮКС", ["люкс"]),
      ("ПРЕМИУМ", ["премиум", "пр€миум"]),
      ("БИЗНЕС", ["бизнес", "бизн€с"]),
  ]

  found_cats = []
  found_cols = []
  for w in ocr_words:
    t_low = w["text"].lower()
    cy_w = (w["y1"] + w["y2"]) / 2.0
    cx_w = (w["x1"] + w["x2"]) / 2.0
    for c_name, keys in cat_keywords:
      if any(k in t_low for k in keys):
        found_cats.append((cy_w, c_name))
    for col_name, keys in col_keywords:
      if any(k in t_low for k in keys):
        found_cols.append((cx_w, cy_w, col_name))

  # На чистом эталоне настоящие пустые квадраты имеют белый центр (fill <= 0.02, std <= 15)
  clean_empty_boxes = [
      b for b in all_boxes
      if b["fill_ratio"] <= 0.02 and b.get("std_dev", 0) <= 15.0
  ]

  large_boxes = [
      b for b in clean_empty_boxes
      if b["type"] == "large_lens" and h_t * 0.14 <= b["cy"] <= h_t * 0.68
  ]
  # Группируем крупные квадраты по X-колонкам, чтобы знать индекс (1.74 / 1.67 / 1.6) даже если OCR не прочитал цифру
  large_boxes.sort(key=lambda b: (b["x"] // 40, b["y"]))

  grid_cells = []
  # Считаем номер строки внутри каждого блока/колонки (0 -> 1.74, 1 -> 1.67, 2 -> 1.6)
  index_by_row_order = ["1.74", "1.67", "1.6"]
  # 1. Предварительно определяем категорию и колонку для каждого крупного квадрата
  enriched_large = []
  section_y_groups = {}

  for box in large_boxes:
    above_cats = [(box["cy"] - y, name) for y, name in found_cats if y < box["cy"]]
    cat_name = min(above_cats, key=lambda item: item[0])[1] if above_cats else "Не определено"

    if box["cx"] < w_t * 0.46:
      col_name = "ЛЮКС"
    elif box["cx"] < w_t * 0.74:
      col_name = "ПРЕМИУМ"
    else:
      col_name = "БИЗНЕС"

    sec_key = (cat_name, col_name)
    section_y_groups.setdefault(sec_key, []).append(box["y"])
    enriched_large.append((box, cat_name, col_name))

  # 2. Определяем индекс (1.74 / 1.67 / 1.6) и цену внутри каждой секции (категория + колонка)
  for box, cat_name, col_name in enriched_large:
    row_words = [
        w for w in ocr_words
        if abs(((w["y1"] + w["y2"]) / 2.0) - box["cy"]) <= box["h"] * 1.15
    ]
    left_words = [
        w for w in row_words if -8 <= (box["x"] - w["x2"]) <= box["w"] * 4.2
    ]
    left_words.sort(key=lambda item: item["x1"])
    left_str = " ".join([w["text"] for w in left_words]).strip()

    idx_match = re.search(r"(?<!\d)(1[.,]74|1[.,]67|1[.,]60?)", left_str)
    if idx_match:
      lens_index = idx_match.group(1).replace(",", ".")
      if lens_index == "1.60":
        lens_index = "1.6"
    else:
      ys = sorted(section_y_groups[(cat_name, col_name)])
      row_idx = ys.index(box["y"])
      if len(ys) == 2:
        # В блоке из 2 строк (напр. Однофокальные -> БИЗНЕС) идут 1.67 и 1.6
        lens_index = ["1.67", "1.6"][min(row_idx, 1)]
      else:
        lens_index = index_by_row_order[row_idx % 3]

    after_idx = left_str[idx_match.end() :] if idx_match else left_str
    after_idx_joined = re.sub(r"(\d)\s+(\d)", r"\1\2", after_idx)
    price_val = fix_ocr_number(after_idx_joined)

    grid_cells.append({
        "type": "large_lens",
        "x": box["x"],
        "y": box["y"],
        "w": box["w"],
        "h": box["h"],
        "category": cat_name,
        "tier": col_name,
        "index": lens_index,
        "price_ocr": price_val,
        "raw_label": left_str,
    })

  # Мелкие квадраты опций (находятся в зоне y: 55%..85% высоты эталона, размер ~14x14 px)
  small_boxes = [
      b for b in clean_empty_boxes
      if b["type"] == "small_option"
      and b["w"] >= w_t * 0.0145
      and h_t * 0.55 <= b["cy"] <= h_t * 0.85
  ]

  for box in small_boxes:
    opt_label = resolve_small_option_label(box, ocr_words, w_t)
    if not opt_label or "цвет" in opt_label.lower():
      continue
    opt_price = fix_ocr_number(opt_label, max_val=50000)
    grid_cells.append({
        "type": "small_option",
        "x": box["x"],
        "y": box["y"],
        "w": box["w"],
        "h": box["h"],
        "option": opt_label,
        "price_ocr": opt_price,
    })

  return grid_cells


def load_template_features():
  """Загружает эталонные бланки из examples/, строит их ORB-признаки и шахматную карту клеток."""
  templates = []
  if not os.path.exists(EXAMPLES_DIR):
    return templates

  orb = getattr(cv2, "ORB_create")(nfeatures=2500)
  for fname in sorted(os.listdir(EXAMPLES_DIR)):
    if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
      continue
    fpath = os.path.join(EXAMPLES_DIR, fname)
    img_arr = np.fromfile(fpath, dtype=np.uint8)
    tpl_img = cv2.imdecode(img_arr, cv2.IMREAD_GRAYSCALE)
    if tpl_img is None:
      continue

    h_t, w_t = tpl_img.shape[:2]
    kp, des = orb.detectAndCompute(tpl_img, None)
    if des is not None and len(kp) >= 30:
      grid_cells = build_template_grid_map(fpath, w_t, h_t)
      templates.append({
          "name": fname,
          "w": w_t,
          "h": h_t,
          "gray": tpl_img,
          "kp": kp,
          "des": des,
          "grid_cells": grid_cells,
      })
  return templates


def align_and_validate_blank(image_path, templates):
  """Пытается найти эталонный бланк на фото, проверяет его целостность в кадре
  и выравнивает перспективу в ровный квадрат out_size x out_size.
  Возвращает (aligned_temp_path, metrics_dict) или (None, reason_str).
  """
  if not templates:
    return None, "Нет эталонов в папке examples/"

  img_arr = np.fromfile(image_path, dtype=np.uint8)
  color_img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
  if color_img is None:
    return None, "Не удалось прочитать изображение"

  h_img, w_img = color_img.shape[:2]
  gray_img = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)

  orb = getattr(cv2, "ORB_create")(nfeatures=3000)
  kp_img, des_img = orb.detectAndCompute(gray_img, None)
  if des_img is None or len(kp_img) < 30:
    return None, "Мало визуальных деталей на фото"

  bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
  best_match_info = None

  for tpl in templates:
    matches = bf.knnMatch(tpl["des"], des_img, k=2)
    good = []
    for pair in matches:
      if len(pair) == 2 and pair[0].distance < 0.76 * pair[1].distance:
        good.append(pair[0])

    if len(good) < 18:
      continue

    src_pts = np.array(
        [tpl["kp"][m.queryIdx].pt for m in good], dtype=np.float32
    ).reshape(-1, 1, 2)
    dst_pts = np.array(
        [kp_img[m.trainIdx].pt for m in good], dtype=np.float32
    ).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None or mask is None:
      continue

    inliers = int(mask.sum())
    if inliers < 15:
      continue

    w_t, h_t = tpl["w"], tpl["h"]
    tpl_corners = np.array(
        [[0, 0], [w_t, 0], [w_t, h_t], [0, h_t]], dtype=np.float32
    ).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(tpl_corners, H)
    pts = projected.reshape(4, 2)

    if not cv2.isContourConvex(pts.astype(np.int32)):
      continue

    margin_x = w_img * 0.05
    margin_y = h_img * 0.05
    out_of_bounds = any(
        x < -margin_x or x > w_img + margin_x or y < -margin_y or y > h_img + margin_y
        for x, y in pts
    )
    if out_of_bounds:
      continue

    top_w = float(np.linalg.norm(pts[1] - pts[0]))
    bot_w = float(np.linalg.norm(pts[2] - pts[3]))
    left_h = float(np.linalg.norm(pts[3] - pts[0]))
    right_h = float(np.linalg.norm(pts[2] - pts[1]))

    if min(top_w, bot_w, left_h, right_h) < min(w_img, h_img) * 0.25:
      continue

    ratio_w = max(top_w, bot_w) / max(1.0, min(top_w, bot_w))
    ratio_h = max(left_h, right_h) / max(1.0, min(left_h, right_h))
    aspect = ((top_w + bot_w) / 2.0) / max(1.0, (left_h + right_h) / 2.0)

    tpl_aspect = w_t / max(1.0, float(h_t))
    if ratio_w > 1.45 or ratio_h > 1.45 or not (tpl_aspect * 0.65 <= aspect <= tpl_aspect * 1.45):
      continue

    if best_match_info is None or inliers > best_match_info["inliers"]:
      best_match_info = {
          "inliers": inliers,
          "pts": pts,
          "template_name": tpl["name"],
          "w": w_t,
          "h": h_t,
          "grid_cells": tpl["grid_cells"],
      }

  if not best_match_info:
    return None, "Бланк обрезан, искажён или отсутствует в кадре"

  out_w, out_h = best_match_info["w"], best_match_info["h"]
  dst_rect = np.array(
      [[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]],
      dtype=np.float32,
  )
  M_warp = cv2.getPerspectiveTransform(
      best_match_info["pts"].astype(np.float32), dst_rect
  )
  warped = cv2.warpPerspective(
      color_img, M_warp, (out_w, out_h), flags=cv2.INTER_CUBIC
  )

  tmp_fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
  os.close(tmp_fd)
  cv2.imwrite(tmp_path, warped, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
  return tmp_path, best_match_info


def detect_checked_cells_by_template(aligned_path, grid_cells):
  """Проверяет центр каждой известной клетки из эталона на наличие галочки (без наезда на рамку)."""
  img = cv2.imread(aligned_path, cv2.IMREAD_GRAYSCALE)
  if img is None:
    return [], []

  h_img, w_img = img.shape[:2]
  thresh = cv2.adaptiveThreshold(
      img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 11
  )

  selected_lenses = []
  selected_options = []

  for cell in grid_cells:
    x, y, w, h = cell["x"], cell["y"], cell["w"], cell["h"]
    pad_x = max(3, int(w * 0.30))
    pad_y = max(3, int(h * 0.30))

    x1 = max(0, x + pad_x)
    y1 = max(0, y + pad_y)
    x2 = min(w_img, x + w - pad_x)
    y2 = min(h_img, y + h - pad_y)
    if x2 <= x1 or y2 <= y1:
      continue

    inner_bin = thresh[y1:y2, x1:x2]
    inner_gray = img[y1:y2, x1:x2]
    fill = cv2.countNonZero(inner_bin) / float(inner_bin.size)
    std_val = float(np.std(inner_gray))

    # Галочка ручкой даёт заполнение 0.24..0.62 (ниже 0.24 — шум сжатия JPEG/WebP в пустом квадрате)
    if 0.24 <= fill <= 0.62 and std_val > 38.0:
      if cell["type"] == "large_lens":
        item = dict(cell)
        item["fill_ratio"] = round(fill, 3)
        selected_lenses.append(item)
      elif cell["type"] == "small_option":
        item = dict(cell)
        item["fill_ratio"] = round(fill, 3)
        selected_options.append(item)

  return selected_lenses, selected_options


def find_best_blank_candidate():
  """Сканирует папку downloaded_images, находит фото бумажного бланка,
  выбирает наиболее подходящий (самый ранний с корректной геометрией)
  и возвращает словарь с данными победителя для распознавания рукописных зон."""
  print("Старт локального анализатора бланков...", flush=True)
  ensure_dirs()
  debug_dir = DUMPS_DIR / "debug_crops"
  if debug_dir.exists():
    shutil.rmtree(debug_dir)
  debug_dir.mkdir(parents=True, exist_ok=True)

  src_folder = str(IMAGES_DIR)
  if not os.path.exists(src_folder):
    print(f"Папка {IMAGES_DIR} не найдена.")
    return {"error": "Папка изображений не найдена"}

  files = sorted([
      f
      for f in os.listdir(src_folder)
      if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
  ])

  if not files:
    print("В папке downloaded_images нет картинок.")
    return {"error": "Нет изображений"}

  rules = get_rules_config()
  blank_phrases = rules.get("blank_phrases", [])
  valid_small_hints = rules.get("valid_small_hints", [])


  templates = load_template_features()
  print(f"Загружено эталонов бланка: {len(templates)} шт.", flush=True)

  candidates = []

  for idx, fname in enumerate(files):
    print(f"[{idx + 1}/{len(files)}] Проверяю {fname}...", flush=True)
    fpath = os.path.join(src_folder, fname)

    aligned_jpg, align_info = align_and_validate_blank(fpath, templates)
    geometrically_valid = isinstance(align_info, dict) and aligned_jpg is not None

    if geometrically_valid:
      tmp_jpg = aligned_jpg
      w_img, h_img = align_info["w"], align_info["h"]
      print(
          f"   -> Геометрия OK (эталон: {align_info['template_name']},"
          f" точек: {align_info['inliers']},"
          f" клеток карты: {len(align_info['grid_cells'])})",
          flush=True,
      )
    else:
      print(f"   -> Геометрия: {align_info}", flush=True)
      tmp_jpg, w_img, h_img = prepare_temp_resized_image(fpath)
      if not tmp_jpg:
        continue

    try:
      ocr_words = run_ocr(tmp_jpg)
      _, _, _, checked_boxes = detect_checkboxes_by_scale(tmp_jpg)
      if geometrically_valid:
        tpl_lenses, tpl_opts = detect_checked_cells_by_template(
            tmp_jpg, align_info["grid_cells"]
        )
      else:
        tpl_lenses, tpl_opts = [], []
    finally:
      if not geometrically_valid and os.path.exists(tmp_jpg):
        os.remove(tmp_jpg)

    ocr_words_sorted = sorted(ocr_words, key=lambda w: (w["y1"] // 15, w["x1"]))
    lines_with_x = []
    if ocr_words_sorted:
      curr_line = [ocr_words_sorted[0]]
      for w in ocr_words_sorted[1:]:
        if abs(w["y1"] - curr_line[-1]["y1"]) <= 15:
          curr_line.append(w)
        else:
          curr_line.sort(key=lambda item: item["x1"])
          lines_with_x.append({
              "text": " ".join([x["text"] for x in curr_line]),
              "x1": curr_line[0]["x1"],
              "x2": curr_line[-1]["x2"],
              "y1": curr_line[0]["y1"],
          })
          curr_line = [w]
      curr_line.sort(key=lambda item: item["x1"])
      lines_with_x.append({
          "text": " ".join([x["text"] for x in curr_line]),
          "x1": curr_line[0]["x1"],
          "x2": curr_line[-1]["x2"],
          "y1": curr_line[0]["y1"],
      })

    matched_phrases = set()
    kw_x = []
    for l_obj in lines_with_x:
      for phrase in blank_phrases:
        if is_similar(phrase, l_obj["text"], threshold=0.72):
          matched_phrases.add(phrase)
          kw_x.extend([l_obj["x1"], l_obj["x2"]])

    span_ratio = (
        (max(kw_x) - min(kw_x)) / float(w_img) if kw_x and w_img > 0 else 0.0
    )
    score = len(matched_phrases) * 15 + int(span_ratio * 100)

    print(
        f"   -> Фраз бланка: {len(matched_phrases)}, ширина:"
        f" {int(span_ratio * 100)}% -> Балл: {score}",
        flush=True,
    )

    if geometrically_valid or len(matched_phrases) >= 3:
      candidates.append({
          "index": idx,
          "fname": fname,
          "score": score,
          "w_img": w_img,
          "h_img": h_img,
          "ocr_words": ocr_words,
          "lines_with_x": lines_with_x,
          "checked_boxes": checked_boxes,
          "geometrically_valid": geometrically_valid,
          "tmp_aligned_path": tmp_jpg if geometrically_valid else None,
          "tpl_lenses": tpl_lenses,
          "tpl_opts": tpl_opts,
      })
    elif geometrically_valid and os.path.exists(tmp_jpg):
      os.remove(tmp_jpg)

  if not candidates:
    print("\nБланк заказа среди фотографий не найден.")
    return {"error": "Бланк среди фото не найден"}

  geom_pool = [c for c in candidates if c.get("geometrically_valid")]
  pool = geom_pool if geom_pool else candidates
  best = min(pool, key=lambda c: c["index"])
  print(
      f"\n-> ВЫБРАН ЛУЧШИЙ БЛАНК: {best['fname']} (балл: {best['score']})",
      flush=True,
  )

  # Удаляем временные выровненные файлы всех проигравших кандидатов
  for c in candidates:
    if c is not best:
      p_tmp = c.get("tmp_aligned_path")
      if p_tmp and os.path.exists(p_tmp):
        os.remove(p_tmp)

  return {
      "best": best,
      "valid_small_hints": valid_small_hints,
  }
