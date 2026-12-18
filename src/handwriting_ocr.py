from config_loader import DUMPS_DIR, get_blank_settings, get_rules_config
from difflib import SequenceMatcher
import os
import re
import shutil
import tempfile
import cv2
import numpy as np
from PIL import Image


_PARSEQ_MODEL = None


def get_parseq_engine():
  """Лениво загружает лёгкую SOTA-модель PARSeq (~90 МБ) через torch.hub."""
  global _PARSEQ_MODEL
  if _PARSEQ_MODEL is None:
    import torch
    print("   -> Загрузка нейросети рукописного OCR (PARSeq ~90 МБ)...", flush=True)
    _PARSEQ_MODEL = torch.hub.load(
        "baudm/parseq", "parseq", pretrained=True, trust_repo=True
    ).eval()
  return _PARSEQ_MODEL


def pil_to_parseq_tensor(pil_img):
  """Готовит PIL.Image к формату входа PARSeq (3, 32, 128) со значениями [-1, 1]."""
  import torch
  resized = pil_img.convert("RGB").resize((128, 32), Image.Resampling.BICUBIC)
  arr = np.asarray(resized, dtype=np.float32) / 255.0
  arr = (arr - 0.5) / 0.5
  return torch.from_numpy(arr).permute(2, 0, 1)


def is_dash_or_empty_crop(norm_gray):
  """Определяет, пуста ли ячейка (или содержит только прочерк / остаток рамки)."""
  h, w = norm_gray.shape
  if h < 10 or w < 10:
    return True
  # Берём строго центральную зону (отступаем от границ таблицы по 22% сверху/снизу и 16% по бокам)
  center = norm_gray[int(h * 0.22) : int(h * 0.78), int(w * 0.16) : int(w * 0.84)]
  if center.size == 0:
    return True
  _, binary = cv2.threshold(
      center, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
  )
  ys, xs = np.where(binary > 0)
  # Если в центре меньше 32 тёмных пикселей — ячейка пустая
  if len(ys) < 32:
    return True
  ink_height = int(ys.max() - ys.min() + 1)
  ink_width = int(xs.max() - xs.min() + 1)
  # Горизонтальный прочерк или линия рамки (малая высота < 35% центра и вытянутость > 2.1)
  if ink_height < center.shape[0] * 0.35 and ink_width > ink_height * 2.1:
    return True
  return False


def preprocess_crop_for_ocr(crop_bgr, is_line_field=False, is_rx_cell=False):
  """Бережно очищает фон, сохраняя тонкие штрихи синей ручки и убирая линию подчёркивания."""
  b, g, r = cv2.split(crop_bgr)
  gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

  blue_diff = cv2.subtract(b, r)
  enhanced = cv2.subtract(gray, cv2.multiply(blue_diff, 0.7))

  bg = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=19, sigmaY=19)
  norm = cv2.divide(enhanced, bg, scale=255)

  h, w = norm.shape
  pad_x = max(1, int(w * 0.07))
  pad_y = max(1, int(h * 0.04))
  if w > 12 and h > 12:
    norm = norm[pad_y : h - pad_y, pad_x : w - pad_x]

  if is_rx_cell and is_dash_or_empty_crop(norm):
    return None

  if is_line_field and norm.shape[0] > 15:
    cut_y = int(norm.shape[0] * 0.87)
    norm[cut_y:, :] = np.clip(
        norm[cut_y:, :].astype(np.int16) + 65, 0, 255
    ).astype(np.uint8)

  norm = np.clip((norm.astype(np.float32) - 128) * 1.35 + 128, 0, 255).astype(
      np.uint8
  )
  kernel = np.ones((2, 2), np.uint8)
  norm = cv2.erode(norm, kernel, iterations=1)

  padded = cv2.copyMakeBorder(
      norm, 12, 12, 16, 16, cv2.BORDER_CONSTANT, value=255
  )
  rgb = cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB)
  return Image.fromarray(rgb)


def run_parseq_batch(pil_images_dict):
  """Распознает словарь {ключ: PIL.Image} через PARSeq. При сбое возвращает None (урезанный режим)."""
  if not pil_images_dict:
    return {}

  try:
    import torch
    parseq = get_parseq_engine()
    keys = list(pil_images_dict.keys())
    tensors = torch.stack(
        [pil_to_parseq_tensor(pil_images_dict[k]) for k in keys]
    )

    with torch.no_grad():
      logits = parseq(tensors)
      probs = logits.softmax(-1)
      preds, _ = parseq.tokenizer.decode(probs)

    return {k: txt.strip() for k, txt in zip(keys, preds)}
  except Exception as e:
    print(
        f"   -> [ВНИМАНИЕ] Нейросеть PARSeq недоступна ({e}).\n"
        "      Переключаюсь в урезанный режим (без распознавания рукописных полей).",
        flush=True,
    )
    return None


def save_upscaled_crop(img, x1, y1, x2, y2, temp_files_list):
  """Вырезает область с защитой от выхода за границы, увеличивает 2x и сохраняет во временный файл."""
  h_img, w_img = img.shape[:2]
  x1 = max(0, min(w_img - 1, int(x1)))
  y1 = max(0, min(h_img - 1, int(y1)))
  x2 = max(x1 + 2, min(w_img, int(x2)))
  y2 = max(y1 + 2, min(h_img, int(y2)))

  crop = img[y1:y2, x1:x2]
  if crop.size == 0:
    return None, 0.0

  gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
  # Оцениваем плотность чернил (полезно для проверки, пустое ли поле ЦВЕТ)
  _, bin_inv = cv2.threshold(
      gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
  )
  ink_ratio = cv2.countNonZero(bin_inv) / float(bin_inv.size)

  # Увеличиваем в 2 раза и повышаем контраст для лучшего чтения рукописных цифр
  enlarged = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
  tmp_fd, tmp_path = tempfile.mkstemp(suffix=".jpg")
  os.close(tmp_fd)
  cv2.imwrite(tmp_path, enlarged, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
  temp_files_list.append(tmp_path)
  return tmp_path, round(ink_ratio, 4)


def fix_ocr_number(raw_str, max_val=170000):
  trans = str.maketrans({
      "О": "0", "о": "0", "O": "0", "o": "0",
      "З": "3", "Б": "6", "В": "8", "S": "5",
      "I": "1", "l": "1", "|": "1",
  })
  fixed = raw_str.translate(trans)
  fixed = re.sub(r"(\d)\s+(\d)", r"\1\2", fixed)
  m = re.search(r"(\d[\d\s]{2,8}\d)", fixed)
  if not m:
    return None

  digits_only = re.sub(r"\s+", "", m.group(1))
  if not digits_only.isdigit():
    return None

  val = int(digits_only)
  if val <= max_val:
    return val

  s_val = str(val)
  # 1. Рукописная '1' с длинным носиком часто читается как '7' (напр. 703000 -> 103000)
  if s_val.startswith("7"):
    alt_1 = int("1" + s_val[1:])
    if alt_1 <= max_val:
      return alt_1
  # 2. Линия таблицы слева прилипла как лишняя цифра спереди (напр. 120800 -> 20800)
  if len(s_val) >= 6:
    tail_val = int(s_val[1:])
    if tail_val <= max_val:
      return tail_val
  # 3. Максимум один лишний ноль в конце (напр. 1030000 -> 103000)
  if len(s_val) >= 6 and s_val.endswith("0"):
    trimmed_zero = int(s_val[:-1])
    if trimmed_zero <= max_val:
      return trimmed_zero
  return val


def parse_rx_cell_text(raw_text, col_name):
  """Разбирает сырой текст из ячейки рецепта: возвращает основной вариант 
  и список кандидатов (с разделителем и без)."""
  cleaned = re.sub(r"[\r\n\t]+", " ", raw_text or "").strip()
    # Если вертикальная граница ячейки распозналась как '1' перед знаком 
  cleaned = re.sub(r"^1\s*([+-]\s*\d)", r"\1", cleaned)
  cleaned = re.sub(r"[^0-9.,+\-planPLAN\s]", "", cleaned).strip()

  if not cleaned or cleaned in ("-", ".", ","):
    return {"raw": "—", "sign": None, "value": None, "candidates": []}

  if "plan" in cleaned.lower():
    return {"raw": "plan", "sign": None, "value": 0.0, "candidates": [0.0]}

  if not re.search(r"\d", cleaned):
    return {"raw": "—", "sign": None, "value": None, "candidates": []}

  fixed = cleaned.replace(",", ".")
  # Для оси (AXIS) дробных значений не бывает — пробелы просто убираем ("0 85" -> "085" -> 85)
  if col_name == "AXIS":
    fixed = re.sub(r"\s+", "", fixed)
  else:
    # Для остальных полей пробел между цифрами считаем потерянной запятой ("4 25" -> "4.25")
    fixed = re.sub(r"(\d)\s+(\d{1,2})\b", r"\1.\2", fixed)

  has_dot = "." in fixed

  sign = None
  if "+" in fixed:
    sign = "+"
  elif "-" in fixed:
    sign = "-"

  m = re.search(r"([+-]?\s*\d+(?:\.\d+)?)", fixed)
  if not m:
    return {"raw": cleaned, "sign": sign, "value": None, "candidates": []}

  num_str = re.sub(r"\s+", "", m.group(1))
  try:
    base_val = float(num_str)
  except ValueError:
    return {"raw": cleaned, "sign": sign, "value": None, "candidates": []}

  if sign == "-" and base_val > 0:
    base_val = -base_val

  # Формируем варианты: сначала распознанный как есть, затем с предполагаемым разделителем
  raw_variants = [base_val]
  if not has_dot and base_val != 0:
    if col_name in ("SPH", "CYL", "ADD"):
      raw_variants.extend([base_val / 100.0, base_val / 10.0])
      # Если 4 цифры и вторая цифра 7/9 — это часто рукописная запятая (напр. 1925 -> 1.25, 0950 -> 0.50)
      abs_digits = str(int(abs(base_val)))
      if len(abs_digits) == 4 and abs_digits[1] in ("7", "9", "1"):
        alt_num = float(f"{abs_digits[0]}.{abs_digits[2:]}")
        raw_variants.extend([alt_num, -alt_num])
    elif col_name in ("PD", "SH"):
      raw_variants.append(base_val / 10.0)
    elif col_name == "AXIS":
      # Рукописный знак градуса в конце угла (11° -> "110") отсекаем как кандидат
      int_ax = int(abs(base_val))
      if 100 <= int_ax <= 180 and int_ax % 10 == 0:
        raw_variants.append(float(int_ax // 10))

  # Если вертикальная рамка таблицы приклеилась как '1' спереди (напр. "11,25" -> 1.25)
  if col_name in ("SPH", "CYL"):
    for v in list(raw_variants):
      if 10.0 <= abs(v) <= 25.0:
        sign_mult = -1.0 if v < 0 else 1.0
        stripped_one = round(sign_mult * (abs(v) - 10.0), 2)
        if stripped_one > 0:
          raw_variants.append(stripped_one)

  # Для CYL в оптике чаще знак минус, если знак не распознался — добавляем отрицательный вариант
  if col_name == "CYL" and sign is None:
    raw_variants.extend([-abs(v) for v in list(raw_variants) if v > 0])

  ranges = {
      "SPH": (-25.0, 25.0),
      "CYL": (-10.0, 10.0),
      "AXIS": (0.0, 180.0),
      "ADD": (0.25, 3.5),
      "PD": (20.0, 45.0),
      "SH": (10.0, 40.0),
  }

  valid_candidates = []
  lo, hi = ranges.get(col_name, (-999.0, 999.0))
  for v in raw_variants:
    if not (lo <= v <= hi):
      continue
    if col_name in ("SPH", "CYL") and abs((v * 100) % 25) > 0.01:
      continue
    if col_name in ("PD", "SH") and abs((v * 10) % 5) > 0.01:
      continue
    if v not in valid_candidates:
      valid_candidates.append(v)

  primary_val = valid_candidates[0] if valid_candidates else None
  return {
      "raw": cleaned,
      "sign": sign,
      "value": primary_val,
      "candidates": valid_candidates,
  }


HOYA_COLOR_VOCAB = get_rules_config().get("hoya_color_vocab", [])

def normalize_hoya_color_text(raw_ocr):
  """Сопоставляет сырой OCR строки ЦВЕТ со словарём покрытий и цветов HOYA."""
  if not raw_ocr:
    return ""
  # Делим слова по заглавным буквам
  spaced_ocr = re.sub(r"([a-zа-я0-9])([A-ZА-Я])", r"\1 \2", raw_ocr)
  words = re.findall(r"[a-zA-Zа-яА-Я0-9/%]+", spaced_ocr)
  matched_terms = []
  for w in words:
    if len(w) < 3:
      continue
    w_low = w.lower()
    best_term = None
    best_score = 0.0
    for term in HOYA_COLOR_VOCAB:
      score = SequenceMatcher(None, w_low, term.lower()).ratio()
      if score > best_score:
        best_score = score
        best_term = term
    if best_term and best_score >= 0.65 and best_term not in matched_terms:
      matched_terms.append(best_term)

  if matched_terms:
    return f"{' '.join(matched_terms)} (сырой OCR: {raw_ocr})"
  return raw_ocr


def extract_handwritten_zones(image_path, w_img, h_img, photo_prefix=""):
  """На выровненном по эталону бланке вырезает ячейки рецепта, оправу, ЦВЕТ и суммы по фиксированной сетке."""
  img = cv2.imread(image_path)
  if img is None:
    return {}

  debug_dir = DUMPS_DIR / "debug_crops"
  debug_dir.mkdir(parents=True, exist_ok=True)

  crops_to_run = {}
  pil_crops_to_run = {}
  temp_files = []
  ink_stats = {}
  line_fields = {"frame_name", "frame_price", "color_line"}

  def add_zone(key, x1_r, y1_r, x2_r, y2_r):
    p, ink = save_upscaled_crop(
        img, w_img * x1_r, h_img * y1_r, w_img * x2_r, h_img * y2_r, temp_files
    )
    if p:
      ink_stats[key] = ink
      prefix = f"{photo_prefix}_" if photo_prefix else ""
      shutil.copy2(p, debug_dir / f"{prefix}{key}.jpg")

      # Пропускаем явно пустые ячейки рецепта/сумм (ускоряет работу в 2-3 раза)
      if key == "discount_box":
        min_ink = 0.025
      elif key in line_fields:
        min_ink = 0.008
      else:
        min_ink = 0.014
      if ink < min_ink:
        return

      h_img_local, w_img_local = img.shape[:2]
      cx1 = max(0, min(w_img_local - 1, int(w_img_local * x1_r)))
      cy1 = max(0, min(h_img_local - 1, int(h_img_local * y1_r)))
      cx2 = max(cx1 + 2, min(w_img_local, int(w_img_local * x2_r)))
      cy2 = max(cy1 + 2, min(h_img_local, int(h_img_local * y2_r)))
      raw_crop = img[cy1:cy2, cx1:cx2]
      pil_img = preprocess_crop_for_ocr(
          raw_crop,
          is_line_field=(key in line_fields),
          is_rx_cell=key.startswith("rx_"),
      )
      if pil_img is not None:
        crops_to_run[key] = p
        pil_crops_to_run[key] = pil_img

  try:
    # 1. Таблица рецепта (финальная точная калибровка для OD и OS)
    rx_right_cols = [
        ("SPH", 0.081, 0.151, 0.059, 0.086),
        ("CYL", 0.156, 0.229, 0.059, 0.086),
        ("AXIS", 0.234, 0.305, 0.059, 0.087),
        ("ADD", 0.313, 0.381, 0.060, 0.087),
        ("PD", 0.388, 0.462, 0.061, 0.087),
        ("SH", 0.472, 0.539, 0.060, 0.087),
    ]
    for c_name, x1_r, x2_r, y1_r, y2_r in rx_right_cols:
      add_zone(f"rx_Right_{c_name}", x1_r, y1_r, x2_r, y2_r)

    rx_left_cols = [
        ("SPH", 0.081, 0.151, 0.0885, 0.1155),
        ("CYL", 0.156, 0.229, 0.088, 0.117),
        ("AXIS", 0.234, 0.309, 0.088, 0.117),
        ("ADD", 0.314, 0.381, 0.0885, 0.118),
        ("PD", 0.388, 0.458, 0.0895, 0.118),
        ("SH", 0.466, 0.536, 0.0905, 0.118),
    ]
    for c_name, x1_r, x2_r, y1_r, y2_r in rx_left_cols:
      add_zone(f"rx_Left_{c_name}", x1_r, y1_r, x2_r, y2_r)

    # 2. Наименование оправы и стоимость оправы
    add_zone("frame_name", 0.273, 0.119, 0.574, 0.176)
    add_zone("frame_price", 0.767, 0.135, 0.960, 0.164)

    # 3. Поле ЦВЕТ: (справа от подписи ЦВЕТ:)
    add_zone("color_line", 0.475, 0.750, 0.960, 0.815)

    # 4. СКИДКА и СУММА К ОПЛАТЕ
    add_zone("discount_box", 0.164, 0.923, 0.350, 0.967)
    add_zone("total_box", 0.590, 0.923, 0.840, 0.969)


    ocr_batch_res = run_parseq_batch(pil_crops_to_run)
    if ocr_batch_res is None:
      ocr_batch_res = {}
  finally:
    for tf in temp_files:
      if os.path.exists(tf):
        os.remove(tf)


  rx_table = {"Right": {}, "Left": {}}
  for eye in ("Right", "Left"):
    for c_name in ("SPH", "CYL", "AXIS", "ADD", "PD", "SH"):
      key = f"rx_{eye}_{c_name}"
      if key in ocr_batch_res:
        parsed = parse_rx_cell_text(ocr_batch_res[key], c_name)
        parsed["ink_ratio"] = ink_stats.get(key, 0.0)
        rx_table[eye][c_name] = parsed

  frame_raw = re.sub(r"[\r\n|]+", " ", ocr_batch_res.get("frame_name", "")).strip()
  bad_chars = len(re.findall(r"[^a-zA-Zа-яА-Я0-9\s\(\)\-\./]", frame_raw))
  if bad_chars > 2 or len(re.findall(r"[a-zA-Zа-яА-Я0-9]", frame_raw)) < 3:
    frame_raw = ""

  frame_price_val = fix_ocr_number(
      ocr_batch_res.get("frame_price", ""), max_val=150000
  )

  raw_color_ocr = re.sub(r"[\r\n]+", " ", ocr_batch_res.get("color_line", "")).strip()
  # Если распознался только прочерк или знаки препинания (напр. "-" или ".") — поле пустое
  if not re.search(r"[a-zA-Zа-яА-Я0-9]", raw_color_ocr):
    raw_color_ocr = ""
  color_raw = normalize_hoya_color_text(raw_color_ocr)
  color_ink = ink_stats.get("color_line", 0.0)
  is_color_filled = bool(raw_color_ocr) or color_ink > 0.035

  disc_val = fix_ocr_number(ocr_batch_res.get("discount_box", ""), max_val=30000)
  blank_cfg = get_blank_settings()
  fixed_discounts = blank_cfg.get("fixed_discounts", [])
  if disc_val is not None and fixed_discounts and disc_val not in fixed_discounts:
    # Если распознанное число по длине совпадает с фиксированной скидкой и отличается 1-2 цифрами (напр. 7800 -> 4800)
    d_str = str(disc_val)
    for fd in fixed_discounts:
      fd_str = str(fd)
      if len(d_str) == len(fd_str) and SequenceMatcher(None, d_str, fd_str).ratio() >= 0.70:
        disc_val = fd
        break
  tot_val = fix_ocr_number(ocr_batch_res.get("total_box", ""), max_val=250000)

  return {
      "rx_table": rx_table,
      "frame_name_ocr": frame_raw or None,
      "frame_price_ocr": frame_price_val,
      "color_line_ocr": color_raw or None,
      "color_raw_unfiltered": raw_color_ocr or None,
      "color_line_filled": is_color_filled,
      "color_line_ink": color_ink,
      "discount_box_ocr": disc_val,
      "total_box_ocr": tot_val,
  }
