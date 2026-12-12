from config_loader import DUMPS_DIR, EXAMPLES_DIR, IMAGES_DIR, ensure_dirs
from difflib import SequenceMatcher
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import cv2
import numpy as np

OUTPUT_JSON = "blank_local_data.json"


from PIL import Image

_TROCR_PROCESSOR = None
_TROCR_MODEL = None


_PARSEQ_MODEL = None

def get_parseq_engine():
  """Лениво загружает SOTA-модель PARSeq (~90 МБ) через torch.hub."""
  global _PARSEQ_MODEL
  if _PARSEQ_MODEL is None:
    import torch
    print("   -> Загрузка нейросети рукописного OCR (PARSeq ~90 МБ)...", flush=True)
    _PARSEQ_MODEL = torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True).eval()
  return _PARSEQ_MODEL

def pil_to_parseq_tensor(pil_img):
  """Готовит PIL.Image к формату входа PARSeq (1, 3, 32, 128) со значениями [-1, 1]."""
  import torch
  from PIL import Image
  resized = pil_img.convert("RGB").resize((128, 32), Image.Resampling.BICUBIC)
  arr = np.asarray(resized, dtype=np.float32) / 255.0
  arr = (arr - 0.5) / 0.5  # нормализация [-1, 1]
  tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (3, 32, 128)
  return tensor


def get_trocr_engine():
  """Лениво загружает и кэширует в памяти модель TrOCR (резервный вариант)."""
  global _TROCR_PROCESSOR, _TROCR_MODEL
  if _TROCR_PROCESSOR is None or _TROCR_MODEL is None:
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    import torch

    model_name = "microsoft/trocr-base-handwritten"
    print(f"   -> Загрузка нейросети рукописного OCR ({model_name})...", flush=True)
    _TROCR_PROCESSOR = TrOCRProcessor.from_pretrained(model_name)
    _TROCR_MODEL = VisionEncoderDecoderModel.from_pretrained(model_name)
    _TROCR_MODEL.eval()
  return _TROCR_PROCESSOR, _TROCR_MODEL


def is_dash_or_empty_crop(norm_gray):
  """Определяет, содержит ли ячейка только горизонтальный прочерк или пустоту."""
  h, w = norm_gray.shape
  if h < 8 or w < 8:
    return True
  # Берём центральную область без краёв рамки
  center = norm_gray[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
  if center.size == 0:
    return True
  _, binary = cv2.threshold(center, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
  ys, xs = np.where(binary > 0)
  if len(ys) < 12:
    return True
  ink_height = int(ys.max() - ys.min() + 1)
  ink_width = int(xs.max() - xs.min() + 1)
  # Прочерк имеет малую высоту (< 28% высоты центра) и вытянут по горизонтали
  if ink_height < center.shape[0] * 0.28 and ink_width > ink_height * 2.2:
    return True
  return False


def preprocess_crop_for_trocr(crop_bgr, is_line_field=False, is_rx_cell=False):
  """Бережно очищает фон, сохраняя тонкие штрихи синей ручки и убирая линию подчёркивания."""
  b, g, r = cv2.split(crop_bgr)
  gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

  # Мягкое усиление синих чернил без разрыва тонких штрихов
  blue_diff = cv2.subtract(b, r)
  enhanced = cv2.subtract(gray, cv2.multiply(blue_diff, 0.7))

  # Выравниваем фон бумаги
  bg = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=19, sigmaY=19)
  norm = cv2.divide(enhanced, bg, scale=255)

  # Подрезаем 4% по краям, чтобы убрать рамки ячеек
  h, w = norm.shape
  pad_x = max(1, int(w * 0.04))
  pad_y = max(1, int(h * 0.04))
  if w > 12 and h > 12:
    norm = norm[pad_y : h - pad_y, pad_x : w - pad_x]

  # Для ячеек рецепта проверяем, не стоит ли там просто прочерк «—»
  if is_rx_cell and is_dash_or_empty_crop(norm):
    return None

  # Для строковых полей с нижней линией мягко осветляем нижние 13%
  if is_line_field and norm.shape[0] > 15:
    cut_y = int(norm.shape[0] * 0.87)
    norm[cut_y:, :] = np.clip(norm[cut_y:, :].astype(np.int16) + 65, 0, 255).astype(np.uint8)

  # Повышаем контраст чернил и слегка утолщаем тонкие линии (erosion тёмных пикселей)
  norm = np.clip((norm.astype(np.float32) - 128) * 1.35 + 128, 0, 255).astype(np.uint8)
  kernel = np.ones((2, 2), np.uint8)
  norm = cv2.erode(norm, kernel, iterations=1)

  # Добавляем белые поля вокруг текста (TrOCR намного лучше читает, когда цифры не упираются в край)
  padded = cv2.copyMakeBorder(norm, 12, 12, 16, 16, cv2.BORDER_CONSTANT, value=255)
  enlarged = cv2.resize(padded, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
  rgb = cv2.cvtColor(enlarged, cv2.COLOR_GRAY2RGB)
  return Image.fromarray(rgb)


def run_trocr_batch(pil_images_dict):
  """Распознает словарь {ключ: PIL.Image} через PARSeq (или TrOCR при его недоступности)."""
  if not pil_images_dict:
    return {}

  # 1. Пробуем PARSeq (лёгкий ~90 МБ и точный на цифрах и латинице)
  try:
    import torch
    parseq = get_parseq_engine()
    keys = list(pil_images_dict.keys())
    tensors = torch.stack([pil_to_parseq_tensor(pil_images_dict[k]) for k in keys])

    with torch.no_grad():
      logits = parseq(tensors)
      probs = logits.softmax(-1)
      preds, _ = parseq.tokenizer.decode(probs)

    out = {k: txt.strip() for k, txt in zip(keys, preds)}
    return out
  except Exception as e:
    print(f"   -> [Внимание] Ошибка PARSeq ({e}), переключаюсь на TrOCR...", flush=True)

  # 2. Резервный вариант — TrOCR
  try:
    import torch
    processor, model = get_trocr_engine()
  except Exception as e:
    print(f"   -> [Внимание] Не удалось загрузить TrOCR ({e}), откат на системный OCR.", flush=True)
    return None

  keys = list(pil_images_dict.keys())
  images = [pil_images_dict[k] for k in keys]
  out = {}

  # Обрабатываем мини-батчами по 8 картинок, чтобы не нагружать RAM офисного ПК
  batch_size = 8
  with torch.no_grad():
    for i in range(0, len(images), batch_size):
      batch_imgs = images[i : i + batch_size]
      batch_keys = keys[i : i + batch_size]
      pixel_values = processor(images=batch_imgs, return_tensors="pt").pixel_values
      generated_ids = model.generate(pixel_values, max_new_tokens=32)
      texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
      for k, txt in zip(batch_keys, texts):
        out[k] = txt.strip()
  return out
#####

def get_script_dir():
  return os.path.dirname(os.path.abspath(__file__))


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


def run_windows_ocr_batch(crops_dict):
  """Распознаёт словарь {ключ: путь_к_картинке} за один запуск PowerShell WinRT OCR."""
  if not crops_dict:
    return {}

  items_ps = []
  for key, path in crops_dict.items():
    safe_key = key.replace("'", "''")
    safe_path = str(path).replace("'", "''")
    items_ps.append(f"@{{ key = '{safe_key}'; path = '{safe_path}' }}")

  array_literal = "@(" + ", ".join(items_ps) + ")"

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

    $engine = $null
    $availLangs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    foreach ($l in $availLangs) {{
        if ($l.LanguageTag -like 'en*') {{ $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($l); break }}
    }}
    if ($null -eq $engine -and $availLangs.Count -gt 0) {{
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($availLangs[0])
    }}

    $items = {array_literal}
    $results = @{{}}

    foreach ($it in $items) {{
        try {{
            $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($it.path)) ([Windows.Storage.StorageFile])
            $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
            $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $ocrResult = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            $results[$it.key] = $ocrResult.Text
        }} catch {{
            $results[$it.key] = ""
        }}
    }}
    $results | ConvertTo-Json -Compress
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
        cmd, capture_output=True, text=True, encoding="utf-8", timeout=25
    )
    if res.returncode == 0 and res.stdout.strip():
      return json.loads(res.stdout.strip())
  except Exception:
    pass
  return {}


def run_ocr_batch(crops_dict, numeric_keys=None):
  """Кроссплатформенный пакетный OCR для вырезанных ячеек."""
  numeric_keys = numeric_keys or set()
  if sys.platform == "win32":
    return run_windows_ocr_batch(crops_dict)

  out = {}
  if not shutil.which("tesseract"):
    return out
  for key, path in crops_dict.items():
    try:
      if key in numeric_keys:
        cmd = [
            "tesseract", str(path), "stdout",
            "-l", "eng", "--psm", "7",
            "-c", "tessedit_char_whitelist=0123456789.,+-planPLAN",
        ]
      else:
        cmd = [
            "tesseract", str(path), "stdout",
            "-l", "eng+rus", "--psm", "6",
        ]
      res = subprocess.run(
          cmd, capture_output=True, text=True, encoding="utf-8", timeout=10
      )
      out[key] = res.stdout.strip() if res.returncode == 0 else ""
    except Exception:
      out[key] = ""
  return out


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


def parse_rx_cell_text(raw_text, col_name):
  """Разбирает сырой текст из ячейки рецепта: возвращает основной вариант 
  и список кандидатов (с разделителем и без)."""
  cleaned = re.sub(r"[\r\n\t]+", " ", raw_text or "").strip()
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

  # Для CYL в оптике в 99% случаев знак минус, если знак не распознался — добавляем отрицательный вариант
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


HOYA_COLOR_VOCAB = [
    "Sensity", "Sensity 2", "Dark", "Dark 2", "Shine",
    "Grey", "Brown", "Green", "Blue",
    "Silver", "Copper", "Sun Pro", "Polarized",
    "25/0", "50/0", "75/0", "85%", "75%", "50%", "25%", "15%",
]

def normalize_hoya_color_text(raw_ocr):
  """Сопоставляет сырой OCR строки ЦВЕТ со словарём покрытий и цветов HOYA."""
  if not raw_ocr:
    return ""
  words = re.findall(r"[a-zA-Zа-яА-Я0-9/%]+", raw_ocr)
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


def extract_handwritten_zones(image_path, ocr_words, w_img, h_img, photo_prefix=""):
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
      pil_img = preprocess_crop_for_trocr(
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

    num_keys = {
        k for k in crops_to_run
        if k.startswith("rx_") or k in ("discount_box", "total_box", "frame_price")
    }
    ocr_batch_res = run_trocr_batch(pil_crops_to_run)
    if ocr_batch_res is None:
      ocr_batch_res = run_ocr_batch(crops_to_run, numeric_keys=num_keys)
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
  color_raw = normalize_hoya_color_text(raw_color_ocr)
  color_ink = ink_stats.get("color_line", 0.0)
  is_color_filled = bool(raw_color_ocr) or color_ink > 0.008

  disc_val = fix_ocr_number(ocr_batch_res.get("discount_box", ""), max_val=30000)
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


def fix_ocr_number(raw_str, max_val=170000):
  trans = str.maketrans(
      {"О": "0", "о": "0", "O": "0", "o": "0", "З": "3", "Б": "6"}
  )
  fixed = raw_str.translate(trans)
  m = re.search(r"(\d[\d\s]{2,8}\d)", fixed)
  if m:
    digits_only = re.sub(r"\s+", "", m.group(1))
    if digits_only.isdigit():
      val = int(digits_only)
      # Убираем лишний ноль в конце, если OCR приклеил его (например, 7030000 -> 703000)
      while val > max_val and str(val).endswith("0"):
        val = int(str(val)[:-1])
      # Рукописная '1' с длинным носиком часто читается OCR как '7' (703000 -> 103000)
      if val > max_val and str(val).startswith("7"):
        alt_val = int("1" + str(val)[1:])
        if alt_val <= max_val:
          return alt_val
      return val
  return None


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
  col_y_groups = {}
  for b in large_boxes:
    col_bucket = b["x"] // 50
    col_y_groups.setdefault(col_bucket, []).append(b["y"])

  index_by_row_order = ["1.74", "1.67", "1.6"]

  for box in large_boxes:
    row_words = [
        w for w in ocr_words
        if abs(((w["y1"] + w["y2"]) / 2.0) - box["cy"]) <= box["h"] * 1.15
    ]
    left_words = [
        w for w in row_words if -8 <= (box["x"] - w["x2"]) <= w_t * 0.26
    ]
    left_words.sort(key=lambda item: item["x1"])
    left_str = " ".join([w["text"] for w in left_words]).strip()

    idx_match = re.search(r"(?<!\d)(1[.,]74|1[.,]67|1[.,]60?)", left_str)
    if idx_match:
      lens_index = idx_match.group(1).replace(",", ".")
      if lens_index == "1.60":
        lens_index = "1.6"
    else:
      # Резерв по порядку строки в колонке (внутри блока из 3 строк: 1.74, 1.67, 1.6)
      ys = sorted(col_y_groups[box["x"] // 50])
      row_idx = ys.index(box["y"]) % 3
      lens_index = index_by_row_order[row_idx]

    after_idx = left_str[idx_match.end() :] if idx_match else left_str
    # Склеиваем разорванные пробелами цифры цены (напр. "64 800" -> "64800")
    after_idx_joined = re.sub(r"(\d)\s+(\d)", r"\1\2", after_idx)
    price_val = fix_ocr_number(after_idx_joined)

    above_cats = [(box["cy"] - y, name) for y, name in found_cats if y < box["cy"]]
    cat_name = min(above_cats, key=lambda item: item[0])[1] if above_cats else "Не определено"

    # На эталоне 3 колонки строго делят ширину листа: ЛЮКС (<46%), ПРЕМИУМ (<74%), БИЗНЕС (>=74%)
    if box["cx"] < w_t * 0.46:
      col_name = "ЛЮКС"
    elif box["cx"] < w_t * 0.74:
      col_name = "ПРЕМИУМ"
    else:
      col_name = "БИЗНЕС"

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


def align_and_validate_blank(image_path, templates, out_size=1200):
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

    if ratio_w > 1.45 or ratio_h > 1.45 or not (0.65 <= aspect <= 1.45):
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

    # Галочка ручкой даёт заполнение 0.20..0.62 (свыше 0.62 — это тень или дужка оправы поверх квадрата)
    if 0.20 <= fill <= 0.62 and std_val > 36.0:
      if cell["type"] == "large_lens":
        item = dict(cell)
        item["fill_ratio"] = round(fill, 3)
        selected_lenses.append(item)
      elif cell["type"] == "small_option":
        item = dict(cell)
        item["fill_ratio"] = round(fill, 3)
        selected_options.append(item)

  return selected_lenses, selected_options


def analyze_images_locally():
  print("Старт локального анализатора бланков...", flush=True)
  ensure_dirs()
  debug_dir = DUMPS_DIR / "debug_crops"
  if debug_dir.exists():
    shutil.rmtree(debug_dir)
  debug_dir.mkdir(parents=True, exist_ok=True)

  src_folder = str(IMAGES_DIR)
  out_path = str(DUMPS_DIR / OUTPUT_JSON)

  if not os.path.exists(src_folder):
    print(f"Папка {IMAGES_DIR} не найдена.")
    return {"is_order_blank": False, "error": "Папка изображений не найдена"}

  files = sorted([
      f
      for f in os.listdir(src_folder)
      if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
  ])

  if not files:
    print("В папке downloaded_images нет картинок.")
    return {"is_order_blank": False, "error": "Нет изображений"}

  blank_phrases = [
      "однофокальные линзы",
      "прогрессивные линзы",
      "офисные линзы",
      "с поддержкой аккомодации",
      "дополнительные покрытия",
      "blue control",
      "для вождения",
      "солнцезащитные",
      "фотохром",
      "поляризация",
      "монолит",
      "градиент",
      "зеркало",
      "самовывоз",
      "доставка курьером",
      "сумма к оплате",
  ]

  valid_small_hints = [
      "blue",
      "control",
      "вождения",
      "солнцезащитные",
      "sun",
      "pro",
      "фотохром",
      "поляризация",
      "монолит",
      "градиент",
      "зеркало",
      "цвет",
  ]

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
      _, _, all_boxes, checked_boxes = detect_checkboxes_by_scale(tmp_jpg)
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
    final_data = {
        "is_order_blank": False,
        "error": "Бланк среди фото не найден",
    }
  else:
    geom_pool = [c for c in candidates if c.get("geometrically_valid")]
    pool = geom_pool if geom_pool else candidates
    best = min(pool, key=lambda c: c["index"])
    print(
        f"\n-> ВЫБРАН ЛУЧШИЙ БЛАНК: {best['fname']} (балл: {best['score']})",
        flush=True,
    )

    handwritten = {}
    if best.get("geometrically_valid") and best.get("tmp_aligned_path"):
      clean_pref = os.path.splitext(best["fname"])[0]
      handwritten = extract_handwritten_zones(
          best["tmp_aligned_path"], best["ocr_words"], best["w_img"], best["h_img"], photo_prefix=clean_pref
      )

    # Удаляем все временные выровненные файлы кандидатов
    for c in candidates:
      p_tmp = c.get("tmp_aligned_path")
      if p_tmp and os.path.exists(p_tmp):
        os.remove(p_tmp)

    ocr_words = best["ocr_words"]
    w_img = best["w_img"]
    h_img = best["h_img"]
    checked_boxes = best["checked_boxes"]
    lines_with_x = best["lines_with_x"]
    full_lines = [l["text"] for l in lines_with_x]

  if best.get("geometrically_valid"):
    selected_lenses = best.get("tpl_lenses", [])
    selected_options = best.get("tpl_opts", [])
  else:
    delivery_y = h_img
    for l_obj in lines_with_x:
      if is_similar("варианты доставки", l_obj["text"], threshold=0.70):
        delivery_y = l_obj["y1"]
        break

    selected_lenses = []
    selected_options = []

    for box in checked_boxes:
      if box["cy"] >= delivery_y:
        continue

      cy = box["cy"]
      row_words = [
          w
          for w in ocr_words
          if abs(((w["y1"] + w["y2"]) / 2) - cy) <= box["h"] * 1.15
      ]

      if box["type"] == "large_lens":
        left_words = [
            w for w in row_words if 0 <= (box["x"] - w["x2"]) <= w_img * 0.22
        ]
        left_words.sort(key=lambda item: item["x1"])
        left_str = " ".join([w["text"] for w in left_words]).strip()

        idx_match = re.search(r"\b(1[.,]74|1[.,]67|1[.,]6)\b", left_str)
        if idx_match:
          lens_index = idx_match.group(1).replace(",", ".")
          after_idx = left_str[idx_match.end() :]
          price_val = fix_ocr_number(after_idx)
          cat_name, col_name = find_lens_headers(box, ocr_words)
          selected_lenses.append({
              "category": cat_name,
              "tier": col_name,
              "index": lens_index,
              "price_ocr": price_val,
              "raw_label": left_str,
              "fill_ratio": box["fill_ratio"],
          })

      elif box["type"] == "small_option":
        opt_label = resolve_small_option_label(box, ocr_words, w_img)
        opt_low = opt_label.lower()
        if any(h in opt_low for h in valid_small_hints):
          opt_price = fix_ocr_number(opt_label, max_val=50000)
          selected_options.append({
              "option": opt_label,
              "price_ocr": opt_price,
              "fill_ratio": box["fill_ratio"],
          })

  total_to_pay = None
  discount_val = None
  color_text = None

  for i, line in enumerate(full_lines):
    if is_similar("сумма к оплате", line, threshold=0.72):
      parts = re.split(r"оплат\w*", line, flags=re.IGNORECASE)
      after_part = parts[-1] if parts else line
      if i + 1 < len(full_lines):
        after_part = after_part + " " + full_lines[i + 1]
      total_to_pay = fix_ocr_number(after_part)

    if is_similar("скидка", line, threshold=0.75):
      d_parts = re.split(r"скидк\w*", line, flags=re.IGNORECASE)
      disc_part = d_parts[-1] if d_parts else line
      if "сумма" in disc_part.lower():
        disc_part = disc_part[: disc_part.lower().find("сумма")]
      discount_val = fix_ocr_number(disc_part, max_val=20000)

    if "цвет" in line.lower():
      m_col = re.search(r"цвет[:\s]*(.*)$", line, flags=re.IGNORECASE)
      if m_col and m_col.group(1).strip():
        color_text = m_col.group(1).strip()

  final_data = {
      "is_order_blank": True,
      "analyzed_file": best["fname"],
      "quality_score": best["score"],
      "selected_lenses": selected_lenses,
      "selected_options": selected_options,
      "discount_ocr": handwritten.get("discount_box_ocr") if handwritten.get("discount_box_ocr") is not None else discount_val,
      "total_to_pay_ocr": handwritten.get("total_box_ocr") or total_to_pay,
      "color_value_ocr": handwritten.get("color_line_ocr") or color_text,
      "color_line_filled": handwritten.get("color_line_filled", False),
      "rx_table": handwritten.get("rx_table", {}),
      "frame_name_ocr": handwritten.get("frame_name_ocr"),
      "frame_price_ocr": handwritten.get("frame_price_ocr"),
      "ocr_lines": full_lines,
  }

  with open(out_path, "w", encoding="utf-8") as f:
    json.dump(final_data, f, ensure_ascii=False, indent=2)

  print(f"Результат сохранён в:\n  {out_path}")
  return final_data


if __name__ == "__main__":
  try:
    analyze_images_locally()
  except Exception:
    traceback.print_exc()
