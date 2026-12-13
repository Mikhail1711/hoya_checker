import json
import os
import re
import traceback
import xml.etree.ElementTree as ET
from config_loader import DUMPS_DIR, ensure_dirs, get_blank_regex, get_rules_config

BITRIX_XML = "bitrix_full_data.xml"
PDF_XML = "pdf_parsed_data.xml"
OUTPUT_JSON = "structured_order.json"


def clean_spaces(text):
  if not text:
    return ""
  return re.sub(r"[\s\xa0]+", " ", text).strip()


def extract_number(text):
  cleaned = clean_spaces(text)
  m = re.search(r"(\d+(?:\s\d+)*)", cleaned)
  if m:
    return int(m.group(1).replace(" ", ""))
  return 0


def shorten_frame_article(article):
  m = re.match(r"^([A-Za-z]+\d+)", article.strip())
  return m.group(1) if m else article.strip()


def parse_products(raw_products_str):
  text = clean_spaces(raw_products_str)
  text = re.sub(
      r"^\d+\s+позиц\w+\s+на\s+сумму\s+[\d\s]+руб\.?\s*(?:изменить)?\s*",
      "",
      text,
      flags=re.IGNORECASE,
  ).strip()

  # Разбиваем строку строго по границе цен вида "41 900 руб." или "0 руб."
  chunks = re.split(
      r"((?<!\d)(?:\d{1,3}(?:[\s\xa0]\d{3})+|\d+)\s*руб\.)", text
  )
  items = []

  for i in range(0, len(chunks) - 1, 2):
    desc_part = chunks[i].strip()
    price_part = chunks[i + 1].strip()
    if not desc_part or "позиции на сумму" in desc_part.lower():
      continue

    price_val = extract_number(price_part)
    parts = [p.strip() for p in desc_part.split("/") if p.strip()]
    raw_article = parts[0] if len(parts) > 0 else ""
    name = " / ".join(parts[1:]) if len(parts) > 1 else desc_part

    item_data = {
        "article": raw_article,
        "name": name,
        "price": price_val,
    }

    low_n = name.lower()
    if "оправа" in low_n or "солнцезащитные очки" in low_n or price_val == 0:
      item_data["model_short"] = shorten_frame_article(raw_article)

    items.append(item_data)

  return items


def parse_bitrix_xml(filepath):
  blank_num_regex = get_blank_regex()
  if not os.path.exists(filepath):
    return {"error": f"Файл {filepath} не найден"}

  tree = ET.parse(filepath)
  root = tree.getroot()

  fields = {}
  products = []
  hoya_field_number = None

  for field_el in root.findall(".//Field"):
    name_el = field_el.find("Name")
    val_el = field_el.find("Value")
    if name_el is None or val_el is None:
      continue

    name = clean_spaces(name_el.text)
    raw_val = (val_el.text or "").strip()

    if not raw_val or raw_val.lower() == "не заполнено":
      continue

    if name == "Товары":
      products = parse_products(raw_val)
      continue

    if name == "Сумма и валюта":
      first_line = raw_val.splitlines()[0] if raw_val.splitlines() else raw_val
      fields[name] = extract_number(first_line)
      continue

    name_low = name.lower()
    if "hoya" in name_low or "ilog" in name_low:
      m = re.search(blank_num_regex, raw_val)
      if m:
        hoya_field_number = m.group(1)

    # Сохраняем только полезные для проверки и логов поля сделки
    useful_field_hints = tuple(get_rules_config().get("bitrix_useful_field_hints", []))
    if any(h in name_low for h in useful_field_hints):
      fields[name] = clean_spaces(raw_val)

  pdf_numbers_in_timeline = []
  attached_files = []
  comments = []

  rules = get_rules_config()
  junk_markers = rules.get("bitrix_junk_markers", [])

  for event_el in root.findall(".//Event"):
    text = event_el.text or ""

    for m in re.finditer(
        r"([\wа-яА-ЯёЁ\-\.\(\)\s]+\.(?:pdf|jpg|jpeg|png|webp))",
        text,
        re.IGNORECASE,
    ):
      fname = clean_spaces(m.group(1))
      if len(fname) < 100 and fname not in attached_files:
        attached_files.append(fname)

    for m in re.finditer(blank_num_regex, text):
      num = m.group(1)
      if num not in pdf_numbers_in_timeline:
        pdf_numbers_in_timeline.append(num)
###

    if "Комментарий" in text:
      comm_part = text[text.find("Комментарий") :]
      for marker in junk_markers:
        if marker in comm_part:
          comm_part = comm_part[: comm_part.find(marker)]

      comm_part = re.sub(r"[\|\r\n\t]+", " ", comm_part)
      comm_part = clean_spaces(comm_part)
      if comm_part and comm_part not in comments:
        comments.append(comm_part)

  return {
      "fields": fields,
      "products": products,
      "hoya_order_number_field": hoya_field_number,
      "pdf_numbers_found_in_timeline": pdf_numbers_in_timeline,
      "attached_files": attached_files, ###
      "comments": comments,
  }


def parse_single_val(val_str):
  v = val_str.strip()
  if v == "-" or not v:
    return None
  num_part = re.sub(r"[^\d,+\-.]", "", v).rstrip(".")
  num_part = num_part.replace(",", ".")
  try:
    return float(num_part)
  except ValueError:
    return v


def split_two_lenses(val_str):
  val_str = clean_spaces(val_str)
  words = val_str.split(" ")
  if len(words) >= 2 and len(words) % 2 == 0:
    mid = len(words) // 2
    first_half = " ".join(words[:mid])
    second_half = " ".join(words[mid:])
    if first_half == second_half:
      return {"Right": first_half, "Left": second_half}

  m = re.match(r"^(.+?\[[A-Z0-9]+\])\s+(.+?\[[A-Z0-9]+\])$", val_str)
  if m:
    return {"Right": m.group(1).strip(), "Left": m.group(2).strip()}

  return {"Right": val_str, "Left": val_str}


def parse_pdf_xml(filepath):
  blank_num_regex = get_blank_regex()
  if not os.path.exists(filepath):
    return {"error": f"Файл {filepath} не найден"}

  tree = ET.parse(filepath)
  root = tree.getroot()

  source_file = root.attrib.get("source_file", "")
  file_num_match = re.search(blank_num_regex, source_file)
  pdf_filename_number = file_num_match.group(1) if file_num_match else None

  pages_text = {}
  for page_el in root.findall("Page"):
    p_num = page_el.attrib.get("number", "1")
    pages_text[p_num] = page_el.text or ""

  page1_lines = pages_text.get("1", "").splitlines()
  rl_parameters = {}
  general_fields = {}
  unparsed_page1 = []

  numeric_rl_keys = {
      "Сфера",
      "Цилиндр",
      "Ось",
      "Аддидация",
      "PD",
      "Установочная высота",
      "Минимальная толщина по краю",
      "A",
      "B",
      "Вертексное расстояние",
      "Диаметр",
  }

  text_rl_hints = ("линза", "покрытие", "ф/х", "поляриз", "фильтр")

  page1_flags = {
      "mets_selected": False,
      "contour_processing_selected": False,
      "distance_lenses": False,
      "raw_flags": [],
  }

  val_token = r"(?:-|(?:\+|-)?\d+(?:[.,]\d+)?(?:\s*(?:дпт|мм|°|град|\.))?)"
  pair_regex = re.compile(rf"^({val_token})\s+({val_token})$", re.IGNORECASE)

  for line in page1_lines:
    line = clean_spaces(line)
    if (
        not line
        or line in ("Бланк заказа", "Правая Левая")
        or line.startswith("Бланк заказа Номер заказа")
    ):
      continue

    if ":" in line:
      key, val = [p.strip() for p in line.split(":", 1)]
      if not val:
        continue

      if key in numeric_rl_keys:
        m = pair_regex.match(val)
        if m:
          rl_parameters[key] = {
              "Right": parse_single_val(m.group(1)),
              "Left": parse_single_val(m.group(2)),
          }
        else:
          rl_parameters[key] = {"raw": val}
      elif any(h in key.lower() for h in text_rl_hints) and "окрашивание" != key.lower():
        rl_parameters[key] = split_two_lenses(val)
      else:
        general_fields[key] = val
    else:
      low = line.lower()
      if "mets" in low:
        page1_flags["mets_selected"] = True
        page1_flags["raw_flags"].append(line)
      elif "обработка по контуру" in low:
        page1_flags["contour_processing_selected"] = True
        page1_flags["raw_flags"].append(line)
      elif "линзы для дали" in low:
        page1_flags["distance_lenses"] = True
        page1_flags["raw_flags"].append(line)
      else:
        unparsed_page1.append(line)

  # --- РАЗБОР СТРАНИЦЫ 2 ---
  raw_p2 = pages_text.get("2", "")
  if "Powered by TCPDF" in raw_p2:
    raw_p2 = raw_p2[: raw_p2.find("Powered by TCPDF")]

  dims = re.findall(r"\b(\d+(?:[.,]\d+)?)\s*mm\b", raw_p2, re.IGNORECASE)
  schema_dimensions = {"raw_list": dims}
  if len(dims) >= 7:
    schema_dimensions = {
        "right_lens": {
            "diameter": float(dims[0].replace(",", ".")),
            "width": float(dims[1].replace(",", ".")),
            "height": float(dims[2].replace(",", ".")),
        },
        "left_lens": {
            "diameter": float(dims[3].replace(",", ".")),
            "width": float(dims[4].replace(",", ".")),
            "height": float(dims[5].replace(",", ".")),
        },
        "bridge_dbl": float(dims[6].replace(",", ".")),
    }

  page2_options = {}
  p2_lines = []
  for l in raw_p2.splitlines():
    cl = clean_spaces(l)
    if (
        not cl
        or cl == "Бланк заказа"
        or re.match(r"^\d+(?:[.,]\d+)?\s*mm$", cl, re.I)
    ):
      continue
    p2_lines.append(cl)

  current_key = None
  for line in p2_lines:
    if line.startswith("Выбрана опция"):
      m_opt = re.search(r'"(.*?)"', line)
      page2_options["Дополнительная опция"] = (
          m_opt.group(1) if m_opt else line
      )
      current_key = None
    elif re.match(r"^[А-ЯA-Zа-яa-z\s/\.]+:", line):
      k, v = [p.strip() for p in line.split(":", 1)]
      current_key = k
      page2_options[current_key] = v
    elif current_key:
      if line in ("-", "–"):
        continue
      prev = page2_options[current_key]
      page2_options[current_key] = f"{prev} {line}".strip()

  return {
      "source_file": source_file,
      "pdf_filename_number": pdf_filename_number,
      "general_fields": general_fields,
      "page1_flags": page1_flags,
      "right_left_parameters": rl_parameters,
      "other_page1_notes": unparsed_page1,
      "page2_schema_dimensions": schema_dimensions,
      "page2_options": page2_options,
  }


def main():
  ensure_dirs()
  bitrix_path = DUMPS_DIR / BITRIX_XML
  pdf_path = DUMPS_DIR / PDF_XML
  output_path = DUMPS_DIR / OUTPUT_JSON

  print("Обрабатываю XML-файлы из temp/dumps/...")
  bitrix_data = parse_bitrix_xml(str(bitrix_path))
  pdf_data = parse_pdf_xml(str(pdf_path))

  final_structure = {
      "bitrix": bitrix_data,
      "pdf": pdf_data,
  }

  with open(output_path, "w", encoding="utf-8") as f:
    json.dump(final_structure, f, ensure_ascii=False, indent=2)

  print(f"Готово! Результат сохранён в:\n  {output_path}")


if __name__ == "__main__":
  try:
    main()
  except Exception:
    traceback.print_exc()
