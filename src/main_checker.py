import os
import re
import traceback
from bitrix_parser import run_bitrix_parser
from config_loader import DUMPS_DIR, ensure_dirs, get_bitrix_settings
from data_structurer import parse_bitrix_xml, parse_pdf_xml
from local_blank_parser import analyze_images_locally
from order_validator import run_all_validations
from pdf_parser import parse_pdf_file, resolve_pdf_path

os.system("")

RED = "\033[91m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"


def extract_deal_id_from_pdf(pdf_xml_path, min_len=6, max_len=8):
  """Достаёт Справочный номер сделки из уже распарсенного PDF XML."""
  pdf_data = parse_pdf_xml(pdf_xml_path)
  ref_num = pdf_data.get("general_fields", {}).get("Справочный номер", "")
  m = re.search(rf"\b(\d{{{min_len},{max_len}}})\b", str(ref_num))
  return m.group(1) if m else None


def build_deal_url(deal_id, template):
  if "{deal_id}" in template:
    return template.format(deal_id=deal_id)
  return f"{template.rstrip('/')}/{deal_id}/"


def run_pipeline():
  ensure_dirs()
  b_settings = get_bitrix_settings()
  url_template = b_settings["deal_url_template"]
  min_len = b_settings["deal_id_min_len"]
  max_len = b_settings["deal_id_max_len"]

  pdf_xml_path = str(DUMPS_DIR / "pdf_parsed_data.xml")
  bitrix_xml_path = str(DUMPS_DIR / "bitrix_full_data.xml")

  print(f"{BOLD}{CYAN}=== СИСТЕМА ПРОВЕРКИ ЗАКАЗОВ ОПТИКИ ==={RESET}\n")

  print(
      "Шаг 1. Перетащите PDF-бланк HOYA в это окно или введите его имя из"
      " «Загрузок»:"
  )
  user_pdf = input("> ").strip()
  target_pdf = resolve_pdf_path(user_pdf)

  if not target_pdf or not os.path.isfile(target_pdf):
    print(f"{RED}ОШИБКА: PDF-файл не найден ({target_pdf}).{RESET}")
    return

  parse_pdf_file(target_pdf, pdf_xml_path)

  found_deal_id = extract_deal_id_from_pdf(pdf_xml_path, min_len, max_len)
  if found_deal_id:
    default_url = build_deal_url(found_deal_id, url_template)
    print(
        f"\nШаг 2. В PDF найден справочный номер сделки:"
        f" {BOLD}{found_deal_id}{RESET}"
    )
    user_deal = input(
        "Нажмите Enter для продолжения или введите другой номер / ссылку: "
    ).strip()
  else:
    default_url = ""
    print(
        f"\n{YELLOW}Шаг 2. Не удалось автоматически найти номер сделки в"
        f" PDF.{RESET}"
    )
    user_deal = input(
        f"Введите номер сделки ({min_len}-{max_len} цифр) или полную ссылку: "
    ).strip()

  if not user_deal:
    target_url = default_url
  elif user_deal.isdigit():
    target_url = build_deal_url(user_deal, url_template)
  else:
    target_url = user_deal

  if not target_url:
    print(f"{RED}ОШИБКА: Не указана ссылка на сделку.{RESET}")
    return

  print("\nШаг 3. Загружаю карточку и фотографии из Битрикс24...")
  result_xml = run_bitrix_parser(target_url)
  if not result_xml:
    print(f"{RED}ОШИБКА: Не удалось получить данные из Битрикс24.{RESET}")
    return
  print("\nШаг 4. Анализирую фотографии бумажного бланка...")
  blank_data = analyze_images_locally()

  bitrix_data = parse_bitrix_xml(bitrix_xml_path)
  pdf_data = parse_pdf_xml(pdf_xml_path)
  structured = {"bitrix": bitrix_data, "pdf": pdf_data}

  errors, warnings, passed = run_all_validations(structured, blank_data)

  # =========================================================================
  # ВЫВОД ОТЧЁТА ПО ПРИОРИТЕТАМ
  # =========================================================================
  print("\n" + "=" * 70)

  if errors:
    print(
        f"{BOLD}{RED}  [!] СТАТУС: ОБНАРУЖЕНЫ ОШИБКИ / РАСХОЖДЕНИЯ"
        f" ({len(errors)} шт.){RESET}"
    )
  elif warnings:
    print(
        f"{BOLD}{YELLOW}  [?] СТАТУС: ЗАКАЗ В ЦЕЛОМ ВЕРНЫЙ, НО ЕСТЬ"
        f" ПРЕДУПРЕЖДЕНИЯ ({len(warnings)} шт.){RESET}"
    )
  else:
    print(
        f"{BOLD}{GREEN}  [OK] СТАТУС: ЗАКАЗ ПОЛНОСТЬЮ ПРОВЕРЕН — ОШИБОК НЕТ!{RESET}"
    )
  print("=" * 70)

  print(f"\n{BOLD}{CYAN}--- 1. ДАННЫЕ С ФОТО БУМАЖНОГО БЛАНКА ---{RESET}")
  if blank_data and blank_data.get("is_order_blank"):
    print(f"  Файл фото:      {blank_data.get('analyzed_file')}")

    rx_t = blank_data.get("rx_table", {})
    for eye, label in [("Right", "Рецепт OD (Прав)"), ("Left", "Рецепт OS (Лев)")]:
      row = rx_t.get(eye, {})
      parts = [
          f"{c}:{row.get(c, {}).get('raw', '—')}"
          for c in ("SPH", "CYL", "AXIS", "ADD", "PD", "SH")
      ]
      print(f"  {label}: {' | '.join(parts)}")

    print(
        f"  Оправа (рукоп.): {blank_data.get('frame_name_ocr') or 'не прочитана'} |"
        f" Цена: {blank_data.get('frame_price_ocr') or '—'} ₽"
    )

    lenses = blank_data.get("selected_lenses", [])
    if lenses:
      for l in lenses:
        print(
            f"  Линзы (чекбокс): {BOLD}{l.get('category')} | {l.get('tier')} |"
            f" индекс {l.get('index')} | {l.get('price_ocr')} ₽{RESET}"
        )
    else:
      print(f"  Линзы (чекбокс): {YELLOW}не распознаны / не отмечены{RESET}")

    opts = blank_data.get("selected_options", [])
    if opts:
      opts_str = ", ".join([o.get("option", "") for o in opts])
      print(f"  Опции/покрытия: {opts_str}")
    else:
      print("  Опции/покрытия: не отмечены")

    if blank_data.get("color_value_ocr"):
      color_status = blank_data.get("color_value_ocr")
    elif blank_data.get("color_line_filled"):
      color_status = f"{YELLOW}ЗАПОЛНЕНО, но текст не распознан (проверьте по фото){RESET}"
    else:
      color_status = "пусто"
    print(f"  Поле «ЦВЕТ»:    {color_status}")

    print(
        f"  Скидка / Итого: {blank_data.get('discount_ocr') or 0} ₽ /"
        f" {blank_data.get('total_to_pay_ocr') or 'не прочитана'} ₽"
    )
  else:
    print(f"  {YELLOW}Бумажный бланк на фотографиях не найден.{RESET}")

  print(f"\n{BOLD}{RED}--- 2. ОШИБКИ И ПРЕДУПРЕЖДЕНИЯ (ТРЕБУЮТ ВНИМАНИЯ) ---{RESET}")
  if not errors and not warnings:
    print(f"  {GREEN}Замечаний нет.{RESET}")
  for err in errors:
    print(f"  {RED}[ОШИБКА] {err}{RESET}")
  for warn in warnings:
    print(f"  {YELLOW}[ВНИМАНИЕ]{RESET} {warn}")

  print(f"\n{BOLD}{GREEN}--- 3. УСПЕШНЫЕ ПРОВЕРКИ ---{RESET}")
  for ok in passed:
    print(f"  {GREEN}[OK] {ok}{RESET}")

  print("\n" + "=" * 70)


if __name__ == "__main__":
  try:
    run_pipeline()
  except Exception:
    traceback.print_exc()
