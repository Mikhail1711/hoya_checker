from datetime import datetime
import os
import re
import json
import subprocess
import sys
import traceback
import zipfile
from bitrix_parser import run_bitrix_parser
from config_loader import (
    DUMPS_DIR,
    LOGS_DIR,
    REPORTS_DIR,
    ensure_dirs,
    get_bitrix_settings,
)
from data_structurer import parse_bitrix_xml, parse_pdf_xml
from local_blank_parser import analyze_images_locally
from order_validator import run_all_validations
from pdf_parser import parse_pdf_file, resolve_pdf_path
from tablet_markup_parser import analyze_tablet_images

os.system("")
os.environ.setdefault("ONEDNN_MAX_CPU_ISA", "AVX")
os.environ.setdefault("MKL_ENABLE_INSTRUCTIONS", "AVX")
os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")

RED = "\033[91m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


class TeeLogger:
  """Дублирует весь консольный вывод в файл лога (очищая ANSI-цвета для текстового файла)."""

  def __init__(self, log_path):
    self.terminal = sys.stdout
    self.log_file = open(log_path, "a", encoding="utf-8")
    self.skip_next_newline = False

  def write(self, message):
    clean_msg = ANSI_ESCAPE_RE.sub("", message)
    self.log_file.write(clean_msg)
    self.log_file.flush()

    if message == "\n" and self.skip_next_newline:
      self.skip_next_newline = False
      return

    stripped = clean_msg.lstrip()
    is_tech_detail = (
      stripped.startswith("->")
      or stripped.startswith("[Шаг")
      or re.match(r"^\[\d+/\d+\]", stripped)
      or stripped.startswith("Старт локального")
      or stripped.startswith("Загружено эталонов")
      or stripped.startswith("Результат сохранён")
      or stripped.startswith("Using cache found")
    )
    is_important_prompt = any(
        k in clean_msg
        for k in (
            "ПЕРВЫЙ ЗАПУСК",
            "ТРЕБУЕТСЯ АВТОРИЗАЦИЯ",
            "ОШИБКА",
            "ВНИМАНИЕ",
            "ВЫБРАН ЛУЧШИЙ БЛАНК",
        )
    )
    if is_tech_detail and not is_important_prompt:
      self.skip_next_newline = True
    else:
      self.skip_next_newline = False
      self.terminal.write(message)

  def flush(self):
    self.terminal.flush()
    self.log_file.flush()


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


def create_bug_report_archive(log_path):
  """Собирает лог сессии и рабочие дампы (без исходных фото клиентов) в ZIP-архив."""
  ensure_dirs()
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  zip_path = REPORTS_DIR / f"bug_report_{stamp}.zip"

  with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    if os.path.exists(log_path):
      zf.write(log_path, arcname=os.path.basename(log_path))
    for fname in (
        "pdf_parsed_data.xml",
        "bitrix_full_data.xml",
        "blank_local_data.json",
    ):
      fpath = DUMPS_DIR / fname
      if fpath.exists():
        zf.write(fpath, arcname=f"dumps/{fname}")

  print(f"\n{BOLD}{CYAN}Архив с диагностикой создан:{RESET}\n  {zip_path}")
  print(
      f"{YELLOW}Отправьте этот файл разработчику (на почту или в GitHub Issues)"
      f" с кратким описанием проблемы.{RESET}"
  )

  # Открываем папку с архивом в проводнике Windows или файловом менеджере Linux
  try:
    if sys.platform == "win32":
      subprocess.Popen(["explorer", "/select,", str(zip_path)])
    else:
      subprocess.Popen(["xdg-open", str(REPORTS_DIR)])
  except Exception:
    pass


def check_single_order(b_settings):
  url_template = b_settings["deal_url_template"]
  min_len = b_settings["deal_id_min_len"]
  max_len = b_settings["deal_id_max_len"]

  pdf_xml_path = str(DUMPS_DIR / "pdf_parsed_data.xml")
  bitrix_xml_path = str(DUMPS_DIR / "bitrix_full_data.xml")

  print(
      "\nШаг 1. Перетащите PDF-бланк HOYA в это окно или введите его имя из"
      " «Загрузок»:"
  )
  user_pdf = input("> ").strip()
  if not user_pdf:
    return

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

  print("\nШаг 3. Загружаю карточку и фотографии из Битрикс24 (~30-60 сек)...")
  result_xml = run_bitrix_parser(target_url)
  if not result_xml:
    print(f"{RED}ОШИБКА: Не удалось получить данные из Битрикс24.{RESET}")
    return

  print("\nШаг 4. Анализирую фото бланка и распознаю рукописный текст (~1-2 мин)...")
  blank_data = analyze_images_locally()
  print("   -> Ищу и анализирую скриншоты/фото разметки планшета...", flush=True)
  tablet_data = analyze_tablet_images()

  bitrix_data = parse_bitrix_xml(bitrix_xml_path)
  pdf_data = parse_pdf_xml(pdf_xml_path)
  structured = {"bitrix": bitrix_data, "pdf": pdf_data}
  with open(DUMPS_DIR / "structured_order.json", "w", encoding="utf-8") as f:
    json.dump(structured, f, ensure_ascii=False, indent=2)

  errors, warnings, passed = run_all_validations(structured, blank_data, tablet_data)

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
          for c in ("SPH", "CYL", "AXIS", "ADD", "PD")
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
      color_status = (
          f"{YELLOW}ЗАПОЛНЕНО, но текст не распознан (проверьте по фото){RESET}"
      )
    else:
      color_status = "пусто"
    print(f"  Поле «ЦВЕТ»:    {color_status}")

    print(
        f"  Скидка / Итого: {blank_data.get('discount_ocr') or 0} ₽ /"
        f" {blank_data.get('total_to_pay_ocr') or 'не прочитана'} ₽"
    )
  else:
    print(f"  {YELLOW}Бумажный бланк на фотографиях не найден.{RESET}")

  if tablet_data and tablet_data.get("found"):
    best_t = tablet_data.get("best_markup") or tablet_data["markups"][0]
    tv = best_t.get("values", {})
    print(
        f"\n{BOLD}{CYAN}--- 1.1. ДАННЫЕ С РАЗМЕТКИ ПЛАНШЕТА ({best_t.get('file')}) ---{RESET}"
    )
    print(
        f"  Даль РЦ:  OD={tv.get('far_pd_right') or '—'} | OS={tv.get('far_pd_left') or '—'}   "
        f"Уст. высота: OD={tv.get('far_fh_right') or '—'} | OS={tv.get('far_fh_left') or '—'}"
    )
    print(
        f"  Оправа:   A={tv.get('frame_a') or '—'} | B={tv.get('frame_b') or '—'} | "
        f"Мост={tv.get('frame_dbl') or '—'} | Тип={best_t.get('frame_type') or '—'}"
    )
    print(
        f"  Посадка:  Пантоскоп={tv.get('panto_angle') if tv.get('panto_angle') is not None else '—'}° | "
        f"Вертекс={tv.get('vertex_dist') or '—'} | Угол опр.={tv.get('wrap_angle') if tv.get('wrap_angle') is not None else '—'}°"
    )


  print(f"\n{BOLD}{RED}--- 2. ОШИБКИ И ПРЕДУПРЕЖДЕНИЯ (ТРЕБУЮТ ВНИМАНИЯ) ---{RESET}")
  if not errors and not warnings:
    print(f"  {GREEN}Замечаний нет.{RESET}")
  for err in errors:
    print(f"  {RED}[ОШИБКА] {err}{RESET}")
  for warn in warnings:
    print(f"  {YELLOW}[ВНИМАНИЕ]{RESET} {warn}")

  print(
      f"\n{BOLD}{GREEN}--- 3. УСПЕШНЫЕ ПРОВЕРКИ ({len(passed)} шт.) ---{RESET}"
  )
  for ok in passed:
    print(f"  {GREEN}[OK] {ok}{RESET}")

  print("\n" + "=" * 70)


def run_pipeline():
  ensure_dirs()
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  log_path = str(LOGS_DIR / f"session_{stamp}.log")
  sys.stdout = TeeLogger(log_path)

  b_settings = get_bitrix_settings()
  print(f"{BOLD}{CYAN}=== СИСТЕМА ПРОВЕРКИ ЗАКАЗОВ ОПТИКИ ==={RESET}")

  while True:
    try:
      check_single_order(b_settings)
    except Exception:
      print(f"\n{RED}[СБОЙ ПРИ ПРОВЕРКЕ ЗАКАЗА]:{RESET}")
      traceback.print_exc()

    print(
        f"\n{BOLD}Дальнейшие действия:{RESET}\n"
        "  [Enter] — проверить следующий заказ\n"
        "  [R]     — сообщить об ошибке (сохранить архив с логами)\n"
        "  [Q]     — выйти из программы"
    )
    choice = input("> ").strip().lower()
    if choice in ("q", "й", "exit", "quit"):
      break
    elif choice in ("r", "к", "report"):
      create_bug_report_archive(log_path)
      again = input("\nНажмите Enter для проверки следующего заказа или Q для выхода: ").strip().lower()
      if again in ("q", "й", "exit", "quit"):
        break


if __name__ == "__main__":
  try:
    run_pipeline()
  except Exception:
    traceback.print_exc()
