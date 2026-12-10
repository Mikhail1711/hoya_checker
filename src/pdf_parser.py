import datetime
import os
import traceback
import xml.etree.ElementTree as ET
from config_loader import DUMPS_DIR, ensure_dirs
from pypdf import PdfReader

OUTPUT_FILENAME = "pdf_parsed_data.xml"


def get_downloads_dir():
  return os.path.join(os.path.expanduser("~"), "Downloads")


def resolve_pdf_path(user_input):
  """Определяет полный путь к файлу по вводу пользователя (имя из Загрузок или полный путь)."""
  cleaned = user_input.strip().strip('"').strip("'")
  if not cleaned:
    return None

  if not cleaned.lower().endswith(".pdf"):
    cleaned += ".pdf"

  if os.path.dirname(cleaned) or ":" in cleaned:
    return os.path.abspath(cleaned)
  return os.path.join(get_downloads_dir(), cleaned)


def parse_pdf_file(target_pdf, output_path=None):
  """Читает PDF и сохраняет его содержимое в XML."""
  ensure_dirs()
  if output_path is None:
    output_path = str(DUMPS_DIR / OUTPUT_FILENAME)

  reader = PdfReader(target_pdf)
  pages_data = []

  for i, page in enumerate(reader.pages, start=1):
    raw_text = page.extract_text() or ""
    clean_lines = [
        line.strip() for line in raw_text.splitlines() if line.strip()
    ]
    pages_data.append((i, "\n".join(clean_lines)))

  save_pdf_to_xml(target_pdf, pages_data, output_path)
  return output_path, len(pages_data)


def save_pdf_to_xml(filepath, pages_data, output_path):
  root = ET.Element("PdfDocumentData")
  root.set("source_file", os.path.basename(filepath))
  root.set("full_path", str(filepath))

  mtime = os.path.getmtime(filepath)
  root.set(
      "modified_date",
      datetime.datetime.fromtimestamp(mtime).strftime("%d.%m.%Y %H:%M"),
  )
  root.set("total_pages", str(len(pages_data)))

  for page_num, text in pages_data:
    page_el = ET.SubElement(root, "Page", number=str(page_num))
    page_el.text = text

  tree = ET.ElementTree(root)
  ET.indent(tree, space="  ", level=0)
  tree.write(str(output_path), encoding="utf-8", xml_declaration=True)


def run_pdf_parser():
  print(
      "Введи имя PDF-файла из папки «Загрузки» (например: blank или blank.pdf)"
  )
  print("ИЛИ укажи полный путь (можно просто перетащить файл мышкой в это окно):")
  user_input = input("> ").strip()

  target_pdf = resolve_pdf_path(user_input)
  if not target_pdf or not os.path.isfile(target_pdf):
    print(f"\nОШИБКА: Файл не найден по пути:\n  {target_pdf}")
    return

  print(f"\nЧитаю файл: {target_pdf}...")
  out_path, total_pages = parse_pdf_file(target_pdf)
  print(f"Готово! Обработано страниц: {total_pages}.")
  print(f"Результат сохранён в файл:\n  {out_path}")


if __name__ == "__main__":
  try:
    run_pdf_parser()
  except Exception:
    print("\n[КРИТИЧЕСКАЯ ОШИБКА]:")
    traceback.print_exc()
  input("\nРабота завершена. Нажми Enter, чтобы закрыть окно...")
