from blank_geometry_scanner import find_best_blank_candidate, is_similar 
from config_loader import DUMPS_DIR
from handwriting_ocr import extract_handwritten_zones, fix_ocr_number
import json
import os
import re
import traceback

OUTPUT_JSON = "blank_local_data.json"


def analyze_images_locally():
  out_path = str(DUMPS_DIR / OUTPUT_JSON)
  scan_res = find_best_blank_candidate()

  if "error" in scan_res:
    return {"is_order_blank": False, "error": scan_res["error"]}

  best = scan_res["best"]

  # 1. Распознаём рукописные поля ТОЛЬКО для одного победителя через PARSeq
  handwritten = {}
  tmp_aligned = best.get("tmp_aligned_path")
  try:
    if best.get("geometrically_valid") and tmp_aligned:
      clean_pref = os.path.splitext(best["fname"])[0]
      handwritten = extract_handwritten_zones(
          tmp_aligned,
          best["w_img"],
          best["h_img"],
          photo_prefix=clean_pref,
      )
  finally:
    if tmp_aligned and os.path.exists(tmp_aligned):
      os.remove(tmp_aligned)

  lines_with_x = best["lines_with_x"]
  full_lines = [l["text"] for l in lines_with_x]

  # 2. Собираем отмеченные чекбоксы (линзы и опции)
  selected_lenses = best.get("tpl_lenses", []) if best.get("geometrically_valid") else []
  selected_options = best.get("tpl_opts", []) if best.get("geometrically_valid") else []

  # 3. Резервный поиск итоговой суммы, скидки и цвета по строкам печатного OCR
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
      "analyzed_file_size_kb": best.get("file_size_kb"),
      "quality_score": best["score"],
      "selected_lenses": selected_lenses,
      "selected_options": selected_options,
      "discount_ocr": (
          handwritten.get("discount_box_ocr")
          if handwritten.get("discount_box_ocr") is not None
          else discount_val
      ),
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
