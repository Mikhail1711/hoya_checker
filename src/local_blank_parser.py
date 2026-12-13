from blank_geometry_scanner import (
    find_best_blank_candidate,
    find_lens_headers,
    is_similar,
    resolve_small_option_label,
)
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
  valid_small_hints = scan_res["valid_small_hints"]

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

  ocr_words = best["ocr_words"]
  w_img = best["w_img"]
  h_img = best["h_img"]
  checked_boxes = best["checked_boxes"]
  lines_with_x = best["lines_with_x"]
  full_lines = [l["text"] for l in lines_with_x]

  # 2. Собираем отмеченные чекбоксы (линзы и опции)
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
