from difflib import SequenceMatcher
import re
from config_loader import get_rules_config


def _detect_package_from_text(text, package_mapping):
  t_low = f" {str(text).lower()} "
  for item in package_mapping:
    kws = item.get("bitrix_keywords", []) + item.get("pdf_keywords", [])
    if any(kw.lower() in t_low for kw in kws):
      return item
  return None


def _norm_code(s):
  """Нормализует артикул/текст для сравнения (убирает пробелы, скобки, приравнивает 0 и O)."""
  if not s:
    return ""
  s = re.sub(r"[^a-zA-Zа-яА-Я0-9]", "", str(s)).upper()
  return s.replace("0", "O").replace("О", "O")


def _get_pdf_sign(val):
  if isinstance(val, (int, float)):
    if val > 0:
      return "+"
    if val < 0:
      return "-"
  return None


def _nums_close(v1, v2, tol=0.05):
  if not isinstance(v1, (int, float)) or not isinstance(v2, (int, float)):
    return False
  return abs(float(v1) - float(v2)) <= tol


def _find_dict_val_by_aliases(data_dict, aliases, default=None):
  """Ищет значение в словаре по списку подстрок-алиасов (без учёта регистра)."""
  if not isinstance(data_dict, dict):
    return default
  for k, v in data_dict.items():
    k_low = str(k).lower()
    if any(alias.lower() in k_low for alias in aliases):
      return v
  return default


def _detect_category_from_text(text, lens_mapping):
  t_low = f" {str(text).lower()} "
  for item in lens_mapping:
    kws = item.get("bitrix_keywords", []) + item.get("pdf_keywords", [])
    if any(kw.lower() in t_low for kw in kws):
      return item
  return None


def run_all_validations(structured_data, blank_data, tablet_data=None):
  """Выполняет все бизнес-проверки по приоритету источников:
  1) Битрикс24 (товары и поля) ↔ PDF HOYA
  2) Надёжные поля фото бланка (чекбоксы, ЦВЕТ, итоговая сумма)
  3) Рукописные поля фото бланка (рецепт, название и цена оправы).
  """
  critical_errors = []
  warnings = []
  passed_checks = []

  rules = get_rules_config()
  b_aliases = rules.get("bitrix_field_aliases", {})
  p_aliases = rules.get("pdf_rl_aliases", {})
  pricing = rules.get("pricing", {})
  lens_mapping = rules.get("lens_mapping", [])

  rimless_price = pricing.get("frame_rimless_price", 19200)
  acetat_addon = pricing.get("frame_acetat_addon", 2000)
  acetat_full_price = rimless_price + acetat_addon
  idx174_prog_addon = pricing.get("index_174_progressive_addon", 18000)
  idx174_other_addon = pricing.get("index_174_other_addon", 9000)

  bitrix = structured_data.get("bitrix", {})
  pdf = structured_data.get("pdf", {})
  b_fields = bitrix.get("fields", {})
  b_products = bitrix.get("products", [])
  p_gen = pdf.get("general_fields", {})
  p_rl = pdf.get("right_left_parameters", {})
  p_flags = pdf.get("page1_flags", {})
  p_dims = pdf.get("page2_schema_dimensions", {})
  p_opts = pdf.get("page2_options", {})

  # =========================================================================
  # БЛОК 1. ИДЕНТИФИКАТОРЫ И ФАЙЛЫ ЗАКАЗА
  # =========================================================================
  b_hoya_num = bitrix.get("hoya_order_number_field") or _find_dict_val_by_aliases(
      b_fields, b_aliases.get("hoya_order_num", ["hoya", "ilog"])
  )
  p_hoya_num = pdf.get("pdf_filename_number") or p_gen.get("Номер заказа")
  timeline_nums = set(bitrix.get("pdf_numbers_found_in_timeline", []))

  if len(timeline_nums) > 1:
    critical_errors.append(
        "В ленте Битрикс24 найдено несколько РАЗНЫХ PDF-файлов с номерами:"
        f" {', '.join(sorted(timeline_nums))}."
    )
  else:
    passed_checks.append(
        "Дубликатов PDF с разными номерами в ленте Битрикс24 не обнаружено."
    )

  if b_hoya_num and p_hoya_num:
    if str(b_hoya_num).strip() == str(p_hoya_num).strip():
      passed_checks.append(
          f"Номер заказа HOYA совпадает в Битрикс24 и PDF ({p_hoya_num})."
      )
    else:
      critical_errors.append(
          f"Несовпадение номера заказа HOYA: в Битрикс24 указан {b_hoya_num}, а"
          f" в PDF — {p_hoya_num}."
      )
  elif not b_hoya_num and not p_hoya_num:
    passed_checks.append(
        "Заказ ещё не размещён (номер HOYA отсутствует в PDF и Битрикс24)."
    )
  elif b_hoya_num and not p_hoya_num:
    warnings.append(
        f"В PDF нет номера заказа (черновик), но в Битрикс24 уже указан номер"
        f" {b_hoya_num} (проверьте, не от старого ли это заказа)."
    )
  else:
    passed_checks.append(
        f"Номер заказа HOYA указан в PDF ({p_hoya_num}); в Битрикс поле не"
        " заполнено."
    )

  # =========================================================================
  # БЛОК 2. ОБЯЗАТЕЛЬНЫЕ ПРОИЗВОДСТВЕННЫЕ ОПЦИИ В PDF
  # =========================================================================
  if p_flags.get("mets_selected"):
    passed_checks.append("В PDF выбрана обязательная опция METS.")
  else:
    critical_errors.append("В PDF НЕ выбрана обязательная опция METS!")

  if p_flags.get("contour_processing_selected"):
    passed_checks.append(
        "В PDF выбрана обязательная опция «Обработка по контуру»."
    )
  else:
    critical_errors.append(
        "В PDF НЕ выбрана обязательная опция «Обработка по контуру»!"
    )

  if "полировка" in str(p_opts).lower():
    passed_checks.append("На 2-й странице PDF выбрана опция «Полировка».")
  else:
    critical_errors.append("В PDF отсутствует обязательная опция «Полировка»!")

  # =========================================================================
  # БЛОК 3. РЕЦЕПТУРНЫЕ ПАРАМЕТРЫ И СИММЕТРИЯ В PDF
  # =========================================================================
  add_rl = _find_dict_val_by_aliases(
      p_rl, p_aliases.get("addition", ["аддидация"]), {}
  )
  if add_rl.get("Right") == add_rl.get("Left"):
    passed_checks.append(
        f"Аддидация одинакова для обоих глаз ({add_rl.get('Right') or 'нет'})."
    )
  else:
    critical_errors.append(
        f"Разная аддидация в PDF: Правый={add_rl.get('Right')},"
        f" Левый={add_rl.get('Left')}!"
    )

  for param_label, alias_key in [
      ("PD", "pd"),
      ("Установочная высота", "fitting_height"),
  ]:
    pair = _find_dict_val_by_aliases(
        p_rl, p_aliases.get(alias_key, [param_label.lower()]), {}
    )
    r_val = pair.get("Right")
    l_val = pair.get("Left")
    if isinstance(r_val, (int, float)) and isinstance(l_val, (int, float)):
      diff = abs(r_val - l_val)
      if diff > 3.0:
        critical_errors.append(
            f"Сильная асимметрия «{param_label}»: разница {diff:.1f} мм"
            f" (R={r_val}, L={l_val})."
        )
      elif diff > 0:
        passed_checks.append(
            f"Разница «{param_label}» в пределах нормы ({diff:.1f} мм:"
            f" R={r_val}, L={l_val})."
        )
      else:
        passed_checks.append(
            f"«{param_label}» симметрично для обоих глаз ({r_val} мм)."
        )

  # =========================================================================
  # БЛОК 4. ОПРАВА, НАРЕЗАНИЕ КАНАВКИ И ТОЛЩИНА ПО КРАЮ (БИТРИКС ↔ PDF)
  # =========================================================================
  def _is_frame_product(item):
    n_low = item.get("name", "").lower()
    return (
        "оправа" in n_low
        or "солнцезащитные очки" in n_low
        or item.get("price") == 0
    )

  frame_item = next((item for item in b_products if _is_frame_product(item)), None)

  edge_rl = _find_dict_val_by_aliases(
      p_rl, p_aliases.get("edge_thickness", ["минимальная толщина по краю"]), {}
  )
  edge_r = edge_rl.get("Right")
  edge_l = edge_rl.get("Left")
  groove_str = f"{p_opts} {p_gen.get('Тип оправы', '')}".lower()
  has_groove = "нарезание канавки" in groove_str or "леска" in groove_str

  if frame_item:
    f_price = frame_item.get("price", 0)
    f_model_b = frame_item.get("model_short", "")
    p_model = p_gen.get("Модель", "")

    if f_model_b and p_model:
      fm_low = f_model_b.lower().strip()
      pm_low = p_model.lower().strip()
      if fm_low == pm_low or fm_low in pm_low or pm_low in fm_low:
        passed_checks.append(
            f"Модель оправы совпадает в Битрикс и PDF ({f_model_b} / {p_model})."
        )
      else:
        critical_errors.append(
            f"Несовпадение модели оправы: в Битрикс {f_model_b}, в PDF"
            f" {p_model}."
        )

    # Оправа без ацетатного канта (19 200 ₽) -> обязательна леска/канавка + край >= 2.2 мм
    if f_price == rimless_price:
      if not has_groove:
        critical_errors.append(
            f"Оправа за {rimless_price} ₽ (без канта), но в PDF не выбрано"
            " «Нарезание канавки»!"
        )
      else:
        passed_checks.append(
            f"Для оправы {rimless_price} ₽ (без канта) корректно выбрано"
            " нарезание канавки."
        )

      for side, val in [("Правая", edge_r), ("Левая", edge_l)]:
        if val is None:
          critical_errors.append(
              f"Оправа {rimless_price} ₽ требует мин. толщину по краю >= 2.2 мм,"
              f" но для ({side}) она не задана!"
          )
        elif val < 2.2:
          critical_errors.append(
              f"ОПАСНОСТЬ СКОЛА: мин. толщина по краю ({side}) = {val} мм"
              " (меньше 2.2 мм)!"
          )
        elif val > 3.0:
          critical_errors.append(
              f"Слишком большая мин. толщина по краю ({side}) = {val} мм"
              " (больше 3.0 мм)!"
          )
        elif val > 2.2:
          warnings.append(
              f"Мин. толщина по краю ({side}) увеличена до {val} мм (проверьте,"
              " для симметрии ли это)."
          )
        else:
          passed_checks.append(
              f"Мин. толщина по краю ({side}) строго в норме: {val} мм."
          )

    # Оправа с кантом (21 200 ₽) или по сертификату (2 000 ₽) -> в фацет, без канавки
    elif f_price >= acetat_full_price:
      if has_groove:
        critical_errors.append(
            f"Оправа за {f_price} ₽ (с кантом, в фацет), но ошибочно выбрано"
            " «Нарезание канавки»!"
        )
      if edge_r is not None or edge_l is not None:
        warnings.append(
            f"Для оправы в фацет ({f_price} ₽) задана мин. толщина по краю"
            f" (R={edge_r}, L={edge_l}) — обычно не требуется."
        )
      else:
        passed_checks.append(
            f"Для оправы в фацет ({f_price} ₽) канавка и толщина края не"
            " заданы — корректно."
        )

    # Любая нестандартно низкая цена (0 < f_price < 19200) -> оплата сертификатом
    elif 0 < f_price < rimless_price:
      passed_checks.append(
          f"Нестандартная цена оправы в Битрикс ({f_price} ₽) — учтена"
          " частичная/полная оплата сертификатом."
      )

  # =========================================================================
  # БЛОК 5. НАЗНАЧЕНИЕ ОЧКОВ, ВЫСОТА ПОСАДКИ И ПАНТОСКОПИЧЕСКИЙ УГОЛ
  # =========================================================================
  glasses_type_raw = _find_dict_val_by_aliases(
      b_fields, b_aliases.get("glasses_type", ["тип очков"]), ""
  )
  glasses_type = str(glasses_type_raw).lower()

  lens_rl = _find_dict_val_by_aliases(
      p_rl, p_aliases.get("lens", ["линза"]), {}
  )
  lens_r_name = str(lens_rl.get("Right", "")).lower()
  lens_l_name = str(lens_rl.get("Left", "")).lower()
  both_lenses_str = f"{lens_r_name} {lens_l_name}"

  panto_angle = (
      str(p_gen.get("Пантоскопический угол", "")).replace(",", ".").strip()
  )
  fh_rl = _find_dict_val_by_aliases(
      p_rl, p_aliases.get("fitting_height", ["установочная высота"]), {}
  )
  h_r = fh_rl.get("Right")
  h_l = fh_rl.get("Left")

  b_dim_rl = _find_dict_val_by_aliases(
      p_rl, p_aliases.get("frame_height_b", ["b"]), {}
  )
  frame_height = p_dims.get("right_lens", {}).get("height") or b_dim_rl.get(
      "Right"
  )

  # 5.1. Детские (Myosmart)
  if "детск" in glasses_type:
    if "myosmart" in both_lenses_str:
      passed_checks.append(
          "Для детских очков в PDF корректно выбраны линзы Myosmart."
      )
    else:
      critical_errors.append(
          "В Битрикс указаны «Детские» очки, но в PDF линзы НЕ Myosmart!"
      )

  # 5.2. Для близи: пантоскопический угол = 0 или пусто, высота = половина оправы (+/- 1 мм)
  if "близи" in glasses_type:
    if panto_angle in ("", "0", "0.0", "-"):
      passed_checks.append(
          "Для очков «Для близи» пантоскопический угол равен 0 / не задан."
      )
    else:
      critical_errors.append(
          f"Для очков «Для близи» пантоскопический угол должен быть 0 (сейчас:"
          f" {panto_angle})."
      )

    if isinstance(frame_height, (int, float)) and isinstance(
        h_r, (int, float)
    ):
      half_h = frame_height / 2.0
      if abs(h_r - half_h) <= 1.0 and (
          not isinstance(h_l, (int, float)) or abs(h_l - half_h) <= 1.0
      ):
        passed_checks.append(
            f"Для близи установочная высота ({h_r} мм) равна половине высоты"
            f" оправы ({frame_height} мм ± 1 мм)."
        )
      else:
        critical_errors.append(
            f"Для близи установочная высота (R={h_r}, L={h_l}) не попадает в"
            f" середину оправы ({half_h:.1f} ± 1 мм)!"
        )

  # 5.3. Не для близи (для дали и др.): если высота по центру высоты оправы (+/- 1 мм)
  elif (
      glasses_type
      and isinstance(frame_height, (int, float))
      and isinstance(h_r, (int, float))
  ):
    half_h = frame_height / 2.0
    if abs(h_r - half_h) <= 1.0:
      msg = (
          f"Установочная высота ({h_r} мм) попала ровно в центр высоты оправы"
          f" ({half_h:.1f} ± 1 мм) для очков «{glasses_type_raw}»."
      )
      if frame_height > 40.0:
        critical_errors.append(
            msg + f" Высота оправы > 40 мм ({frame_height} мм) — ошибка разметки!"
        )
      else:
        warnings.append(msg)

  # 5.4. Прогрессивные линзы: сверху должно оставаться >= 10-12 мм для зоны дали
  prog_cat = next(
      (c for c in lens_mapping if c.get("category_key") == "progressive"), {}
  )
  prog_kws = prog_cat.get(
      "pdf_keywords",
      ["hoyalux", "hoyolux", "id ", "mystyle", "balansis", "lifestyle", "progress"],
  )
  is_progressive_pdf = any(k in both_lenses_str for k in prog_kws)

  if (
      is_progressive_pdf
      and isinstance(frame_height, (int, float))
      and isinstance(h_r, (int, float))
  ):
    top_margin = frame_height - h_r
    if top_margin < 10.0:
      critical_errors.append(
          f"Прогрессивные линзы: сверху остаётся всего {top_margin:.1f} мм"
          f" (нужно минимум 10–12 мм для зоны дали)!"
      )
    elif top_margin < 12.0:
      warnings.append(
          f"Прогрессивные линзы: запас сверху {top_margin:.1f} мм (желательно"
          " не менее 12 мм)."
      )
    else:
      passed_checks.append(
          f"Прогрессивные линзы: запас сверху достаточный ({top_margin:.1f} мм)."
      )

  # =========================================================================
  # БЛОК 6. СОСТАВ ЗАКАЗА В БИТРИКС24 И СООТВЕТСТВИЕ ТОВАРОВ PDF
  # =========================================================================
  order_kind = str(p_gen.get("Вид заказа", "")).lower()
  lens_items = [
      p
      for p in b_products
      if not _is_frame_product(p) and p.get("price", 0) > 0
  ]

  if "удалить линзу" in order_kind:
    warnings.append(
        f"В PDF указан особый вид заказа: «{p_gen.get('Вид заказа')}» (проверьте"
        " одиночную линзу)."
    )
  elif len(lens_items) not in (0, 2):
    warnings.append(
        f"В Битрикс количество позиций линз не равно 2 (найдено:"
        f" {len(lens_items)}) при виде заказа «{p_gen.get('Вид заказа') or 'Нормальный'}»."
    )

  bitrix_lenses_text = " ".join([p.get("name", "") for p in lens_items])
  if lens_items and both_lenses_str.strip():
    b_cat = _detect_category_from_text(bitrix_lenses_text, lens_mapping)
    p_cat = _detect_category_from_text(both_lenses_str, lens_mapping)
    if b_cat and p_cat:
      if b_cat["category_key"] == p_cat["category_key"]:
        passed_checks.append(
            f"Тип линз совпадает в Битрикс24 и PDF ({p_cat['paper_name']})."
        )
      else:
        critical_errors.append(
            f"Несовпадение типа линз: в Битрикс24 «{b_cat['paper_name']}», а в"
            f" PDF — «{p_cat['paper_name']}»!"
        )

  b_idx_m = re.search(r"\b(1[.,]74|1[.,]67|1[.,]60?)\b", bitrix_lenses_text)
  p_idx_m = re.search(r"\b(1[.,]74|1[.,]67|1[.,]60?)\b", both_lenses_str)
  if b_idx_m and p_idx_m:
    b_idx = b_idx_m.group(1).replace(",", ".").replace("1.60", "1.6")
    p_idx = p_idx_m.group(1).replace(",", ".").replace("1.60", "1.6")
    if b_idx == p_idx:
      passed_checks.append(
          f"Индекс линзы совпадает в Битрикс24 и PDF ({p_idx})."
      )
    else:
      critical_errors.append(
          f"Несовпадение индекса линзы: в Битрикс24 указан {b_idx}, а в PDF"
          f" — {p_idx}!"
      )
  # =========================================================================
  # БЛОК 7. СВЕРКА С ФОТО БУМАЖНОГО БЛАНКА (ФОТО ↔ PDF ↔ БИТРИКС)
  # =========================================================================
  if not blank_data or not blank_data.get("is_order_blank"):
    warnings.append(
        "Бумажный бланк заказа среди фотографий в Битрикс не распознан."
    )
  else:
    # 7.1. Надёжные поля фото: чекбокс линзы (категория, пакет, индекс) и цена конструктор
    b_fname = str(blank_data.get("analyzed_file") or "")
    b_fsize = blank_data.get("analyzed_file_size_kb")
    if b_fname.lower().endswith(".webp") or (isinstance(b_fsize, (int, float)) and b_fsize < 150):
      size_str = f"{b_fsize} КБ" if b_fsize else "малый размер"
      warnings.append(
          f"Фото бумажного бланка ({b_fname}, {size_str}) сильно сжато — качество распознавания может быть снижено."
      )

    b_lenses = blank_data.get("selected_lenses", [])
    b_opts = blank_data.get("selected_options", [])
    opts_price_sum = sum(
        (o.get("price") or o.get("price_ocr"))
        for o in b_opts
        if isinstance((o.get("price") or o.get("price_ocr")), int)
    )

    if b_lenses:
      paper_lens = b_lenses[0]
      paper_cat = paper_lens.get("category", "")
      paper_idx = paper_lens.get("index")
      paper_lens_price = paper_lens.get("price") or paper_lens.get("price_ocr")

      if paper_idx:
        if paper_idx in both_lenses_str.replace("1.60", "1.6"):
          passed_checks.append(
              f"Индекс линзы ({paper_idx}) совпадает на бумажном бланке и в PDF."
          )
        else:
          critical_errors.append(
              f"Расхождение индекса линзы: на бумажном бланке отмечен"
              f" {paper_idx}, а в PDF — «{lens_rl.get('Right')}»!"
          )

      if paper_cat and paper_cat != "Не определено":
        p_cat = _detect_category_from_text(both_lenses_str, lens_mapping)
        if p_cat and p_cat.get("paper_name") == paper_cat:
          passed_checks.append(
              f"Категория линз на фото бланка («{paper_cat}») совпадает с PDF."
          )
        elif p_cat:
          critical_errors.append(
              f"На фото бланка отмечены «{paper_cat}», а в PDF заказаны"
              f" «{p_cat.get('paper_name')}»!"
          )

      bitrix_lenses_sum = sum(p.get("price", 0) for p in lens_items)
      if paper_lens_price and bitrix_lenses_sum > 0:
        idx_addon = 0
        if paper_idx == "1.74":
          idx_addon = (
              idx174_prog_addon
              if "прогрессив" in paper_cat.lower()
              else idx174_other_addon
          )

        expected_base = paper_lens_price + opts_price_sum
        expected_with_idx = expected_base + idx_addon
        if "удалить линзу" in order_kind:
          expected_base //= 2
          expected_with_idx //= 2

        if bitrix_lenses_sum in (
            paper_lens_price,
            expected_base,
            expected_with_idx,
        ):
          passed_checks.append(
              f"Стоимость пары линз с опциями сходится: на бланке"
              f" {paper_lens_price} + опции {opts_price_sum} ₽, в Битрикс"
              f" {bitrix_lenses_sum} ₽."
          )
        else:
          warnings.append(
              f"Цена линз на бланке ({paper_lens_price} + опции"
              f" {opts_price_sum} = {expected_base} ₽) отличается от суммы линз"
              f" в Битрикс ({bitrix_lenses_sum} ₽)."
          )

    # 7.2. Поле ЦВЕТ и покрытия / фотохром
    color_filled = blank_data.get("color_line_filled", False)
    color_ocr = blank_data.get("color_value_ocr") or ""
    pdf_filter_dict = _find_dict_val_by_aliases(
        p_rl, p_aliases.get("filter_color", ["ф/х", "поляриз", "фильтр"]), {}
    )
    pdf_coating_dict = _find_dict_val_by_aliases(
        p_rl, p_aliases.get("coating", ["покрытие"]), {}
    )
    pdf_all_opts = f"{pdf_filter_dict} {pdf_coating_dict} {p_opts}".lower()

    cc_kws = rules.get("coating_and_color_keywords", {})
    paper_opts_str = " ".join(
        [str(o.get("option", "")) for o in b_opts]
    ).lower()
    bitrix_lenses_low = bitrix_lenses_text.lower()
    pdf_coat_low = str(pdf_coating_dict).lower()
    pdf_tint_low = f"{pdf_filter_dict} {p_opts.get('Окрашивание', '')}".lower()

    # А) Сверка Blue Control и Для вождения (Битрикс ↔ Бланк ↔ PDF)
    for feat_key, feat_label in [
        ("blue_control", "Blue Control"),
        ("drive", "Для вождения (Drive)"),
    ]:
      kws = cc_kws.get(feat_key, [])
      in_bitrix = any(k in bitrix_lenses_low for k in kws)
      in_paper = any(k in paper_opts_str for k in kws)
      in_pdf = any(k in pdf_coat_low for k in kws)

      if (in_bitrix or in_paper) and not in_pdf:
        src_hint = "Битрикс24" if in_bitrix else "бумажном бланке"
        critical_errors.append(
            f"В {src_hint} указана опция «{feat_label}», но в PDF покрытие не выбрано!"
        )
      elif in_pdf and not (in_bitrix or in_paper):
        warnings.append(
            f"В PDF выбрано покрытие «{feat_label}», но в Битрикс/бланке оно не найдено."
        )
      elif in_pdf and (in_bitrix or in_paper):
        passed_checks.append(
            f"Покрытие «{feat_label}» подтверждено в PDF и заказе."
        )

    # Б) Фотохром и Тонирование (учитываем, что «монолит» бывает и у фотохрома, и у окрашивания)
    photo_kws = cc_kws.get("photochromic", ["фотохром", "sensity"])
    tinted_kws = cc_kws.get("tinted", ["солнцезащит", "градиент", "зеркало"])

    paper_has_photo = any(k in paper_opts_str for k in photo_kws)
    bitrix_has_photo = any(k in bitrix_lenses_low for k in photo_kws)
    pdf_has_photo = any(k in f"{pdf_filter_dict} {pdf_coat_low}".lower() for k in photo_kws)

    if (paper_has_photo or bitrix_has_photo) and not pdf_has_photo:
      critical_errors.append(
          "В заказе/бланке указан ФОТОХРОМ, но в PDF он не выбран!"
      )
    elif pdf_has_photo and (paper_has_photo or bitrix_has_photo):
      passed_checks.append("Фотохромные линзы подтверждены в PDF и заказе.")

    paper_has_tint = any(k in paper_opts_str for k in tinted_kws) or (
        "монолит" in paper_opts_str and not paper_has_photo
    )
    bitrix_has_tint = any(k in bitrix_lenses_low for k in tinted_kws) or (
        "монолит" in bitrix_lenses_low and not bitrix_has_photo
    )
    pdf_has_tint = (
        any(k in pdf_tint_low for k in tinted_kws)
        or (
            str(p_opts.get("Окрашивание", "")).strip() not in ("", "-", "No color")
        )
    )

    if (paper_has_tint or bitrix_has_tint) and not pdf_has_tint:
      critical_errors.append(
          "В заказе/бланке указано тонирование (солнцезащитные/градиент/окрашивание), но в PDF окрашивание не задано!"
      )
    elif pdf_has_tint and (paper_has_tint or bitrix_has_tint):
      passed_checks.append(
          "Тонирование/окрашивание линз подтверждено в PDF и заказе."
      )

    if color_filled:
      has_pdf_filter = any(
          v and str(v).strip() not in ("", "-", "No color")
          for v in pdf_filter_dict.values()
      )
      if not has_pdf_filter and not color_ocr:
        warnings.append(
            "На бумажном бланке заполнена строка «ЦВЕТ:», но в PDF поле"
            " «Ф/х /Поляриз./Фильтр» пустое!"
        )
      elif color_ocr:
        tokens = [
            t.lower()
            for t in re.findall(r"[a-zA-Zа-яА-Я0-9]{3,}", color_ocr)
            if t.lower() not in ("sun", "pro", "цвет", "сырой", "ocr")
        ]
        matched_any = any(
            tok in pdf_all_opts
            or any(
                SequenceMatcher(None, tok, w).ratio() >= 0.72
                for w in re.findall(r"[a-zA-Zа-яА-Я0-9]{3,}", pdf_all_opts)
            )
            for tok in tokens
        )
        if matched_any:
          passed_checks.append(
              f"Поле «ЦВЕТ: {color_ocr}» с бумажного бланка согласуется с"
              " параметрами PDF."
          )
        else:
          warnings.append(
              f"На бланке в поле «ЦВЕТ:» написано «{color_ocr}» — проверьте"
              " соответствие покрытию/фотохрому в PDF."
          )

    # 7.3. Итоговая сумма к оплате (фото ↔ Битрикс24)
    paper_total = blank_data.get("total_to_pay_ocr")
    bitrix_total = _find_dict_val_by_aliases(
        b_fields, b_aliases.get("total_amount", ["сумма и валюта"])
    )
    if isinstance(paper_total, int) and isinstance(bitrix_total, int):
      if paper_total == bitrix_total:
        passed_checks.append(
            f"Итоговая сумма к оплате совпадает: {bitrix_total} ₽."
        )
      else:
        warnings.append(
            f"Сумма на фото бланка ({paper_total} ₽) отличается от Битрикс24"
            f" ({bitrix_total} ₽) — перепроверьте рукописную сумму."
        )

    # 7.4. Сводная математика сделки в Битрикс24
    bitrix_lenses_sum = sum(p.get("price", 0) for p in lens_items)
    if frame_item and isinstance(bitrix_total, int):
      b_frame_final = frame_item.get("price", 0)
      calc_bitrix_sum = bitrix_lenses_sum + b_frame_final
      if bitrix_lenses_sum > 0 and calc_bitrix_sum != bitrix_total:
        warnings.append(
            f"В Битрикс сумма товаров ({bitrix_lenses_sum} ₽ линзы +"
            f" {b_frame_final} ₽ оправа = {calc_bitrix_sum} ₽) не совпадает с"
            f" итоговой суммой сделки ({bitrix_total} ₽)."
        )
      elif bitrix_lenses_sum > 0:
        passed_checks.append(
            f"Сумма товаров в Битрикс сходится со сделкой: {bitrix_lenses_sum}"
            f" ₽ (линзы) + {b_frame_final} ₽ (оправа) = {bitrix_total} ₽."
        )

    # 7.5. Рукописные поля с возможными погрешностями OCR (рецепт, название и цена оправы)
    rx_table = blank_data.get("rx_table", {})
    rx_map = [
        ("SPH", "sphere", "Сфера", 0.05),
        ("CYL", "cylinder", "Цилиндр", 0.05),
        ("AXIS", "axis", "Ось", 2.0),
        ("ADD", "addition", "Аддидация", 0.05),
        ("PD", "pd", "PD", 1.0),
    ]

    p_sph_rl = _find_dict_val_by_aliases(
        p_rl, p_aliases.get("sphere", ["сфера"]), {}
    )
    p_sph_r = p_sph_rl.get("Right")
    p_sph_l = p_sph_rl.get("Left")
    b_sph_r = rx_table.get("Right", {}).get("SPH", {}).get("value")
    b_sph_l = rx_table.get("Left", {}).get("SPH", {}).get("value")

    if (
      isinstance(p_sph_r, (int, float))
      and isinstance(p_sph_l, (int, float))
      and isinstance(b_sph_r, (int, float))
      and isinstance(b_sph_l, (int, float))
      and not _nums_close(p_sph_r, p_sph_l)
    ):
      if _nums_close(b_sph_r, p_sph_l) and _nums_close(b_sph_l, p_sph_r):
        critical_errors.append(
            f"ПЕРЕПУТАНЫ ГЛАЗА (OD ↔ OS): на бланке OD={b_sph_r}, OS={b_sph_l},"
            f" а в PDF Правая={p_sph_r}, Левая={p_sph_l}!"
        )

    rx_diffs = []
    for col_code, alias_key, ru_label, tol in rx_map:
      param_pair = _find_dict_val_by_aliases(
          p_rl, p_aliases.get(alias_key, [ru_label.lower()]), {}
      )
      for eye, eye_ru in [("Right", "OD/Прав"), ("Left", "OS/Лев")]:
        cell = rx_table.get(eye, {}).get(col_code, {})
        b_val = cell.get("value")
        b_sign = cell.get("sign")
        p_val = param_pair.get(eye)
        p_sign = _get_pdf_sign(p_val)

        if col_code in ("SPH", "CYL") and b_sign and p_sign and b_sign != p_sign:
          critical_errors.append(
              f"ОШИБКА ЗНАКА ({eye_ru}, {ru_label}): на бумажном бланке знак"
              f" «{b_sign}» (OCR: {cell.get('raw')}), а в PDF — {p_val}!"
          )
        elif isinstance(b_val, (int, float)) and isinstance(p_val, (int, float)):
          # Если это аддидация и в PDF оба глаза одинаковы, а на бланке хотя бы один глаз совпал — ошибки нет
          if col_code == "ADD" and add_rl.get("Right") == add_rl.get("Left"):
            r_add_cands = rx_table.get("Right", {}).get("ADD", {}).get("candidates") or []
            l_add_cands = rx_table.get("Left", {}).get("ADD", {}).get("candidates") or []
            if any(_nums_close(cv, p_val, tol=tol) for cv in (r_add_cands + l_add_cands)):
              continue

          cands = cell.get("candidates") or [b_val]
          if not any(_nums_close(cv, p_val, tol=tol) for cv in cands):
            rx_diffs.append(
                f"{eye_ru} {ru_label}: бланк={b_val} (сырой OCR:"
                f" «{cell.get('raw')}») ≠ PDF={p_val}"
            )

    if rx_diffs:
      formatted_diffs = "\n      • ".join(rx_diffs)
      warnings.append(
          "Возможные расхождения в рукописном рецепте (проверьте по фото):\n"
          f"      • {formatted_diffs}"
      )
    elif rx_table.get("Right") or rx_table.get("Left"):
      passed_checks.append(
          "Распознанные значения и знаки таблицы рецепта на бланке не"
          " противоречат PDF."
      )

    b_frame_name = blank_data.get("frame_name_ocr")
    b_frame_price = blank_data.get("frame_price_ocr")
    b_discount = blank_data.get("discount_ocr") or 0

    if frame_item and b_frame_name:
      norm_blank_frame = _norm_code(b_frame_name)
      norm_bitrix_art = _norm_code(frame_item.get("article", ""))
      norm_pdf_model = _norm_code(p_gen.get("Модель", ""))

      art_ok = bool(norm_bitrix_art and norm_bitrix_art in norm_blank_frame)
      mod_ok = bool(norm_pdf_model and norm_pdf_model in norm_blank_frame)
      if art_ok or mod_ok:
        passed_checks.append(
            f"Артикул/модель оправы с бумажного бланка («{b_frame_name}»)"
            " подтверждён."
        )
      else:
        warnings.append(
            f"На бумажном бланке указана оправа «{b_frame_name}» — сверьте с"
            f" Битрикс ({frame_item.get('article')}) и PDF"
            f" ({p_gen.get('Модель')})."
        )

    if frame_item and isinstance(b_frame_price, int):
      bitrix_f_price = frame_item.get("price", 0)
      expected_f_price = max(0, b_frame_price - b_discount)
      if bitrix_f_price == 0:
        passed_checks.append(
            "В Битрикс оправа за 0 ₽ (своя оправа клиента)."
        )
      elif bitrix_f_price in (b_frame_price, expected_f_price):
        passed_checks.append(
            f"Стоимость оправы сходится: на бланке {b_frame_price} ₽ (минус"
            f" скидка {b_discount} ₽ = {expected_f_price} ₽), в Битрикс"
            f" {bitrix_f_price} ₽."
        )
      elif 0 < bitrix_f_price < expected_f_price:
        passed_checks.append(
            f"Цена оправы в Битрикс ({bitrix_f_price} ₽) ниже цены на бланке"
            f" ({expected_f_price} ₽) — объяснимо применением сертификата."
        )
      else:
        warnings.append(
            f"Цена оправы на бланке ({b_frame_price} ₽, со скидкой"
            f" {expected_f_price} ₽) отличается от Битрикс ({bitrix_f_price} ₽)."
        )

  # =========================================================================
  # БЛОК 8. СВЕРКА С РАЗМЕТКОЙ ПЛАНШЕТА (ПЛАНШЕТ ↔ PDF HOYA ↔ БИТРИКС)
  # =========================================================================
  markups = (tablet_data or {}).get("markups", [])
  is_sv_pdf = (
      _detect_category_from_text(both_lenses_str, lens_mapping) or {}
  ).get("category_key") == "single_vision"
  is_lux_pkg = (
      _detect_package_from_text(f"{bitrix_lenses_text} {both_lenses_str}", rules.get("package_mapping", [])) or {}
  ).get("paper_tier") == "ЛЮКС"

  if not markups:
    # Для однофокальных очков «Для близи» разметка на планшете не обязательна
    if "близи" in glasses_type and is_sv_pdf:
      passed_checks.append(
          "Фото разметки планшета отсутствует — допустимо для однофокальных очков «Для близи»."
      )
    else:
      warnings.append(
          "Скриншот/фото разметки с планшета не найдены среди фотографий сделки."
      )
  else:
    # Оцениваем каждый найденный кадр планшета и выбираем тот, у которого меньше всего расхождений с PDF
    best_eval = None
    p_pd_rl = _find_dict_val_by_aliases(p_rl, p_aliases.get("pd", ["pd"]), {})
    p_a_rl = p_rl.get("A", {})
    p_dbl_str = str(p_gen.get("DBL", "")).replace(",", ".")
    m_dbl = re.search(r"(\d+(?:\.\d+)?)", p_dbl_str)
    pdf_dbl = float(m_dbl.group(1)) if m_dbl else p_dims.get("bridge_dbl")
    pdf_a = p_dims.get("right_lens", {}).get("width") or p_a_rl.get("Right")
    pdf_b = frame_height

    p_vertex_rl = p_rl.get("Вертексное расстояние", {})
    p_wrap_str = str(p_gen.get("Угол изгиба оправы", "")).replace(",", ".")
    m_wrap = re.search(r"(\d+(?:\.\d+)?)", p_wrap_str)
    pdf_wrap = float(m_wrap.group(1)) if m_wrap else None
    pdf_panto = float(panto_angle) if re.match(r"^\d+(?:\.\d+)?$", panto_angle) else None

    for mk in markups:
      tv = mk.get("values", {})
      m_errors = []
      m_warnings = []
      m_passed = []

      # 8.1. РЦ (PD) Даль
      for eye, t_key, ru in [("Right", "far_pd_right", "OD"), ("Left", "far_pd_left", "OS")]:
        t_pd = tv.get(t_key)
        p_pd = p_pd_rl.get(eye)
        if isinstance(t_pd, (int, float)) and isinstance(p_pd, (int, float)):
          if _nums_close(t_pd, p_pd, tol=0.5):
            m_passed.append(f"РЦ ({ru}) совпадает на планшете и в PDF ({p_pd} мм).")
          else:
            m_errors.append(
                f"Расхождение РЦ ({ru}): на планшете {t_pd} мм, в PDF — {p_pd} мм!"
            )

      # 8.2. Установочная высота (с учётом правила однофокальных линз и Асферической децентрации)
      asph_checked = mk.get("aspheric_decentration_checked")
      for eye, t_key, ru in [("Right", "far_fh_right", "OD"), ("Left", "far_fh_left", "OS")]:
        t_fh = tv.get(t_key)
        p_fh = fh_rl.get(eye)
        if isinstance(t_fh, (int, float)) and isinstance(p_fh, (int, float)):
          if is_sv_pdf and not is_lux_pkg and asph_checked is False:
            # Без галочки «Асферическая децентрация» высота в PDF должна быть опущена (обычно на ~4.5 мм)
            drop = t_fh - p_fh
            if 1.5 <= drop <= 5.5:
              m_passed.append(
                  f"Уст. высота ({ru}) корректно опущена на {drop:.1f} мм (планшет {t_fh} -> PDF {p_fh} мм, т.к. не отмечена асф. децентрация)."
              )
            elif _nums_close(t_fh, p_fh, tol=0.6):
              m_warnings.append(
                  f"На планшете НЕ отмечена «Асферическая децентрация», но уст. высота ({ru}) в PDF ({p_fh} мм) не опущена относительно планшета ({t_fh} мм)!"
              )
            else:
              m_errors.append(
                  f"Расхождение уст. высоты ({ru}): планшет {t_fh} мм, PDF {p_fh} мм."
              )
          else:
            if _nums_close(t_fh, p_fh, tol=1.0):
              m_passed.append(f"Уст. высота ({ru}) совпадает на планшете и в PDF ({p_fh} мм).")
            else:
              m_errors.append(
                  f"Расхождение уст. высоты ({ru}): на планшете {t_fh} мм, в PDF — {p_fh} мм!"
              )

      # 8.3. Размеры оправы A, B, Переносица (допуск ±2.0 мм из-за ручной обводки)
      for dim_name, t_val, p_val in [
          ("Ширина оправы A", tv.get("frame_a"), pdf_a),
          ("Высота оправы B", tv.get("frame_b"), pdf_b),
          ("Переносица (DBL)", tv.get("frame_dbl"), pdf_dbl),
      ]:
        if isinstance(t_val, (int, float)) and isinstance(p_val, (int, float)):
          if _nums_close(t_val, p_val, tol=2.0):
            m_passed.append(
                f"{dim_name} на планшете ({t_val} мм) согласуется с PDF ({p_val} мм, допуск ±2 мм)."
            )
          else:
            m_warnings.append(
                f"{dim_name} на планшете ({t_val} мм) отличается от PDF ({p_val} мм) более чем на 2 мм — проверьте модель оправы."
            )

      # 8.4. Тип конструкции оправы на планшете (Ацетат / Металл / Без ободка)
      t_ftype = (mk.get("frame_type") or "").lower()
      if t_ftype:
        if "ацетат" in t_ftype and has_groove:
          m_warnings.append(
              "На планшете указан тип оправы «Ацетат», но в PDF выбрано «Нарезание канавки»."
          )
        elif "без ободка" in t_ftype and not has_groove:
          m_warnings.append(
              "На планшете указан тип «Без ободка», проверьте необходимость канавки/сверления в PDF."
          )
        else:
          m_passed.append(f"Тип конструкции на планшете («{mk.get('frame_type')}») не противоречит PDF.")

      # 8.5. Пантоскоп, Вертекс и Угол оправы (в PDF HOYA активны только для пакета ЛЮКС)
      if is_lux_pkg:
        # Для однофокальных Люкс «Для близи» пантоскоп в PDF обязан быть 0 независимо от планшета
        t_panto = tv.get("panto_angle")
        if isinstance(t_panto, (int, float)) and not ("близи" in glasses_type and is_sv_pdf):
          if pdf_panto is not None and not _nums_close(t_panto, pdf_panto, tol=1.0):
            m_warnings.append(
                f"Пантоскопический угол на планшете ({t_panto}°) отличается от PDF ({pdf_panto}°)."
            )
          elif pdf_panto is not None:
            m_passed.append(f"Пантоскопический угол совпадает ({pdf_panto}°).")

        t_vert = tv.get("vertex_dist")
        p_vert = p_vertex_rl.get("Right")
        if isinstance(t_vert, (int, float)) and isinstance(p_vert, (int, float)):
          if not _nums_close(t_vert, p_vert, tol=1.0):
            m_warnings.append(
                f"Вертексное расстояние на планшете ({t_vert} мм) отличается от PDF ({p_vert} мм)."
            )
          else:
            m_passed.append(f"Вертексное расстояние совпадает ({p_vert} мм).")

        t_wrap = tv.get("wrap_angle")
        if isinstance(t_wrap, (int, float)) and pdf_wrap is not None:
          if not _nums_close(t_wrap, pdf_wrap, tol=1.0):
            m_warnings.append(
                f"Угол изгиба оправы на планшете ({t_wrap}°) отличается от PDF ({pdf_wrap}°)."
            )
          else:
            m_passed.append(f"Угол изгиба оправы совпадает ({pdf_wrap}°).")
            
      t_read = tv.get("reading_dist")
      p_read_str = str(
          p_gen.get("Расстояние для чтения")
          or p_gen.get("Рабочее расстояние")
          or ""
      ).replace(",", ".")
      m_read = re.search(r"(\d+(?:\.\d+)?)", p_read_str)
      pdf_read = float(m_read.group(1)) if m_read else None

      if isinstance(t_read, (int, float)) and pdf_read is not None:
        if not _nums_close(t_read, pdf_read, tol=1.5):
          m_warnings.append(
              f"Расстояние чтения на планшете ({t_read} см) отличается от PDF ({pdf_read} см)."
          )
        else:
          m_passed.append(f"Расстояние чтения совпадает ({pdf_read} см).")


      score_penalty = len(m_errors) * 10 + len(m_warnings) * 2 - len(m_passed)
      if best_eval is None or score_penalty < best_eval["penalty"]:
        best_eval = {
            "penalty": score_penalty,
            "markup": mk,
            "errors": m_errors,
            "warnings": m_warnings,
            "passed": m_passed,
        }

    if best_eval:
      tablet_data["best_markup"] = best_eval["markup"]
      critical_errors.extend(best_eval["errors"])
      warnings.extend(best_eval["warnings"])
      passed_checks.extend(best_eval["passed"])

  return critical_errors, warnings, passed_checks
