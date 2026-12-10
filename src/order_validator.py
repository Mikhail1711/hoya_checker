import re
from difflib import SequenceMatcher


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



def run_all_validations(structured_data, blank_data):
  """Выполняет все бизнес-проверки по данным из PDF, Битрикс24 и фото бумажного бланка.

  Возвращает списки: critical_errors (красные), warnings (жёлтые),
  passed_checks (зелёные).
  """
  critical_errors = []
  warnings = []
  passed_checks = []

  bitrix = structured_data.get("bitrix", {})
  pdf = structured_data.get("pdf", {})
  b_fields = bitrix.get("fields", {})
  b_products = bitrix.get("products", [])
  p_gen = pdf.get("general_fields", {})
  p_rl = pdf.get("right_left_parameters", {})
  p_flags = pdf.get("page1_flags", {})
  p_dims = pdf.get("page2_schema_dimensions", {})
  p_opts = pdf.get("page2_options", {})

  # --- 1. ПРОВЕРКА НОМЕРОВ ЗАКАЗА HOYA (64xxxxxx) ---
  b_hoya_num = bitrix.get("hoya_order_number_field")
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
    if str(b_hoya_num) == str(p_hoya_num):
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

  # --- 2. ОБЯЗАТЕЛЬНЫЕ ОПЦИИ В PDF (METS, Обработка по контуру, Полировка) ---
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

  # --- 3. АДДИДАЦИЯ И АСИММЕТРИЯ PD / УСТАНОВОЧНОЙ ВЫСОТЫ ---
  add_rl = p_rl.get("Аддидация", {})
  if add_rl.get("Right") == add_rl.get("Left"):
    passed_checks.append(
        f"Аддидация одинакова для обоих глаз ({add_rl.get('Right') or 'нет'})."
    )
  else:
    critical_errors.append(
        f"Разная аддидация в PDF: Правый={add_rl.get('Right')},"
        f" Левый={add_rl.get('Left')}!"
    )

  for param_name in ("PD", "Установочная высота"):
    pair = p_rl.get(param_name, {})
    r_val = pair.get("Right")
    l_val = pair.get("Left")
    if isinstance(r_val, (int, float)) and isinstance(l_val, (int, float)):
      diff = abs(r_val - l_val)
      if diff > 3.0:
        critical_errors.append(
            f"Сильная асимметрия «{param_name}»: разница {diff:.1f} мм (R={r_val},"
            f" L={l_val})."
        )
      elif diff > 0:
        passed_checks.append(
            f"Разница «{param_name}» в пределах нормы ({diff:.1f} мм: R={r_val},"
            f" L={l_val})."
        )
      else:
        passed_checks.append(
            f"«{param_name}» симметрично для обоих глаз ({r_val} мм)."
        )

  # --- 4. ТИП ОПРАВЫ ПО ЦЕНЕ В БИТРИКС И МИНИМАЛЬНАЯ ТОЛЩИНА ПО КРАЮ ---
  frame_item = next(
      (
          item
          for item in b_products
          if "оправа" in item.get("name", "").lower()
          or item.get("price") == 0
      ),
      None,
  )
  edge_rl = p_rl.get("Минимальная толщина по краю", {})
  edge_r = edge_rl.get("Right")
  edge_l = edge_rl.get("Left")
  groove_str = str(p_opts).lower()
  has_groove = "нарезание канавки" in groove_str or "леска" in groove_str

  if frame_item:
    f_price = frame_item.get("price", 0)
    f_model_b = frame_item.get("model_short", "")
    p_model = p_gen.get("Модель", "")

    if f_model_b and p_model:
      if f_model_b.lower() == p_model.lower():
        passed_checks.append(
            f"Модель оправы совпадает в Битрикс и PDF ({p_model})."
        )
      else:
        critical_errors.append(
            f"Несовпадение модели оправы: в Битрикс {f_model_b}, в PDF"
            f" {p_model}."
        )

    # Логика по цене оправы: 19200 = без ацетатного канта (леска/канавка + толщина края >= 2.2)
    if f_price == 19200:
      if not has_groove:
        critical_errors.append(
            "Оправа за 19 200 ₽ (без канта), но в PDF не выбрано «Нарезание"
            " канавки»!"
        )
      else:
        passed_checks.append(
            "Для оправы 19 200 ₽ (без канта) корректно выбрано нарезание"
            " канавки."
        )

      for side, val in [("Правая", edge_r), ("Левая", edge_l)]:
        if val is None:
          critical_errors.append(
              f"Оправа 19 200 ₽ требует мин. толщину по краю >= 2.2 мм, но для"
              f" ({side}) она не задана!"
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

    # 21200+ или 2000 (по сертификату) = оправа с кантом (в фацет), толщина по краю не нужна
    elif f_price >= 21200 or f_price == 2000:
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


  # --- 5. ТИП ОЧКОВ, УСТАНОВОЧНАЯ ВЫСОТА, ПАНТОСКОПИЧЕСКИЙ УГОЛ И ПОСАДКА В ОПРАВЕ ---
  glasses_type = b_fields.get("Тип очков", "").lower()
  lens_r_name = p_rl.get("Линза", {}).get("Right", "").lower()
  lens_l_name = p_rl.get("Линза", {}).get("Left", "").lower()
  both_lenses_str = f"{lens_r_name} {lens_l_name}"

  panto_angle = p_gen.get("Пантоскопический угол", "").replace(",", ".").strip()
  h_r = p_rl.get("Установочная высота", {}).get("Right")
  h_l = p_rl.get("Установочная высота", {}).get("Left")

  # Высота проёма оправы берём из схемы 2-й страницы (или B со 1-й страницы как запасной вариант)
  frame_height = p_dims.get("right_lens", {}).get("height") or p_rl.get(
      "B", {}
  ).get("Right")

  # Детские (Myosmart)
  if "детск" in glasses_type:
    if "myosmart" in both_lenses_str:
      passed_checks.append(
          "Для детских очков в PDF корректно выбраны линзы Myosmart."
      )
    else:
      critical_errors.append(
          "В Битрикс указаны «Детские» очки, но в PDF линзы НЕ Myosmart!"
      )

  # Для близи: пантоскопический угол = 0 или пусто, высота = половина высоты оправы (+/- 1 мм)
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

  # Не для близи (для дали и др.): если высота ниже середины оправы — подозрительно
  elif glasses_type and isinstance(frame_height, (int, float)) and isinstance(
      h_r, (int, float)
  ):
    if h_r < (frame_height / 2.0):
      msg = (
          f"Установочная высота ({h_r} мм) ниже середины оправы"
          f" ({frame_height / 2.0:.1f} мм) для очков «{b_fields.get('Тип очков')}»."
      )
      if frame_height > 40:
        critical_errors.append(
            msg + f" Высота оправы > 40 мм ({frame_height} мм) — высокий риск ошибки!"
        )
      else:
        warnings.append(msg)

  # Прогрессивные линзы: сверху должно оставаться не менее 10-12 мм для зоны дали
  is_progressive_pdf = any(
      k in both_lenses_str for k in ("hoyalux", "hoyolux", "id ", "mystyle", "balansis", "lifestyle", "progress", "amplitude")
  )
  if is_progressive_pdf and isinstance(frame_height, (int, float)) and isinstance(
      h_r, (int, float)
  ):
    top_margin = frame_height - h_r
    if top_margin < 10.0:
      critical_errors.append(
          f"Прогрессивные линзы: сверху остаётся всего {top_margin:.1f} мм"
          f" (нужно минимум 10–12 мм для зоны дали)!"
      )
    elif top_margin < 12.0:
      warnings.append(
          f"Прогрессивные линзы: запас сверху {top_margin:.1f} мм (желательно не"
          " менее 12 мм)."
      )
    else:
      passed_checks.append(
          f"Прогрессивные линзы: запас сверху достаточный ({top_margin:.1f} мм)."
      )

  # --- 6. ПАРНОСТЬ ЛИНЗ И ВИД ЗАКАЗА (Удалить линзу - для RX) ---
  order_kind = p_gen.get("Вид заказа", "").lower()
  lens_items = [
      p
      for p in b_products
      if "оправа" not in p.get("name", "").lower() and p.get("price", 0) > 0
  ]
  if "удалить линзу" in order_kind:
    warnings.append(
        f"В PDF указан особый вид заказа: «{p_gen.get('Вид заказа')}» (проверьте"
        " одиночную линзу)."
    )
  elif len(lens_items) not in (0, 2):
    warnings.append(
        f"В Битрикс количество позиций линз не равно 2 (найдено: {len(lens_items)})."
    )

  # --- 7. СВЕРКА С ФОТО БУМАЖНОГО БЛАНКА (РЕЦЕПТ, ОПРАВА, ЦВЕТ, СУММЫ) ---
  if not blank_data or not blank_data.get("is_order_blank"):
    warnings.append(
        "Бумажный бланк заказа среди фотографий в Битрикс не распознан."
    )
  else:
    # 7.1. Сверка таблицы рецепта (OD / OS: SPH, CYL, AXIS, ADD, PD, SH)
    rx_table = blank_data.get("rx_table", {})
    rx_map = [
        ("SPH", "Сфера", 0.05),
        ("CYL", "Цилиндр", 0.05),
        ("AXIS", "Ось", 2.0),
        ("ADD", "Аддидация", 0.05),
        ("PD", "PD", 1.0),
        ("SH", "Установочная высота", 1.0),
    ]

    # Проверка, не перепутаны ли правый (OD) и левый (OS) глаза по Сфере/Цилиндру
    p_sph_r = p_rl.get("Сфера", {}).get("Right")
    p_sph_l = p_rl.get("Сфера", {}).get("Left")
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
    for col_code, pdf_key, tol in rx_map:
      for eye, eye_ru in [("Right", "OD/Прав"), ("Left", "OS/Лев")]:
        cell = rx_table.get(eye, {}).get(col_code, {})
        b_val = cell.get("value")
        b_sign = cell.get("sign")
        p_val = p_rl.get(pdf_key, {}).get(eye)
        p_sign = _get_pdf_sign(p_val)

        # Критическая проверка: перепутан знак (+ вместо - или наоборот)
        if col_code in ("SPH", "CYL") and b_sign and p_sign and b_sign != p_sign:
          critical_errors.append(
              f"ОШИБКА ЗНАКА ({eye_ru}, {pdf_key}): на бумажном бланке знак"
              f" «{b_sign}» (OCR: {cell.get('raw')}), а в PDF — {p_val}!"
          )
        # Проверка расхождения распознанного числа
        elif isinstance(b_val, (int, float)) and isinstance(p_val, (int, float)):
          cands = cell.get("candidates") or [b_val]
          if not any(_nums_close(cv, p_val, tol=tol) for cv in cands):
            rx_diffs.append(
                f"{eye_ru} {pdf_key}: бланк={b_val} (сырой OCR: «{cell.get('raw')}»)"
                f" ≠ PDF={p_val}"
            )

    if rx_diffs:
      formatted_diffs = "\n      • ".join(rx_diffs)
      warnings.append(
          "Возможные расхождения в рецепте (проверьте по фото бланка):\n"
          f"      • {formatted_diffs}"
      )
    elif rx_table.get("Right") or rx_table.get("Left"):
      passed_checks.append(
          "Распознанные значения и знаки таблицы рецепта на бланке не"
          " противоречат PDF."
      )

    # 7.2. Сверка оправы (наименование/артикул и цена со скидкой)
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
            f" Битрикс ({frame_item.get('article')}) и PDF ({p_gen.get('Модель')})."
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
      else:
        warnings.append(
            f"Цена оправы на бланке ({b_frame_price} ₽, со скидкой"
            f" {expected_f_price} ₽) отличается от Битрикс ({bitrix_f_price} ₽ —"
            " возможно, оплата сертификатом)."
        )

    # 7.3. Сверка поля ЦВЕТ и дополнительных опций (фотохром / окрашивание)
    color_filled = blank_data.get("color_line_filled", False)
    color_ocr = blank_data.get("color_line_ocr") or ""
    pdf_filter_str = str(p_rl.get("Ф/х /Поляриз./Фильтр", {})).lower()
    pdf_coating_str = str(p_rl.get("Покрытие", {})).lower()
    pdf_all_opts = f"{pdf_filter_str} {pdf_coating_str} {str(p_opts).lower()}"

    if color_filled:
      has_pdf_filter = any(
          v and v != "-"
          for v in p_rl.get("Ф/х /Поляриз./Фильтр", {}).values()
      )
      if not has_pdf_filter and not color_ocr:
        warnings.append(
            "На бумажном бланке заполнена строка «ЦВЕТ:», но в PDF поле"
            " «Ф/х /Поляриз./Фильтр» пустое!"
        )
      elif color_ocr:
        # Проверяем, пересекаются ли слова из рукописного поля ЦВЕТ с опциями PDF
        tokens = [
            t.lower()
            for t in re.findall(r"[a-zA-Zа-яА-Я0-9]{3,}", color_ocr)
            if t.lower() not in ("sun", "pro", "цвет")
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

    # 7.4. Индекс линзы, стоимость линз + опций и итоговая сумма к оплате
    b_lenses = blank_data.get("selected_lenses", [])
    b_opts = blank_data.get("selected_options", [])
    opts_price_sum = sum(
        o.get("price_ocr") for o in b_opts if isinstance(o.get("price_ocr"), int)
    )

    if b_lenses:
      paper_idx = b_lenses[0].get("index")
      if paper_idx and paper_idx in both_lenses_str:
        passed_checks.append(
            f"Индекс линзы ({paper_idx}) совпадает на бумажном бланке и в PDF."
        )
      elif paper_idx:
        critical_errors.append(
            f"Расхождение индекса линзы: на бумажном бланке отмечен {paper_idx},"
            f" а в PDF — «{p_rl.get('Линза', {}).get('Right')}»!"
        )

      paper_lens_price = b_lenses[0].get("price_ocr")
      bitrix_lenses_sum = sum(p.get("price", 0) for p in lens_items)
      if paper_lens_price and bitrix_lenses_sum > 0:
        expected_lenses_total = paper_lens_price + opts_price_sum
        if "удалить линзу" in order_kind:
          expected_lenses_total = expected_lenses_total // 2

        if bitrix_lenses_sum in (paper_lens_price, expected_lenses_total):
          passed_checks.append(
              f"Стоимость линз с опциями сходится: на бланке {paper_lens_price}"
              f" + {opts_price_sum} ₽, в Битрикс {bitrix_lenses_sum} ₽."
          )
        else:
          warnings.append(
              f"Цена линз на бланке ({paper_lens_price} + опции"
              f" {opts_price_sum} = {expected_lenses_total} ₽) отличается от"
              f" суммы линз в Битрикс ({bitrix_lenses_sum} ₽)."
          )

    paper_total = blank_data.get("total_to_pay_ocr")
    bitrix_total = b_fields.get("Сумма и валюта")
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

    # 7.5. Сводная математика заказа (линзы + опции + оправа из Битрикс = итого)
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
            f"Сумма товаров в Битрикс сходится со сделкой: {bitrix_lenses_sum} ₽"
            f" (линзы) + {b_frame_final} ₽ (оправа) = {bitrix_total} ₽."
        )


  return critical_errors, warnings, passed_checks
