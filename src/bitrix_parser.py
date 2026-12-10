import getpass
import os
import re
import shutil
import time
import traceback
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse
import xml.etree.ElementTree as ET
from config_loader import DUMPS_DIR, IMAGES_DIR, ensure_dirs, get_bitrix_settings
from playwright.sync_api import sync_playwright

OUTPUT_FILENAME = "bitrix_full_data.xml"


def save_to_xml(fields_list, timeline_list, downloaded_imgs, filepath):
  root = ET.Element("BitrixCardData")
  try:
    user_name = getpass.getuser()
  except Exception:
    user_name = "unknown"
  root.set("system_user", user_name)

  fields_section = ET.SubElement(root, "Fields")
  for item in fields_list:
    field_el = ET.SubElement(fields_section, "Field")
    ET.SubElement(field_el, "Name").text = item["name"]
    ET.SubElement(field_el, "Value").text = item["value"]

  imgs_section = ET.SubElement(root, "DownloadedImages")
  for img_name in downloaded_imgs:
    ET.SubElement(imgs_section, "ImageFile").text = img_name

  timeline_section = ET.SubElement(root, "TimelineEvents")
  for event_text in timeline_list:
    event_el = ET.SubElement(timeline_section, "Event")
    event_el.text = event_text

  tree = ET.ElementTree(root)
  ET.indent(tree, space="  ", level=0)
  tree.write(str(filepath), encoding="utf-8", xml_declaration=True)


def get_card_context(page):
  iframe_locator = page.locator("iframe.side-panel-iframe")
  if iframe_locator.count() > 0:
    print("   -> Обнаружено выпадающее окно (iframe), переключаюсь внутрь...")
    return page.frame_locator("iframe.side-panel-iframe").last
  return page


def get_uncompressed_bitrix_url(full_url):
  """Убирает из ссылки Битрикс24 параметры сжатия (width, height, exact), чтобы скачать оригинал."""
  parsed = urlparse(full_url)
  query = parse_qs(parsed.query)
  for param in ("width", "height", "exact", "signature"):
    query.pop(param, None)
  new_query = urlencode(query, doseq=True)
  return urlunparse(parsed._replace(query=new_query))


def scroll_card_to_bottom(page, card_context, max_scroll_seconds, step_delay_ms):
  """Плавно прокручивает единое полотно карточки внутри слайдера до самого конца."""
  print(
      f"[Шаг 4] Прокручиваю ленту до конца (лимит: {max_scroll_seconds} сек)..."
  )
  start_time = time.time()
  last_items_count = card_context.locator(".crm-entity-stream-section").count()
  no_new_items_streak = 0
  step = 0

  page.mouse.move(1200, 500)

  while True:
    elapsed = time.time() - start_time
    if elapsed >= max_scroll_seconds:
      print(f"   -> Достигнут лимит времени ({max_scroll_seconds} сек).")
      break

    step += 1

    for _ in range(4):
      page.mouse.wheel(0, 1200)
      page.wait_for_timeout(200)

    try:
      card_context.locator("body").evaluate("""() => {
                window.scrollBy(0, 3000);
                const all = document.querySelectorAll('div, main, section');
                for (const el of all) {
                    const style = window.getComputedStyle(el);
                    if ((style.overflowY === 'auto' || style.overflowY === 'scroll') && el.scrollHeight > el.clientHeight + 50) {
                        el.scrollTop += 3000;
                    }
                }
            }""")
    except Exception:
      pass

    page.wait_for_timeout(step_delay_ms)

    current_items_count = card_context.locator(
        ".crm-entity-stream-section"
    ).count()
    print(
        f"   -> Шаг {step} ({int(elapsed)} сек): загружено событий:"
        f" {current_items_count}"
    )

    if current_items_count == last_items_count:
      no_new_items_streak += 1
      if no_new_items_streak >= 4:
        print("   -> Достигнут конец ленты!")
        break
    else:
      no_new_items_streak = 0
      last_items_count = current_items_count
      
####################

def download_all_attached_images(page, card_context, base_url, save_dir):
  """Проходит по всем блокам ленты, активирует LazyLoad и скачивает все фото в оригинале."""
  print("[Шаг 5] Активирую и скачиваю ВСЕ прикреплённые фотографии...")

  save_dir_str = str(save_dir)
  if os.path.exists(save_dir_str):
    shutil.rmtree(save_dir_str)
  os.makedirs(save_dir_str, exist_ok=True)

  sections = card_context.locator(".crm-entity-stream-section").all()
  print(f"   -> Проверяю блоки событий ({len(sections)} шт.) на наличие фото...")

  for sec in sections:
    if sec.locator('img[id^="disk-attach-image-"]').count() > 0:
      try:
        sec.scroll_into_view_if_needed(timeout=2000)
        page.wait_for_timeout(500)
      except Exception:
        pass

  page.wait_for_timeout(1500)

  img_locators = card_context.locator('img[id^="disk-attach-image-"]').all()
  print(f"   -> Обнаружено элементов картинок в DOM: {len(img_locators)}")

  found_items = []
  seen_ids = set()

  for img in img_locators:
    img_id = img.get_attribute("id") or ""
    if img_id in seen_ids:
      continue
    seen_ids.add(img_id)

    raw_src = (
        img.get_attribute("data-viewer-src")
        or img.get_attribute("data-src")
        or img.get_attribute("src")
    )

    if not raw_src or raw_src.startswith("data:"):
      print(f"   -> Пропуск {img_id}: ссылка еще не подгрузилась (пустой src)")
      continue

    full_url = urljoin(base_url, raw_src)
    original_url = get_uncompressed_bitrix_url(full_url)

    raw_name = (
        img.get_attribute("title")
        or img.get_attribute("alt")
        or f"{img_id}.jpg"
    )
    clean_name = re.sub(r'[\\/*?:"<>|]', "_", raw_name).strip()
    if not re.search(r"\.(jpg|jpeg|png|webp|gif)$", clean_name, re.I):
      clean_name += ".jpg"

    found_items.append({
        "id": img_id,
        "url": original_url,
        "fallback_url": full_url,
        "name": clean_name,
    })

  found_items.reverse()

  saved_files = []
  for idx, item in enumerate(found_items, start=1):
    prefix = "oldest_01" if idx == 1 else f"{idx:02d}"
    final_filename = f"{prefix}_{item['name']}"
    filepath = os.path.join(save_dir_str, final_filename)

    try:
      response = page.request.get(item["url"], timeout=60000)
      if not response.ok or len(response.body()) < 1000:
        response = page.request.get(item["fallback_url"], timeout=60000)

      if response.ok:
        with open(filepath, "wb") as f:
          f.write(response.body())
        size_kb = round(len(response.body()) / 1024, 1)
        saved_files.append(final_filename)
        print(f"   -> Скачано: {final_filename} ({size_kb} КБ)")
      else:
        print(
            f"   -> Ошибка загрузки {final_filename} (статус:"
            f" {response.status})"
        )
    except Exception as e:
      print(f"   -> Сбой при скачивании {final_filename}: {e}")

  print(f"   -> Итого скачано фотографий: {len(saved_files)}")
  return saved_files


def extract_block_value(block, field_name):
  """Устойчиво извлекает значение поля, удаляя узел заголовка в копии DOM."""
  try:
    val = block.evaluate("""(el) => {
            const clone = el.cloneNode(true);
            const title = clone.querySelector('.ui-entity-editor-block-title');
            if (title) title.remove();
            return clone.innerText.trim();
        }""")
    if val is not None:
      return val
  except Exception:
    pass

  full_text = block.inner_text().strip()
  if full_text.startswith(field_name):
    return full_text[len(field_name) :].strip()
  return full_text.replace(field_name, "", 1).strip()


def run_bitrix_parser(target_url=None):
  ensure_dirs()
  b_settings = get_bitrix_settings()
  debug_port = b_settings["debug_port"]
  max_scroll_seconds = b_settings["max_scroll_seconds"]
  step_delay_ms = b_settings["scroll_step_delay_ms"]

  if not target_url:
    target_url = os.environ.get("BITRIX_AUTO_URL") or input(
        "Вставь ссылку на карточку Битрикс24 и нажми Enter: "
    ).strip()

  if not target_url:
    print("   -> ОШИБКА: Не указана ссылка на карточку Битрикс24.")
    return None

  output_filepath = DUMPS_DIR / OUTPUT_FILENAME

  with sync_playwright() as p:
    print(f"[Шаг 1] Подключаюсь к Chrome (порт {debug_port})...")
    try:
      browser = p.chromium.connect_over_cdp(f"http://localhost:{debug_port}")
      print("   -> УСПЕХ: Подключение установлено.")
    except Exception:
      print(
          f"   -> ОШИБКА: Не удалось подключиться к Chrome на порту {debug_port}."
      )
      return None

    context = browser.contexts[0]
    page = context.new_page()
    page.set_viewport_size({"width": 1920, "height": 1080})

    try:
      print(f"[Шаг 2] Открываю страницу: {target_url}")
      page.goto(target_url, wait_until="domcontentloaded")

      print("   -> Жду 5 секунд первичной загрузки карточки...")
      page.wait_for_timeout(5000)

      card = get_card_context(page)

      print("[Шаг 3] Ищу поля карточки...")
      try:
        card.locator(".ui-entity-editor-content-block").first.wait_for(
            timeout=10000
        )
      except Exception:
        print(
            "   -> ВНИМАНИЕ: Поля .ui-entity-editor-content-block не найдены."
        )

      blocks_count = card.locator(".ui-entity-editor-content-block").count()
      print(f"   -> Найдено блоков полей: {blocks_count}")

      scroll_card_to_bottom(page, card, max_scroll_seconds, step_delay_ms)

      downloaded_imgs = download_all_attached_images(
          page, card, target_url, IMAGES_DIR
      )

      print("[Шаг 6] Собираю текстовые данные со страницы...")
      page_data = card.locator("body").evaluate("""() => {
          const fields = [];
          const pageTitle = document.querySelector('#pagetitle');
          if (pageTitle && pageTitle.innerText.trim()) {
              fields.push({ name: 'Заголовок карточки', value: pageTitle.innerText.trim() });
          }

          const blocks = document.querySelectorAll('.ui-entity-editor-content-block');
          for (const block of blocks) {
              const titleEl = block.querySelector('.ui-entity-editor-block-title');
              if (!titleEl) continue;
              const fieldName = titleEl.innerText.trim();
              if (!fieldName) continue;

              const clone = block.cloneNode(true);
              const cloneTitle = clone.querySelector('.ui-entity-editor-block-title');
              if (cloneTitle) cloneTitle.remove();
              const fieldValue = clone.innerText.trim();

              fields.push({ name: fieldName, value: fieldValue || 'Не заполнено' });
          }

          const timeline = [];
          const streamItems = document.querySelectorAll('.crm-entity-stream-section');
          for (const item of streamItems) {
              const raw = item.innerText.trim();
              if (!raw) continue;
              const clean = raw.split(/\\r?\\n/).map(s => s.trim()).filter(Boolean).join(' | ');
              if (clean) timeline.push(clean);
          }

          return { fields, timeline };
      }""")

      extracted_fields = page_data.get("fields", [])
      timeline_events = page_data.get("timeline", [])

      print(
          f"   -> Собрано полей: {len(extracted_fields)}, событий в ленте:"
          f" {len(timeline_events)}."
      )

      print("[Шаг 7] Сохраняю результат в XML...")
      save_to_xml(
          extracted_fields, timeline_events, downloaded_imgs, output_filepath
      )
      print(f"   -> ГОТОВО! Файл сохранён:\n      {output_filepath}")
      return str(output_filepath)
    finally:
      page.close()


if __name__ == "__main__":
  try:
    run_bitrix_parser()
  except Exception:
    print("\n[КРИТИЧЕСКАЯ ОШИБКА]:")
    traceback.print_exc()
  print("\n" + "=" * 50)
