import getpass
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse
import xml.etree.ElementTree as ET
from config_loader import DUMPS_DIR, IMAGES_DIR, ensure_dirs, get_bitrix_settings
from playwright.sync_api import sync_playwright

OUTPUT_FILENAME = "bitrix_full_data.xml"


def find_chrome_executable(custom_path=""):
  """Ищет исполняемый файл Chrome/Chromium на Windows и Linux."""
  if custom_path and os.path.isfile(custom_path):
    return custom_path

  # 1. Поиск в системном PATH
  for cmd in (
      "google-chrome-stable",
      "google-chrome",
      "chromium",
      "chromium-browser",
      "chrome",
  ):
    found = shutil.which(cmd)
    if found:
      return found

  # 2. Стандартные и нестандартные пути для Windows и Linux
  if sys.platform == "win32":
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LOCALAPPDATA%\Chromium\Application\chrome.exe"),
    ]
  else:
    candidates = [
        "/usr/bin/google-chrome-stable",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
        "/opt/google/chrome/chrome",
        "/snap/bin/chromium",
    ]

  for path in candidates:
    if path and os.path.isfile(path):
      return path
  return None


def get_default_profile_dir(custom_dir=""):
  """Возвращает путь к профилю бота с учётом текущей ОС (игнорирует Windows-пути на Linux)."""
  if custom_dir:
    if sys.platform != "win32" and re.match(r"^[a-zA-Z]:\\", custom_dir):
      pass
    else:
      return custom_dir
  if sys.platform == "win32":
    return r"C:\ChromeBotProfile"
  return str(Path.home() / ".config" / "ChromeBotProfile")


def is_port_open(port):
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.settimeout(0.5)
    return s.connect_ex(("127.0.0.1", port)) == 0


def launch_chrome_with_mode(b_settings, headless=True, start_url=None):
  """Запускает Chrome в фоновом (headless=True) или видимом (headless=False) режиме."""
  port = b_settings["debug_port"]
  chrome_bin = find_chrome_executable(b_settings.get("chrome_path", ""))
  if not chrome_bin:
    print(
        "   -> [ОШИБКА БРАУЗЕРА] Не удалось найти Google Chrome или Chromium.\n"
        "      Укажите полный путь в config.ini (секция [BROWSER], параметр chrome_path)."
    )
    return False

  profile_dir = get_default_profile_dir(b_settings.get("profile_dir", ""))
  os.makedirs(profile_dir, exist_ok=True)

  args = [
      chrome_bin,
      f"--remote-debugging-port={port}",
      f"--user-data-dir={profile_dir}",
  ]
  if headless:
    args.append("--headless=new")
  if start_url:
    args.append(start_url)

  subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

  for _ in range(20):
    if is_port_open(port):
      return True
    time.sleep(0.4)

  print(f"   -> [ОШИБКА БРАУЗЕРА] Chrome запущен ({chrome_bin}), но порт {port} не ответил.")
  return False


def ensure_chrome_running(b_settings, target_url=None):
  """Проверяет порт отладки Chrome. При первом запуске открывает окно для авторизации и ждёт Enter."""
  port = b_settings["debug_port"]
  if is_port_open(port):
    return True

  profile_dir = get_default_profile_dir(b_settings.get("profile_dir", ""))
  is_first_run = not os.path.exists(profile_dir) or not os.listdir(profile_dir)

  if is_first_run:
    print(f"   -> [ПЕРВЫЙ ЗАПУСК] Открываю окно Chrome (профиль: {profile_dir})...")
    if not launch_chrome_with_mode(b_settings, headless=False, start_url=target_url):
      return False
    input("      Войдите в Битрикс24 в открывшемся окне браузера и нажмите Enter здесь для продолжения...")
    return True

  print(f"   -> Запускаю Chrome в фоновом режиме (порт {port})...")
  return launch_chrome_with_mode(b_settings, headless=True)


def check_bitrix_auth_status(page):
  """Отличает слетевшую авторизацию в Битрикс24 от обычной загрузки карточки."""
  current_url = page.url.lower()
  if any(k in current_url for k in ("auth", "login", "bitrix24.net/oauth", "passport")):
    return False, f"Перенаправлено на страницу входа ({page.url})"

  try:
    has_password = page.locator('input[type="password"]:visible').count() > 0
    has_login_form = page.locator('form[name="form_auth"], .b24-network-auth-form').count() > 0
    if has_password or has_login_form:
      return False, "Обнаружена форма ввода логина/пароля Битрикс24"
  except Exception:
    pass

  return True, "OK"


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

    for _ in range(3):
      page.mouse.wheel(0, 1500)
      page.wait_for_timeout(120)

    scrolled_any = False
    try:
      scrolled_any = card_context.locator("body").evaluate("""() => {
                let moved = false;
                const prevWinY = window.scrollY;
                window.scrollBy(0, 3500);
                if (window.scrollY > prevWinY + 5) moved = true;

                const all = document.querySelectorAll('div, main, section');
                for (const el of all) {
                    const style = window.getComputedStyle(el);
                    if ((style.overflowY === 'auto' || style.overflowY === 'scroll') && el.scrollHeight > el.clientHeight + 50) {
                        const prevTop = el.scrollTop;
                        el.scrollTop += 3500;
                        if (el.scrollTop > prevTop + 5) moved = true;
                    }
                }
                return moved;
            }""")
    except Exception:
      pass

    page.wait_for_timeout(min(step_delay_ms, 800))

    current_items_count = card_context.locator(
        ".crm-entity-stream-section"
    ).count()
    print(
        f"   -> Шаг {step} ({int(elapsed)} сек): загружено событий:"
        f" {current_items_count}"
    )

    if current_items_count == last_items_count:
      no_new_items_streak += 1
      # Если скролл упёрся в дно страницы или 2 шага подряд нет новых событий — выходим сразу
      if (not scrolled_any and no_new_items_streak >= 1) or no_new_items_streak >= 2:
        print("   -> Достигнут конец ленты!")
        break
    else:
      no_new_items_streak = 0
      last_items_count = current_items_count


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

  if not ensure_chrome_running(b_settings, target_url=target_url):
    return None

  with sync_playwright() as p:
    print(f"[Шаг 1] Подключаюсь к Chrome (порт {debug_port})...")
    try:
      browser = p.chromium.connect_over_cdp(f"http://localhost:{debug_port}")
      print("   -> УСПЕХ: Подключение установлено.")
    except Exception as e:
      print(
          f"   -> [ОШИБКА ПОДКЛЮЧЕНИЯ] Не удалось подключиться к Chrome на порту {debug_port}: {e}"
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

      is_authed, auth_reason = check_bitrix_auth_status(page)
      if not is_authed:
        print(f"\n   -> [ТРЕБУЕТСЯ АВТОРИЗАЦИЯ] Сессия в Битрикс24 истекла ({auth_reason}).")
        print("   -> Переключаю Chrome в видимый режим для входа в аккаунт...")
        try:
          browser.close()
        except Exception:
          pass
        # Закрываем фоновый процесс браузера, чтобы освободить профиль и порт
        if sys.platform == "win32":
          subprocess.run(["taskkill", "/F", "/IM", "chrome.exe"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
          subprocess.run(["pkill", "-f", f"remote-debugging-port={debug_port}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1.5)

        if not launch_chrome_with_mode(b_settings, headless=False, start_url=target_url):
          return None

        input("      Авторизуйтесь в Битрикс24 в открывшемся окне Chrome и нажмите Enter здесь...")
        browser = p.chromium.connect_over_cdp(f"http://localhost:{debug_port}")
        context = browser.contexts[0]
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(target_url, wait_until="domcontentloaded")
        page.wait_for_timeout(5000)

        is_authed_retry, retry_reason = check_bitrix_auth_status(page)
        if not is_authed_retry:
          print(f"   -> [ОШИБКА АВТОРИЗАЦИИ] Вход не выполнен ({retry_reason}).")
          return None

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
