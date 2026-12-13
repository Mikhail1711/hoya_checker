import configparser
import json
from pathlib import Path
import re

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
CONFIG_PATH = PROJECT_ROOT / "config.ini"
RULES_CONFIG_PATH = PROJECT_ROOT / "rules_config.json"

EXAMPLES_DIR = PROJECT_ROOT / "examples"
TABLET_EXAMPLES_DIR = EXAMPLES_DIR / "tablet"
TEMP_DIR = PROJECT_ROOT / "temp"
DUMPS_DIR = TEMP_DIR / "dumps"
IMAGES_DIR = TEMP_DIR / "downloaded_images"
LOGS_DIR = TEMP_DIR / "logs"
REPORTS_DIR = TEMP_DIR / "bug_reports"


def ensure_dirs():
  """Создаёт рабочие директории, если они отсутствуют."""
  DUMPS_DIR.mkdir(parents=True, exist_ok=True)
  IMAGES_DIR.mkdir(parents=True, exist_ok=True)
  EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
  LOGS_DIR.mkdir(parents=True, exist_ok=True)
  REPORTS_DIR.mkdir(parents=True, exist_ok=True)
  TABLET_EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)


def load_config():
  cfg = configparser.ConfigParser()
  if CONFIG_PATH.exists():
    cfg.read(CONFIG_PATH, encoding="utf-8")
  return cfg


def get_rules_config():
  """Загружает справочники линз, покрытий, прайс-конструктор и алиасы полей из rules_config.json."""
  if RULES_CONFIG_PATH.exists():
    with open(RULES_CONFIG_PATH, "r", encoding="utf-8") as f:
      return json.load(f)
  return {}


def get_bitrix_settings():
  cfg = load_config()
  return {
      "deal_url_template": cfg.get(
          "BITRIX",
          "deal_url_template",
          fallback="https://bitrix24.ru{deal_id}/",
      ).strip(),
      "deal_id_min_len": cfg.getint("BITRIX", "deal_id_min_len", fallback=6),
      "deal_id_max_len": cfg.getint("BITRIX", "deal_id_max_len", fallback=8),
      "max_scroll_seconds": cfg.getint(
          "BITRIX", "max_scroll_seconds", fallback=100
      ),
      "scroll_step_delay_ms": cfg.getint(
          "BITRIX", "scroll_step_delay_ms", fallback=1500
      ),
      "debug_port": cfg.getint("BROWSER", "debug_port", fallback=9222),
      "chrome_path": cfg.get("BROWSER", "chrome_path", fallback="").strip(),
      "profile_dir": cfg.get("BROWSER", "profile_dir", fallback="").strip(),
  }


def get_blank_regex():
  """Возвращает скомпилированный regex для поиска 8-значного номера бланка HOYA (напр. 64xxxxxx)."""
  cfg = load_config()
  prefix = re.escape(
      cfg.get("BLANK", "order_number_prefix", fallback="64").strip()
  )
  total_len = cfg.getint("BLANK", "order_number_length", fallback=8)
  rest_len = max(1, total_len - len(prefix))
  return re.compile(rf"\b({prefix}\d{{{rest_len}}})\b")


def get_blank_settings():
  """Возвращает настройки распознавания бланка (в т.ч. фиксированные скидки)."""
  cfg = load_config()
  raw_discounts = cfg.get("BLANK", "fixed_discounts", fallback="4800").strip()
  fixed_discounts = []
  for part in raw_discounts.split(","):
    part = part.strip()
    if part.isdigit():
      fixed_discounts.append(int(part))
  return {
      "fixed_discounts": fixed_discounts,
  }
