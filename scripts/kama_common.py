"""Общие функции пайплайна «Карта ледостава Камского водохранилища».

Содержит: чтение config.yaml, пути к папкам данных, единую растровую сетку AOI,
загрузку учётных данных NASA Earthdata (значения никогда не выводятся), логирование,
работу с метаданными (data/metadata/inventory.json) и форматирование времени съёмки.
Используется скриптами fetch_data.py, process_layers.py и build_map.py.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
META_DIR = DATA_DIR / "metadata"
AUX_DIR = DATA_DIR / "auxiliary"
LAYER_DIR = DATA_DIR / "layers"
TILE_DIR = DATA_DIR / "tiles"
LOG_DIR = DATA_DIR / "logs"
INVENTORY_FILE = META_DIR / "inventory.json"
# Часовой пояс Перми (UTC+5) для отображения местного времени съёмки.
LOCAL_TZ_NAME = "Asia/Yekaterinburg"


# ---------------------------------------------------------------- конфигурация

def load_config(path: str | Path | None = None) -> dict:
    """Читает config.yaml из корня проекта (или по указанному пути)."""
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def resolve_target_date(cfg: dict) -> dt.date:
    """Целевая дата анализа: null/auto/today -> текущая дата, иначе ГГГГ-ММ-ДД."""
    raw = (cfg.get("project") or {}).get("target_date")
    if raw in (None, "", "auto", "today", "сегодня"):
        return dt.date.today()
    if isinstance(raw, dt.date):
        return raw
    return dt.date.fromisoformat(str(raw))


def aoi_bbox(cfg: dict) -> tuple[float, float, float, float]:
    """AOI в виде (min_lon, min_lat, max_lon, max_lat)."""
    return tuple(float(x) for x in cfg["aoi"]["bbox"])  # type: ignore[return-value]


def bbox_polygon_wkt(bbox) -> str:
    """Полигон AOI (WGS84) как WKT — для параметра intersectsWith в asf_search."""
    minx, miny, maxx, maxy = bbox
    return f"POLYGON(({minx} {miny},{maxx} {miny},{maxx} {maxy},{minx} {maxy},{minx} {miny}))"


def master_grid(cfg: dict) -> dict:
    """Единая сетка AOI: crs, transform, width, height.

    Границы сетки выровнены к кратным шага, поэтому все слои пиксель в пиксель совпадают.
    """
    bbox = aoi_bbox(cfg)
    crs = cfg["aoi"]["crs"]
    res = float(cfg["aoi"]["resolution"])
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox, densify_pts=21)
    xmin = float(np.floor(left / res) * res)
    ymax = float(np.ceil(top / res) * res)
    width = int(np.ceil((right - xmin) / res))
    height = int(np.ceil((ymax - bottom) / res))
    return {
        "crs": crs,
        "transform": from_origin(xmin, ymax, res, res),
        "width": width,
        "height": height,
    }


# ---------------------------------------------------------------- учётные данные

@dataclass
class EarthdataCredentials:
    """Учётные данные NASA Earthdata. Значения не логируются и не выводятся."""

    token: str | None = None
    username: str | None = None
    password: str | None = None
    source: str = "none"

    @property
    def available(self) -> bool:
        return bool(self.token or (self.username and self.password))


_KEY_VALUE = re.compile(r"^([A-Za-z_ ]+?)\s*[=:]\s*(.+)$")


def load_earthdata_credentials(cfg: dict) -> EarthdataCredentials:
    """Ищет учётные данные: сначала переменные окружения, затем файл из config (auth.credentials_file).

    Поддерживаемые форматы файла: одна строка с токеном; две строки (логин, пароль);
    пары key=value / key: value (token, username, password).
    """
    env_token = os.environ.get("EARTHDATA_TOKEN")
    if env_token:
        return EarthdataCredentials(token=env_token.strip(), source="env:EARTHDATA_TOKEN")
    env_user, env_pass = os.environ.get("EARTHDATA_USERNAME"), os.environ.get("EARTHDATA_PASSWORD")
    if env_user and env_pass:
        return EarthdataCredentials(
            username=env_user, password=env_pass, source="env:EARTHDATA_USERNAME/EARTHDATA_PASSWORD"
        )

    file_name = (cfg.get("auth") or {}).get("credentials_file")
    if not file_name:
        return EarthdataCredentials(source="none")
    path = ROOT / file_name
    if not path.exists():
        return EarthdataCredentials(source=f"file-missing:{file_name}")

    lines = [ln.strip() for ln in path.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    pairs: dict[str, str] = {}
    for line in lines:
        match = _KEY_VALUE.match(line)
        if match:
            pairs[match.group(1).strip().lower()] = match.group(2).strip()

    token = pairs.get("token") or pairs.get("earthdata_token")
    user = pairs.get("username") or pairs.get("user") or pairs.get("login") or pairs.get("earthdata_username")
    password = pairs.get("password") or pairs.get("earthdata_password")
    source = f"file:{file_name}"
    if token:
        return EarthdataCredentials(token=token, source=source)
    if user and password:
        return EarthdataCredentials(username=user, password=password, source=source)
    if len(lines) == 1:
        return EarthdataCredentials(token=lines[0], source=source)
    if len(lines) == 2:
        return EarthdataCredentials(username=lines[0], password=lines[1], source=source)
    return EarthdataCredentials(source=f"file-unparsed:{file_name}")


def earthdata_session(creds: EarthdataCredentials):
    """Готовит сессию asf_search с авторизацией Earthdata (заголовок Bearer или логин/пароль)."""
    import asf_search

    session = asf_search.ASFSession()
    if creds.token:
        session.auth_with_token(creds.token)
    elif creds.username and creds.password:
        session.auth_with_creds(creds.username, creds.password)
    else:
        raise RuntimeError(
            "Нет учётных данных NASA Earthdata: задайте EARTHDATA_TOKEN или файл earthdata.txt"
        )
    return session


# ---------------------------------------------------------------- время

def parse_utc(value) -> dt.datetime:
    """ISO-строка времени (2026-12-02T16:58:49Z или без Z) -> datetime в UTC."""
    if isinstance(value, dt.datetime):
        moment = value
    else:
        moment = dt.datetime.fromisoformat(str(value).strip().replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=dt.timezone.utc)
    return moment.astimezone(dt.timezone.utc)


def fmt_utc(moment: dt.datetime) -> str:
    return moment.astimezone(dt.timezone.utc).strftime("%d.%m.%Y %H:%M:%S UTC")


def fmt_local(moment: dt.datetime, tz_name: str = LOCAL_TZ_NAME) -> str:
    """Местное время Перми: '02.12.2026 21:58 (UTC+05)'."""
    local = moment.astimezone(ZoneInfo(tz_name))
    return local.strftime("%d.%m.%Y %H:%M") + f" (UTC{local.strftime('%z')[:3]})"


# ---------------------------------------------------------------- метаданные и лог

def load_inventory() -> dict:
    if INVENTORY_FILE.exists():
        return json.loads(INVENTORY_FILE.read_text(encoding="utf-8"))
    return {}


def save_inventory(inventory: dict) -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    INVENTORY_FILE.write_text(json.dumps(inventory, ensure_ascii=False, indent=2), encoding="utf-8")


def add_warning(inventory: dict, message: str) -> None:
    inventory.setdefault("warnings", [])
    if message not in inventory["warnings"]:
        inventory["warnings"].append(message)


def setup_logging(name: str) -> logging.Logger:
    """Логгер с выводом в консоль и в data/logs/<name>.log."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)
    file_handler = logging.FileHandler(LOG_DIR / f"{name}.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    return logger
