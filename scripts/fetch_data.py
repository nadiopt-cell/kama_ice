"""Поиск и скачивание исходных данных для карты ледостава (ТЗ s2_s1_nisar.md, раздел 3).

Что делает:
1. Sentinel-2 L2A — поиск по STAC (Microsoft Planetary Computer, затем Element84 Earth Search)
   в окне TARGET_DATE +-N дней с облачностью ниже порога (иначе — самый чистый снимок
   с предупреждением). В data/raw/sentinel2/ сохраняются окна каналов B02, B03, B04, B08 (10 м)
   и B11, SCL (20 м), обрезанные по AOI.
2. Sentinel-1 GRD (IW, VV+VH) — поиск и загрузка SAFE-архивов с ASF DAAC (asf_search).
3. NISAR GCOV — поиск и загрузка с ASF DAAC; если сцены в окне +-N дней нет, окно автоматически
   расширяется до +-fallback дней и в метаданные добавляется предупреждение.
4. Маска воды — площади воды из выгрузки OpenStreetMap/Geofabrik (gis_osm_water_a_free_1.shp) -> data/auxiliary/water_mask.geojson;

Результат: data/metadata/inventory.json (выбранные сцены, время съёмки UTC и местное,
предупреждения). Если какой-то источник недоступен, скрипт фиксирует предупреждение
и продолжает работу с остальными.
Учётные данные NASA Earthdata читаются из earthdata.txt (или окружения) и не выводятся.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe scripts\\fetch_data.py                   # все источники
    .venv\\Scripts\\python.exe scripts\\fetch_data.py --only s2,water   # выбранные источники
    .venv\\Scripts\\python.exe scripts\\fetch_data.py --skip-download   # только поиск
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window, from_bounds, intersection as window_intersection

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import kama_common as kc  # noqa: E402

S2_BANDS_10M = ("B02", "B03", "B04", "B08")
S2_BANDS_20M = ("B11", "SCL")
S2_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]")

# Имена коллекций NISAR GCOV в CMR (ASF DAAC) — запасной вариант поиска.
NISAR_SHORT_NAMES = (
    "NISAR_L2_GCOV_BETA_V1",
    "NISAR_L2_GCOV_PROVISIONAL_V1",
    "NISAR_L2_GCOV_V1",
)

# Настройки GDAL для чтения удалённых COG по HTTP: меньше запросов, повторы при сбоях.
COG_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
    "GDAL_HTTP_MAX_RETRY": "6",
    "GDAL_HTTP_RETRY_DELAY": "10",
    "GDAL_HTTP_TIMEOUT": "300",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "20000000",
}


def _pc_modifier(catalog_url: str):
    """Модификатор pystac-client: подписывает ссылки Planetary Computer (SAS-токен)."""
    if "planetarycomputer" not in catalog_url:
        return None
    import planetary_computer

    def modifier(obj) -> None:
        planetary_computer.sign_inplace(obj)

    return modifier

def _window_bounds(start: dt.date, days: int) -> tuple[dt.date, dt.date]:
    return start - dt.timedelta(days=days), start + dt.timedelta(days=days)


# ------------------------------------------------------------------ Sentinel-2

def _read_aoi_window(src: rasterio.io.DatasetReader, bbox) -> tuple[np.ndarray, dict]:
    """Читает из открытого растра фрагмент, попадающий в AOI (bbox WGS84)."""
    left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
    window = from_bounds(left, bottom, right, top, transform=src.transform)
    window = window_intersection(window, Window(0, 0, src.width, src.height))
    window = window.round_lengths(op="floor").round_offsets(op="floor")
    if window.width < 1 or window.height < 1:
        raise RuntimeError("AOI не пересекается с растром")
    data = src.read(1, window=window)
    profile = src.profile.copy()
    profile.update(transform=src.window_transform(window), width=int(window.width), height=int(window.height))
    return data, profile


def _read_aoi_window_rgb(src, bbox) -> tuple:
    """Читает из трёхканального растра фрагмент, попадающий в AOI (bbox WGS84)."""
    left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
    window = from_bounds(left, bottom, right, top, transform=src.transform)
    window = window_intersection(window, Window(0, 0, src.width, src.height))
    window = window.round_lengths(op="floor").round_offsets(op="floor")
    if window.width < 1 or window.height < 1:
        raise RuntimeError("AOI не пересекается с растром")
    data = src.read(window=window)
    profile = src.profile.copy()
    profile.update(transform=src.window_transform(window), width=int(window.width), height=int(window.height))
    return data, profile

def _open_cog(href: str):
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            return rasterio.open(href)
        except Exception as exc:  # noqa: BLE001 - повторяем при любых сбоях сети
            last_error = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Не удалось открыть {href.split('?')[0]}: {last_error}")


def download_s2_item(rec: dict, bbox, out_dir: Path, logger) -> dict:
    """Вырезает каналы снимка S2 по AOI (10 м и 20 м) и официальный TCI (канал visual).

    TCI сохраняется как есть, без растяжения и гаммы, — для сравнения с публикацией.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    item = rec["item"]
    item_id = S2_SAFE_ID.sub("_", item.id)
    path_10 = out_dir / f"{item_id}_10m.tif"
    path_20 = out_dir / f"{item_id}_20m.tif"
    path_tci = out_dir / f"{item_id}_tci.tif"
    files = {
        "10m": str(path_10.relative_to(kc.ROOT)).replace("\\", "/"),
        "20m": str(path_20.relative_to(kc.ROOT)).replace("\\", "/"),
        "tci": str(path_tci.relative_to(kc.ROOT)).replace("\\", "/"),
    }

    if path_10.exists() and path_20.exists():
        logger.info("Sentinel-2: %s каналы уже скачаны", item.id)
    else:
        stacks: dict[str, list] = {"10m": [], "20m": []}
        profiles: dict[str, dict] = {}
        for res_key, bands in (("10m", S2_BANDS_10M), ("20m", S2_BANDS_20M)):
            for band in bands:
                asset = item.assets.get(band)
                if asset is None:
                    raise RuntimeError(f"У снимка {item.id} нет канала {band}")
                with rasterio.Env(**COG_ENV):
                    with _open_cog(getattr(asset, "href", None) or asset.get("href")) as src:
                        data, profile = _read_aoi_window(src, bbox)
                if res_key not in profiles:
                    profiles[res_key] = profile
                elif (profile["height"], profile["width"]) != (
                    profiles[res_key]["height"], profiles[res_key]["width"]
                ):
                    raise RuntimeError(f"У снимка {item.id} каналы разного размера: {band}")
                stacks[res_key].append(data.astype("uint16"))
                logger.info("Sentinel-2: %s канал %s — %dx%d пикселей", item.id, band, profile["width"], profile["height"])
        for res_key, bands in (("10m", S2_BANDS_10M), ("20m", S2_BANDS_20M)):
            path = path_10 if res_key == "10m" else path_20
            profile = profiles[res_key]
            profile.update(count=len(bands), dtype="uint16", compress="deflate", predictor=2,
                           tiled=True, blockxsize=512, blockysize=512, nodata=0, BIGTIFF="IF_SAFER")
            with rasterio.open(path, "w", **profile) as dst:
                for index, band in enumerate(bands, start=1):
                    dst.write(stacks[res_key][index - 1], index)
                    dst.set_band_description(index, band)

    visual = item.assets.get("visual")
    if visual is None:
        logger.warning("Sentinel-2: у снимка %s нет канала visual (TCI)", item.id)
    elif path_tci.exists():
        logger.info("Sentinel-2: %s TCI уже скачан", item.id)
    else:
        with rasterio.Env(**COG_ENV):
            with _open_cog(getattr(visual, "href", None) or visual.get("href")) as src:
                data, profile = _read_aoi_window_rgb(src, bbox)
        profile.update(count=3, dtype="uint8", compress="deflate", predictor=2,
                       tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER")
        profile.pop("nodata", None)
        with rasterio.open(path_tci, "w", **profile) as dst:
            dst.write(data)
            dst.set_band_description(1, "TCI_R")
            dst.set_band_description(2, "TCI_G")
            dst.set_band_description(3, "TCI_B")
        logger.info("Sentinel-2: %s TCI (официальный) — %dx%d пикселей", item.id, profile["width"], profile["height"])
    return files

def fetch_sentinel2(cfg: dict, target: dt.date, logger, inventory: dict, download: bool) -> None:
    """Поиск снимков Sentinel-2 L2A по STAC и (если download) вырезание каналов по AOI."""
    s2cfg = cfg["search"]["sentinel2"]
    inventory["warnings"] = [w for w in inventory.get("warnings", []) if not w.startswith("Sentinel-2")]
    bbox = kc.aoi_bbox(cfg)
    windows = [(int(s2cfg["window_days"]), False)]
    if s2cfg.get("fallback_window_days"):
        windows.append((int(s2cfg["fallback_window_days"]), True))

    items, source, used_window, fallback = [], None, None, False
    for window, is_fallback in windows:
        date_from, date_to = _window_bounds(target, window)
        for url in s2cfg["stac_urls"]:
            try:
                from pystac_client import Client

                client = Client.open(url, timeout=120, modifier=_pc_modifier(url))
                search = client.search(
                    collections=[s2cfg["collection"]],
                    bbox=list(bbox),
                    datetime=f"{date_from}T00:00:00Z/{date_to}T23:59:59Z",
                    max_items=500,
                )
                found = list(search.items())
            except Exception as exc:  # noqa: BLE001 - пробуем следующий каталог
                logger.warning("Sentinel-2: каталог %s недоступен: %s", url, exc)
                continue
            logger.info("Sentinel-2: %s — сцен в окне +- %d дн.: %d", url, window, len(found))
            if found:
                items, source, used_window, fallback = found, url, window, is_fallback
                break
        if items:
            break
    if not items:
        raise RuntimeError("Sentinel-2: ни один STAC-каталог не вернул сцен за окно поиска")

    max_cloud = float(s2cfg["max_cloud_cover"])
    per_tile: dict[str, list] = {}
    for item in items:
        props = item.properties or {}
        tile = props.get("s2:mgrs_tile") or str(props.get("grid:code", "")).replace("MGRS-", "")
        tile = tile or item.id.split("_")[0]
        per_tile.setdefault(str(tile), []).append({
            "id": item.id,
            "datetime": kc.parse_utc(item.datetime or props["datetime"]),
            "cloud": float(props.get("eo:cloud_cover", 100.0)),
            "platform": props.get("platform") or props.get("constellation"),
            "tile": str(tile),
            "item": item,
        })

    selected: list[dict] = []
    for tile in sorted(per_tile):
        records = per_tile[tile]
        clean = [r for r in records if r["cloud"] <= max_cloud]
        if clean:
            clean.sort(key=lambda r: (abs((r["datetime"].date() - target).days), r["cloud"]))
            chosen = clean[: int(s2cfg.get("max_items_per_tile", 3))]
        else:
            records.sort(key=lambda r: r["cloud"])
            chosen = records[:1]
            best = chosen[0]
            message = (f"Sentinel-2, тайл {tile}: снимков с облачностью < {max_cloud:g} % нет, "
                       f"взят самый чистый ({best['cloud']:.0f} % от {best['datetime']:%d.%m.%Y}).")
            logger.warning(message)
            kc.add_warning(inventory, message)
        selected.extend(chosen)

    if fallback:
        message = (f"Sentinel-2: за окно +- {windows[0][0]} дн. снимков нет, окно расширено "
                   f"до +- {used_window} дн.")
        logger.warning(message)
        kc.add_warning(inventory, message)

    public = []
    for rec in selected:
        entry = {
            "id": rec["id"], "tile": rec["tile"], "cloud_cover": round(rec["cloud"], 2),
            "platform": rec["platform"], "datetime_utc": rec["datetime"].isoformat(),
            "datetime_utc_str": kc.fmt_utc(rec["datetime"]), "datetime_local_str": kc.fmt_local(rec["datetime"]),
            "days_from_target": (rec["datetime"].date() - target).days,
        }
        if download:
            entry["files"] = download_s2_item(rec, bbox, kc.RAW_DIR / "sentinel2", logger)
        public.append(entry)
        logger.info("Sentinel-2: выбран %s (%s, облачность %.1f %%)", rec["id"], entry["datetime_utc_str"], rec["cloud"])

    inventory["sentinel2"] = {
        "source": source, "window_days": used_window, "fallback_used": fallback,
        "n_found": len(items), "items": public,
    }

# ------------------------------------------------------------------ Landsat

LANDSAT_ASSETS = (("BLUE", "blue"), ("GREEN", "green"), ("RED", "red"), ("SWIR1", "swir16"))


def download_landsat_item(rec: dict, bbox, out_dir: Path, logger) -> dict:
    """Вырезает каналы Landsat L2 (blue, green, red, swir16) по AOI в один 4-канальный GeoTIFF."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{rec['id']}_sr.tif"
    files = {"sr": str(path.relative_to(kc.ROOT)).replace("\\\\", "/")}
    if path.exists() and path.stat().st_size > 10_000:
        logger.info("Landsat: %s уже скачан", rec["id"])
        return files
    item = rec["item"]
    stacks: list = []
    profile = None
    for name, asset_key in LANDSAT_ASSETS:
        asset = item.assets.get(asset_key)
        if asset is None:
            raise RuntimeError(f"У сцены {item.id} нет канала {asset_key}")
        with rasterio.Env(**COG_ENV):
            with _open_cog(getattr(asset, "href", None) or asset.get("href")) as src:
                data, src_profile = _read_aoi_window(src, bbox)
        if profile is None:
            profile = src_profile
        elif data.shape != stacks[0].shape:
            raise RuntimeError(f"У сцены {item.id} каналы разного размера: {asset_key}")
        stacks.append(data.astype("uint16"))
        logger.info("Landsat: %s канал %s — %dx%d пикселей", item.id, name, data.shape[1], data.shape[0])
    profile.update(count=len(stacks), dtype="uint16", compress="deflate", predictor=2,
                   tiled=True, blockxsize=512, blockysize=512, nodata=0, BIGTIFF="IF_SAFER")
    with rasterio.open(path, "w", **profile) as dst:
        for index, (name, _) in enumerate(LANDSAT_ASSETS, start=1):
            dst.write(stacks[index - 1], index)
            dst.set_band_description(index, name)
    return files


def fetch_landsat(cfg: dict, target: dt.date, logger, inventory: dict, download: bool) -> None:
    """Поиск снимков Landsat 8/9 L2 по STAC и (если download) вырезание каналов по AOI."""
    import shapely.geometry

    lcfg = cfg["search"]["landsat"]
    inventory["warnings"] = [w for w in inventory.get("warnings", []) if not w.startswith("Landsat")]
    bbox = kc.aoi_bbox(cfg)
    aoi = shapely.geometry.box(*bbox)
    windows = [(int(lcfg["window_days"]), False)]
    if lcfg.get("fallback_window_days"):
        windows.append((int(lcfg["fallback_window_days"]), True))

    items, used_window, fallback = [], None, False
    for window, is_fallback in windows:
        date_from, date_to = _window_bounds(target, window)
        from pystac_client import Client

        client = Client.open(lcfg["stac_url"], timeout=120, modifier=_pc_modifier(lcfg["stac_url"]))
        search = client.search(collections=[lcfg["collection"]], bbox=list(bbox),
                               datetime=f"{date_from}T00:00:00Z/{date_to}T23:59:59Z", max_items=500)
        items = list(search.items())
        logger.info("Landsat: сцен в окне +- %d дн.: %d", window, len(items))
        if items:
            used_window, fallback = window, is_fallback
            break
    if not items:
        raise RuntimeError("Landsat: за окно поиска сцен нет")

    max_cloud = float(lcfg["max_cloud_cover"])
    clean = []
    for item in items:
        props = item.properties or {}
        try:
            geometry = shapely.geometry.shape(item.geometry)
            coverage = float(geometry.intersection(aoi).area / aoi.area) if geometry.is_valid else 0.0
        except Exception:  # noqa: BLE001
            coverage = 0.0
        moment = kc.parse_utc(item.datetime or props["datetime"])
        clean.append({
            "item": item, "id": item.id, "tile": f"{props.get('landsat:wrs_path') or ''}/"
                                                 f"{props.get('landsat:wrs_row') or ''}",
            "datetime": moment, "cloud": float(props.get("eo:cloud_cover", 100.0)),
            "platform": props.get("platform"), "coverage": coverage,
        })

    usable = [r for r in clean if r["cloud"] <= max_cloud and r["coverage"] >= 0.02]
    if not usable:
        best = min(clean, key=lambda r: r["cloud"])
        message = (f"Landsat: сцен с облачностью < {max_cloud:g} % нет, "
                   f"самая чистая — {best['cloud']:.0f} % от {best['datetime']:%d.%m.%Y}.")
        logger.warning(message)
        kc.add_warning(inventory, message)
        usable = [best]

    by_date: dict = {}
    for rec in usable:
        by_date.setdefault(rec["datetime"].date(), []).append(rec)
    keep = lcfg.get("dates_to_keep")
    ordered_days = sorted(by_date, key=lambda day: abs((day - target).days))
    if keep:
        ordered_days = ordered_days[: int(keep)]
    selected: list[dict] = []
    for day in ordered_days:
        scenes = sorted(by_date[day], key=lambda r: (r["cloud"], -r["coverage"]))
        chosen = scenes[: int(lcfg.get("max_items_per_date", 3))]
        if chosen[0]["coverage"] < 0.5 and len(scenes) > 1:
            logger.info("Landsat: %s — AOI покрыт несколькими сценами, берём %d", day, len(chosen))
        selected.extend(chosen)

    if fallback:
        message = (f"Landsat: за окно +- {windows[0][0]} дн. сцен нет, окно расширено до "
                   f"+- {used_window} дн. (у Collection 2 L2 задержка публикации 1-3 недели).")
        logger.warning(message)
        kc.add_warning(inventory, message)

    public = []
    for rec in selected:
        entry = {
            "id": rec["id"], "tile": rec["tile"], "cloud_cover": round(rec["cloud"], 2),
            "platform": rec["platform"], "coverage": round(rec["coverage"], 3),
            "datetime_utc": rec["datetime"].isoformat(), "datetime_utc_str": kc.fmt_utc(rec["datetime"]),
            "datetime_local_str": kc.fmt_local(rec["datetime"]),
            "days_from_target": (rec["datetime"].date() - target).days,
        }
        if download:
            entry["files"] = download_landsat_item(rec, bbox, kc.RAW_DIR / "landsat", logger)
        public.append(entry)
        logger.info("Landsat: выбран %s (%s, облачность %.1f %%)", rec["id"], entry["datetime_utc_str"], rec["cloud"])

    inventory["landsat"] = {
        "source": lcfg["stac_url"], "window_days": used_window, "fallback_used": fallback,
        "n_found": len(items), "items": public,
    }


# ------------------------------------------------------------------ MODIS (Aqua LST)

MODIS_ASSETS = (("lst_day", "LST_Day_1km"), ("lst_night", "LST_Night_1km"),
                ("qc_day", "QC_Day"), ("qc_night", "QC_Night"))


def download_modis_item(day: str, item, bbox, out_dir: Path, logger) -> list[str]:
    """Вырезает по AOI слои LST (день/ночь) и QC одного тайла MODIS; возвращает пути."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tile = item.id.split(".")[2] if len(item.id.split(".")) > 2 else item.id
    paths = []
    for key, asset_name in MODIS_ASSETS:
        target = out_dir / f"{day}_{tile}_{key}.tif"
        paths.append(str(target.relative_to(kc.ROOT)).replace("\\", "/"))
        if target.exists() and target.stat().st_size > 500:
            continue
        asset = item.assets.get(asset_name)
        if asset is None:
            raise RuntimeError(f"У сцены {item.id} нет канала {asset_name}")
        with rasterio.Env(**COG_ENV):
            with _open_cog(getattr(asset, "href", None) or asset.get("href")) as src:
                data, profile = _read_aoi_window(src, bbox)
        profile.update(count=1, compress="deflate", predictor=2, tiled=True,
                       blockxsize=256, blockysize=256)
        with rasterio.open(target, "w", **profile) as dst:
            dst.write(data, 1)
        logger.info("MODIS: %s — %dx%d", target.name, profile["width"], profile["height"])
    return paths


def fetch_modis(cfg: dict, target: dt.date, logger, inventory: dict, download: bool) -> None:
    """Скачивание LST MODIS Aqua за даты из конфига (ежедневно на карту не тянем)."""
    mcfg = cfg["search"]["modis"]
    inventory["warnings"] = [w for w in inventory.get("warnings", []) if not w.startswith("MODIS")]
    bbox = kc.aoi_bbox(cfg)
    dates = [str(day) for day in (mcfg.get("dates") or [target.isoformat()])]
    from pystac_client import Client

    client = Client.open(mcfg["stac_url"], timeout=120, modifier=_pc_modifier(mcfg["stac_url"]))
    public = []
    for day in dates:
        items = list(client.search(collections=[mcfg["collection"]], bbox=list(bbox),
                                   datetime=f"{day}/{day}", max_items=50).items())
        if not items:
            message = f"MODIS: за {day} сцен над AOI нет"
            logger.warning(message)
            kc.add_warning(inventory, message)
            continue
        entry = {"date": day, "scenes": [item.id for item in items], "files": []}
        if download:
            for item in items:
                entry["files"].append(download_modis_item(day, item, bbox, kc.RAW_DIR / "modis", logger))
        public.append(entry)
        logger.info("MODIS: %s — тайлов %d", day, len(items))
    inventory["modis"] = {"source": mcfg["collection"], "items": public}

# ------------------------------------------------------------------ ASF (S1, NISAR)

def _has_polarization(product, pol: str) -> bool:
    value = str((product.properties or {}).get("polarization", ""))
    return pol in re.split(r"[+\s,]+", value)


def _select_covering(products, bbox, target: dt.date, max_scenes: int = 3) -> list[dict]:
    """Выбирает ближайшие к целевой дате сцены, покрывающие AOI (при необходимости несколько)."""
    import shapely.geometry

    aoi = shapely.geometry.box(*bbox)
    scored = []
    for product in products:
        props = product.properties or {}
        moment = kc.parse_utc(props.get("startTime") or props.get("sceneDate") or props.get("processingDate"))
        try:
            geometry = shapely.geometry.shape(product.geometry)
            coverage = float(geometry.intersection(aoi).area / aoi.area) if geometry.is_valid else 0.0
        except Exception:  # noqa: BLE001
            coverage = 0.0
        scored.append({"product": product, "datetime": moment, "coverage": coverage,
                       "distance": abs((moment.date() - target).days)})
    full = [r for r in scored if r["coverage"] >= 0.9]
    if full:
        return [min(full, key=lambda r: r["distance"])]
    scored.sort(key=lambda r: (r["distance"], -r["coverage"]))
    chosen, remaining = [], aoi
    for rec in scored:
        if len(chosen) >= max_scenes or remaining.area / aoi.area < 0.01:
            break
        chosen.append(rec)
        remaining = remaining.difference(shapely.geometry.shape(rec["product"].geometry))
    return chosen


def _select_dates(products, bbox, target: dt.date, keep: int) -> list:
    """Выбирает по одной ближайшей сцене на каждую дату (до `keep` дат), покрывающих AOI."""
    import shapely.geometry

    aoi = shapely.geometry.box(*bbox)
    by_date: dict = {}
    for product in products:
        props = product.properties or {}
        moment = kc.parse_utc(props.get("startTime") or props.get("sceneDate") or props.get("processingDate"))
        try:
            geometry = shapely.geometry.shape(product.geometry)
            coverage = float(geometry.intersection(aoi).area / aoi.area) if geometry.is_valid else 0.0
        except Exception:  # noqa: BLE001
            coverage = 0.0
        record = {"product": product, "datetime": moment, "coverage": coverage,
                  "distance": abs((moment.date() - target).days)}
        day = moment.date()
        if day not in by_date or coverage > by_date[day]["coverage"]:
            by_date[day] = record
    ordered = sorted(by_date.values(), key=lambda rec: (rec["distance"], -rec["coverage"]))
    full = [rec for rec in ordered if rec["coverage"] >= 0.9]
    return full[:keep] if full else ordered[:1]

def _expected_bytes(props: dict, file_name: str) -> int | None:
    """Ожидаемый размер файла: точный из CMR (bytes по имени) или оценка по sizeMB."""
    entries = props.get("bytes")
    if isinstance(entries, dict):
        info = entries.get(file_name)
        if isinstance(info, dict) and info.get("bytes"):
            return int(info["bytes"])
    size_mb = props.get("sizeMB")
    if size_mb:
        return int(float(size_mb) * 1_000_000)
    return None


def _download_products(records: list[dict], folder: Path, session, logger) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for rec in records:
        props = rec["product"].properties or {}
        file_name = props.get("fileName") or Path(str(props.get("url", "")).split("?")[0]).name
        path = folder / file_name
        rec["file"] = str(path.relative_to(kc.ROOT)).replace("\\", "/")
        expected = _expected_bytes(props, file_name)
        rec["size_mb"] = round(expected / 1_000_000) if expected else props.get("sizeMB")
        if path.exists():
            size = path.stat().st_size
            if expected is None and size > 1_000_000:
                logger.info("Уже скачан: %s", rec["file"])
                rec["downloaded"] = True
                continue
            if expected is not None and size == expected:
                logger.info("Уже скачан: %s (%d байт)", rec["file"], size)
                rec["downloaded"] = True
                continue
            logger.warning("Файл %s неполный (%d из %d байт) — удаляю и качаю заново",
                           rec["file"], size, expected)
            path.unlink()
        if rec["size_mb"] is None:
            try:
                head = session.head(str(props.get("url")), allow_redirects=True, timeout=60)
                length = head.headers.get("Content-Length")
                if length:
                    rec["size_mb"] = round(int(length) / 1_000_000)
            except Exception:  # noqa: BLE001 - размер не критичен
                pass
        logger.info("Загружается %s (%s МБ) -> %s", file_name, rec["size_mb"], folder)
        rec["product"].download(path=str(folder), session=session)
        rec["downloaded"] = path.exists()
        if not rec["downloaded"]:
            raise RuntimeError(f"Файл {file_name} не сохранился в {folder}")
        if expected is not None and path.stat().st_size != expected:
            raise RuntimeError(f"Файл {file_name} скачан не полностью: "
                               f"{path.stat().st_size} из {expected} байт")


def _public_record(rec: dict) -> dict:
    props = rec["product"].properties or {}
    return {
        "id": props.get("fileID") or props.get("fileName"),
        "file": rec.get("file"), "size_mb": rec.get("size_mb"), "downloaded": bool(rec.get("downloaded", False)),
        "datetime_utc": rec["datetime"].isoformat(), "datetime_utc_str": kc.fmt_utc(rec["datetime"]),
        "datetime_local_str": kc.fmt_local(rec["datetime"]),
        "days_from_target": rec["distance"],
        "coverage": round(rec.get("coverage", 0.0), 3),
        "flight_direction": props.get("flightDirection"), "orbit": props.get("relativeOrbit"),
        "polarization": props.get("polarization"), "beam_mode": props.get("beamModeType"),
    }


def fetch_sentinel1(cfg: dict, target: dt.date, logger, inventory: dict, session, download: bool) -> None:
    """Поиск и загрузка Sentinel-1 GRD (IW, VV+VH) с ASF DAAC."""
    import asf_search

    s1cfg = cfg["search"]["sentinel1"]
    inventory["warnings"] = [w for w in inventory.get("warnings", []) if not w.startswith("Sentinel-1")]
    bbox = kc.aoi_bbox(cfg)
    wkt = kc.bbox_polygon_wkt(bbox)
    windows = [(int(s1cfg["window_days"]), False)]
    if s1cfg.get("fallback_window_days"):
        windows.append((int(s1cfg["fallback_window_days"]), True))

    keep = max(1, int(s1cfg.get("dates_to_keep", 1)))
    found, used_window, fallback = [], None, False
    primary_dates: set = set()
    for window, is_fallback in windows:
        date_from, date_to = _window_bounds(target, window)
        results = asf_search.search(
            platform=list(s1cfg["platform"]), processingLevel=s1cfg["product_type"],
            beamMode=s1cfg["beam_mode"], intersectsWith=wkt,
            start=dt.datetime.combine(date_from, dt.time.min),
            end=dt.datetime.combine(date_to, dt.time.max), session=session,
        )
        dates = {kc.parse_utc(p.properties.get("startTime")).date() for p in results} if results else set()
        logger.info("Sentinel-1: сцен в окне +- %d дн.: %d (дат: %d)", window, len(results), len(dates))
        if results:
            found, used_window = list(results), window
        if not is_fallback:
            primary_dates = dates
        if len(dates) >= keep:
            break
    if not found:
        raise RuntimeError("Sentinel-1: сцены GRD не найдены в окнах поиска")

    dual = [p for p in found if _has_polarization(p, "VV") and _has_polarization(p, "VH")]
    if dual:
        found = dual
    else:
        found = [p for p in found if _has_polarization(p, "VV")]
        message = "Sentinel-1: нет сцен с VV+VH, используются снимки только с VV (Dual-Pol RGB недоступен)."
        logger.warning(message)
        kc.add_warning(inventory, message)
    if not found:
        raise RuntimeError("Sentinel-1: нет сцен с поляризацией VV")

    fallback = not primary_dates
    if fallback:
        message = (f"Sentinel-1: за окно +- {windows[0][0]} дн. сцен нет, окно расширено до +- {used_window} дн.")
        logger.warning(message)
        kc.add_warning(inventory, message)

    chosen = _select_dates(found, bbox, target, keep)
    if download:
        _download_products(chosen, kc.RAW_DIR / "sentinel1", session, logger)
    for rec in chosen:
        logger.info("Sentinel-1: выбран %s (%s, покрытие AOI %.0f %%)",
                    rec["product"].properties.get("fileName"), kc.fmt_utc(rec["datetime"]),
                    100 * rec["coverage"])
    inventory["sentinel1"] = {
        "window_days": used_window, "fallback_used": fallback, "n_found": len(found),
        "items": [_public_record(r) for r in chosen],
    }


def fetch_nisar(cfg: dict, target: dt.date, logger, inventory: dict, session, download: bool) -> None:
    """Поиск и загрузка NISAR GCOV с ASF DAAC; при отсутствии сцены окно расширяется (ТЗ, раздел 3)."""
    import asf_search

    ncfg = cfg["search"]["nisar"]
    inventory["warnings"] = [w for w in inventory.get("warnings", []) if not w.startswith("NISAR")]
    wkt = kc.bbox_polygon_wkt(kc.aoi_bbox(cfg))
    found, used_window, fallback = [], None, False
    for window, is_fallback in ((int(ncfg["window_days"]), False), (int(ncfg["fallback_window_days"]), True)):
        date_from, date_to = _window_bounds(target, window)
        start = dt.datetime.combine(date_from, dt.time.min)
        end = dt.datetime.combine(date_to, dt.time.max)
        for kwargs in (
            {"dataset": "NISAR", "processingLevel": ncfg["product_type"]},
            {"dataset": asf_search.constants.DATASET.NISAR_SCIENCE_PRODUCTS, "processingLevel": ncfg["product_type"]},
            {"shortName": list(NISAR_SHORT_NAMES)},
        ):
            try:
                results = list(asf_search.search(intersectsWith=wkt, start=start, end=end, session=session, **kwargs))
            except Exception as exc:  # noqa: BLE001 - пробуем следующий вариант запроса
                logger.warning("NISAR: запрос %s не удался: %s", list(kwargs), exc)
                continue
            logger.info("NISAR GCOV: окно +- %d дн., запрос %s — сцен: %d", window, list(kwargs), len(results))
            if results:
                found = results
                break
        if found:
            used_window, fallback = window, is_fallback
            break
    if not found:
        raise RuntimeError(f"NISAR: сцены GCOV не найдены даже в окне +- {ncfg['fallback_window_days']} дн.")

    if fallback:
        message = (f"NISAR: за окно +- {int(ncfg['window_days'])} дн. сцены на AOI нет, поиск расширен "
                   f"до +- {used_window} дн. — дата снимка отличается от целевой.")
        logger.warning(message)
        kc.add_warning(inventory, message)

    # Группируем по датам: на карте каждый пролёт отдельным слоем (dates_to_keep)
    by_date: dict = {}
    for product in found:
        props = product.properties or {}
        moment = kc.parse_utc(props.get("startTime") or props.get("processingDate"))
        by_date.setdefault(moment.date(), []).append(product)
    keep = int(ncfg.get("dates_to_keep") or 2)
    days = sorted(by_date, key=lambda day: abs((day - target).days))[:keep]
    chosen: list[dict] = []
    for day in sorted(days):
        chosen.extend(_select_covering(by_date[day], kc.aoi_bbox(cfg), target))
    logger.info("NISAR: дат в окне %d, выбрано %d (сцен %d)", len(by_date), len(days), len(chosen))

    if download:
        _download_products(chosen, kc.RAW_DIR / "nisar", session, logger)
    for rec in chosen:
        logger.info("NISAR: выбран %s (%s)", rec["product"].properties.get("fileName"), kc.fmt_utc(rec["datetime"]))
    inventory["nisar"] = {
        "window_days": used_window, "fallback_used": fallback, "n_found": len(found),
        "items": [_public_record(r) for r in chosen],
    }


# ------------------------------------------------------------------ маска воды (OSM)

def _area_km2(geometry) -> float:
    """Приближённая площадь полигона в км² (равнопромежуточная проекция на широте объекта)."""
    minx, miny, maxx, maxy = geometry.bounds
    kx = 111.32 * math.cos(math.radians((miny + maxy) / 2))
    ky = 110.57
    return float(geometry.area * kx * ky)


def _only_polygons(geometry) -> list:
    """Рекурсивно отбирает из геометрии только полигоны (GeometryCollection -> Polygon/MultiPolygon)."""
    if geometry is None or geometry.is_empty:
        return []
    kind = geometry.geom_type
    if kind == "Polygon":
        return [geometry]
    if kind == "MultiPolygon":
        return list(geometry.geoms)
    if kind == "GeometryCollection":
        result = []
        for part in geometry.geoms:
            result.extend(_only_polygons(part))
        return result
    return []

def load_osm_shapefile_water(paths, bbox, min_area_km2: float, logger):
    """Площади воды из локальных выгрузок Geofabrik (gis_osm_water_a_free_1.shp).

    Читает shapefile потоково (pyshp), отбирает объекты, пересекающие AOI, и возвращает GeoJSON-фичи.
    """
    import shapefile
    import shapely.geometry

    minx, miny, maxx, maxy = bbox
    features = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = kc.ROOT / path
        if not path.exists():
            logger.warning("OSM (Geofabrik): файл не найден: %s", path)
            continue
        reader = shapefile.Reader(str(path), encoding="utf-8")
        field_names = [field[0] for field in reader.fields[1:]]
        kept = 0
        for shape_record in reader.iterShapeRecords():
            shape = shape_record.shape
            if shape.shapeType == 0:
                continue
            box = shape.bbox
            if box[2] < minx or box[0] > maxx or box[3] < miny or box[1] > maxy:
                continue
            try:
                geometry = shapely.geometry.shape(shape.__geo_interface__)
            except Exception:  # noqa: BLE001 - битые объекты пропускаем
                continue
            if geometry.is_empty:
                continue
            if not geometry.is_valid:
                geometry = geometry.buffer(0)
            if geometry.is_empty:
                continue
            area = _area_km2(geometry)
            if area < min_area_km2:
                continue
            record = shape_record.record
            values = record.as_dict() if hasattr(record, "as_dict") else dict(zip(field_names, record))
            features.append({
                "type": "Feature",
                "properties": {"name": values.get("name") or None, "fclass": values.get("fclass"),
                               "osm": values.get("osm_id"), "area_km2": round(area, 2)},
                "geometry": geometry.__geo_interface__,
            })
            kept += 1
        logger.info("OSM (Geofabrik): %s - полигонов воды в AOI: %d", path.name, kept)
    return features or None

def fetch_jrc_water(cfg: dict, logger, min_area_km2: float):
    """Запасной источник маски воды: JRC Global Surface Water (occurrence >= 50 %, тайл 50E_50N).

    Возвращает список GeoJSON-фич или None. Файл скачивается в data/auxiliary (без авторизации).
    """
    from rasterio.features import shapes as raster_shapes
    import shapely.geometry
    from shapely.ops import unary_union

    minx, miny, maxx, maxy = kc.aoi_bbox(cfg)
    url = "https://storage.googleapis.com/global-surface-water/downloads/occurrence/occurrence_50E_50N.tif"
    kc.AUX_DIR.mkdir(parents=True, exist_ok=True)
    dest = kc.AUX_DIR / "jrc_gsw_occurrence_50E_50N.tif"
    if not dest.exists():
        response = requests.get(url, timeout=240)
        response.raise_for_status()
        dest.write_bytes(response.content)
    with rasterio.open(dest) as src:
        data = src.read(1)
        transform = src.transform
        crs = src.crs
    water = ((data >= 50) & (data <= 100))
    polygons = []
    for geometry, value in raster_shapes(water.astype("uint8"), mask=water, transform=transform):
        if value == 1:
            polygons.append(shapely.geometry.shape(geometry))
    if not polygons:
        return None
    merged = unary_union(polygons)
    aoi = shapely.geometry.box(minx, miny, maxx, maxy)
    merged = merged.intersection(aoi)
    features = []
    for polygon in _only_polygons(merged):
        projected = transform_geom(crs, "EPSG:4326", polygon)
        shape = shapely.geometry.shape(projected)
        area = _area_km2(shape)
        if area < min_area_km2:
            continue
        features.append({"type": "Feature", "properties": {"name": None, "source": "JRC GSW",
                                                           "area_km2": round(area, 2)}, "geometry": shape.__geo_interface__})
    logger.info("JRC GSW: полигонов воды: %d", len(features))
    return features or None


def fetch_water_mask(cfg: dict, logger, inventory: dict) -> None:
    """Маска воды по AOI -> data/auxiliary/water_mask.geojson.

    Основной источник - площади воды из выгрузки Geofabrik (gis_osm_water_a_free_1.shp, OSM);
    запасной - JRC Global Surface Water (occurrence >= 50 %).
    """
    minx, miny, maxx, maxy = kc.aoi_bbox(cfg)
    min_area = float(cfg["search"]["water_mask"]["min_area_km2"])
    features = None
    source = ""
    osm_files = (cfg["search"]["water_mask"].get("osm_shapefiles") or [])
    if osm_files:
        features = load_osm_shapefile_water(osm_files, (minx, miny, maxx, maxy), min_area, logger)
        source = "OpenStreetMap (Geofabrik, gis_osm_water_a_free_1)"
    if not features:
        logger.warning("Локальный экстракт OSM не задан - маска воды из JRC Global Surface Water")
        features = fetch_jrc_water(cfg, logger, min_area)
        source = "JRC Global Surface Water (occurrence >= 50 %)"
    if not features:
        raise RuntimeError("Маска воды не получена ни из OSM, ни из JRC GSW")
    kc.AUX_DIR.mkdir(parents=True, exist_ok=True)
    path = kc.AUX_DIR / "water_mask.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False), encoding="utf-8")
    inventory["water_mask"] = {
        "source": source, "file": str(path.relative_to(kc.ROOT)).replace("\\", "/"),
        "n_polygons": len(features), "area_km2": round(sum(f["properties"]["area_km2"] for f in features), 1),
        "names": sorted({f["properties"].get("name") for f in features if f["properties"].get("name")}),
    }
    logger.info("Маска воды сохранена: %s (%d полигонов, источник: %s)", path.relative_to(kc.ROOT), len(features), source)

# ------------------------------------------------------------------ запуск

def main() -> int:
    parser = argparse.ArgumentParser(description="Поиск и скачивание данных S2, S1, NISAR и маски воды.")
    parser.add_argument("--only", default="s2,s1,nisar,landsat,modis,water", help="источники через запятую: s2,s1,nisar,landsat,modis,water")
    parser.add_argument("--skip-download", action="store_true", help="только поиск, без загрузки файлов")
    parser.add_argument("--config", default=None, help="путь к config.yaml (по умолчанию — в корне проекта)")
    args = parser.parse_args()

    cfg = kc.load_config(args.config)
    target = kc.resolve_target_date(cfg)
    logger = kc.setup_logging("fetch_data")
    only = {name.strip().lower() for name in args.only.split(",")}
    logger.info("Целевая дата: %s, источники: %s, загрузка: %s",
                target.isoformat(), ", ".join(sorted(only)), "нет" if args.skip_download else "да")

    inventory = kc.load_inventory()
    inventory["target_date"] = target.isoformat()
    inventory["generated_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    inventory.setdefault("warnings", [])
    inventory.pop("errors", None)
    errors: dict[str, str] = {}

    if "s2" in only:
        try:
            fetch_sentinel2(cfg, target, logger, inventory, download=not args.skip_download)
        except Exception as exc:  # noqa: BLE001 - источник необязателен для остальных слоёв
            logger.exception("Sentinel-2: источник недоступен")
            errors["sentinel2"] = str(exc)

    if "modis" in only:
        try:
            fetch_modis(cfg, target, logger, inventory, download=not args.skip_download)
        except Exception as exc:  # noqa: BLE001
            logger.exception("MODIS: источник недоступен")
            errors["modis"] = str(exc)

    if "landsat" in only:
        try:
            fetch_landsat(cfg, target, logger, inventory, download=not args.skip_download)
        except Exception as exc:  # noqa: BLE001 - источник необязателен для остальных слоёв
            logger.exception("Landsat: источник недоступен")
            errors["landsat"] = str(exc)

    session = None
    if {"s1", "nisar"} & only:
        creds = kc.load_earthdata_credentials(cfg)
        if creds.available:
            session = kc.earthdata_session(creds)
            logger.info("Авторизация Earthdata: учётные данные из %s", creds.source)
        else:
            message = "Нет учётных данных NASA Earthdata — Sentinel-1 и NISAR пропущены."
            logger.error(message)
            errors["auth"] = message

    if "s1" in only and session is not None:
        try:
            fetch_sentinel1(cfg, target, logger, inventory, session, download=not args.skip_download)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Sentinel-1: источник недоступен")
            errors["sentinel1"] = str(exc)

    if "nisar" in only and session is not None:
        try:
            fetch_nisar(cfg, target, logger, inventory, session, download=not args.skip_download)
        except Exception as exc:  # noqa: BLE001
            logger.exception("NISAR: источник недоступен")
            errors["nisar"] = str(exc)

    if "water" in only:
        try:
            fetch_water_mask(cfg, logger, inventory)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Маска воды недоступна")
            errors["water_mask"] = str(exc)

    if errors:
        inventory["errors"] = errors
    kc.save_inventory(inventory)

    logger.info("Итог: инвентарий -> %s", kc.INVENTORY_FILE.relative_to(kc.ROOT))
    for key in ("sentinel2", "sentinel1", "nisar", "landsat", "modis", "water_mask"):
        if key in inventory:
            count = len(inventory[key].get("items", [])) if "items" in inventory[key] else inventory[key].get("n_polygons")
            logger.info("  %s: %s объектов", key, count)
    for key, message in errors.items():
        logger.error("  %s: %s", key, message)
    return 0


if __name__ == "__main__":
    sys.exit(main())
