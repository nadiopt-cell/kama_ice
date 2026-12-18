"""Обработка исходных данных в слои карты ледостава (ТЗ s2_s1_nisar.md, раздел 4).

Входы (после fetch_data.py):
  data/raw/sentinel2/*_10m.tif, *_20m.tif  - окна каналов Sentinel-2 по AOI
  data/raw/sentinel1/*.zip                 - SAFE-архивы Sentinel-1 GRD
  data/raw/nisar/*.h5                      - NISAR GCOV (HDF5)
  data/auxiliary/water_mask.geojson               - маска воды (OpenStreetMap)
Выходы:
  data/layers/*.tif                        - слои на единой сетке EPSG:32640, 10 м
  data/metadata/layers.json                - реестр слоёв для build_map.py
  output/preview_*.png                     - превью для проверки совмещения слоёв

Слои: маска воды; Sentinel-2 True Color, Ice/Snow False Color, NDWI, NDSI;
Sentinel-1 VV (дБ), VH (дБ), Dual-Pol RGB; NISAR HH/HV (дБ), Dual-Pol RGB;
Fusion - композит «оптика + радар». Если данных какого-то сенсора нет, остальные
слои строятся, а в реестр добавляется предупреждение.

Запуск из корня проекта:
    .venv\\Scripts\\python.exe scripts\\process_layers.py
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window
from scipy import ndimage

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import kama_common as kc  # noqa: E402

# Классы SCL, которые считаются недостоверными: нет данных, дефектные пиксели,
# тени облаков, облака (разной вероятности), перистые облака.
SCL_INVALID = (0, 1, 3, 8, 9, 10)
# Границы контрастного растяжения, % (ТЗ: 2-98 %).
STRETCH = (2.0, 98.0)
S2_BANDS_10M = ("B02", "B03", "B04", "B08")
SAR_FLOOR_DB = -35.0  # нижняя граница шкалы радарных слоёв для отображения


# ---------------------------------------------------------------- общие функции

def overlap_slices(src_transform, src_shape, dst_transform, dst_shape):
    """Срезы перекрытия двух растров с одинаковой проекцией и шагом пикселя: (src_rows, src_cols, dst_rows, dst_cols)."""
    res = dst_transform.a
    sx0, sy0 = src_transform.c, src_transform.f
    sx1, sy1 = sx0 + res * src_shape[1], sy0 - res * src_shape[0]
    dx0, dy0 = dst_transform.c, dst_transform.f
    dx1, dy1 = dx0 + res * dst_shape[1], dy0 - res * dst_shape[0]
    x0, x1 = max(sx0, dx0), min(sx1, dx1)
    y0, y1 = min(sy0, dy0), max(sy1, dy1)  # y убывает вниз: y0 - верхняя граница
    if x1 <= x0 or y0 <= y1:
        return None
    to_slice = lambda origin, start, end: slice(int(round((start - origin) / res)), int(round((end - origin) / res)))  # noqa: E731
    src_rows = slice(int(round((sy0 - y0) / res)), int(round((sy0 - y1) / res)))
    return (
        src_rows,
        to_slice(sx0, x0, x1),
        slice(int(round((dy0 - y0) / res)), int(round((dy0 - y1) / res))),
        to_slice(dx0, x0, x1),
    )


def align_20m_to_10m(arr20: np.ndarray, tf20, tf10, shape10) -> np.ndarray:
    """Переносит массив с шагом 20 м на сетку 10 м (повторение пикселей 2x2) с учётом сдвига начал."""
    up = np.repeat(np.repeat(arr20, 2, axis=0), 2, axis=1)
    row_off = int(round((tf10.f - tf20.f) / 10.0))
    col_off = int(round((tf20.c - tf10.c) / 10.0))
    out = np.zeros(shape10, dtype=arr20.dtype)
    dst_r, dst_c = max(row_off, 0), max(col_off, 0)
    src_r, src_c = max(-row_off, 0), max(-col_off, 0)
    height = min(shape10[0] - dst_r, up.shape[0] - src_r)
    width = min(shape10[1] - dst_c, up.shape[1] - src_c)
    if height > 0 and width > 0:
        out[dst_r:dst_r + height, dst_c:dst_c + width] = up[src_r:src_r + height, src_c:src_c + width]
    return out


def stretch_bounds(values: np.ndarray, region: np.ndarray) -> tuple[float, float]:
    """Нижняя и верхняя границы контрастного растяжения (процентили STRETCH по области region)."""
    sel = values[region & np.isfinite(values)]
    if sel.size > 1_000_000:
        sel = np.random.default_rng(0).choice(sel, 1_000_000, replace=False)
    if sel.size < 10:
        return 0.0, 1.0
    lo, hi = np.percentile(sel, STRETCH)
    if not np.isfinite(lo) or hi - lo < 1e-6:
        lo, hi = float(np.nanmin(sel)), float(np.nanmax(sel)) + 1e-6
    return float(lo), float(hi)


def to_uint8(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0) * 255.0
    out = np.where(np.isfinite(scaled), scaled, 0.0).astype("uint8")
    return out


def write_rgb(path: Path, rgb: np.ndarray, grid: dict, descriptions: list[str]) -> None:
    """Записывает RGB-композит (uint8, 3 канала) на единой сетке."""
    with rasterio.open(
        path, "w", driver="GTiff", height=grid["height"], width=grid["width"], count=3,
        dtype="uint8", crs=grid["crs"], transform=grid["transform"], compress="deflate",
        predictor=2, tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER",
    ) as dst:
        for index in range(3):
            dst.write(rgb[index], index + 1)
            if index < len(descriptions):
                dst.set_band_description(index + 1, descriptions[index])


def write_float(path: Path, array: np.ndarray, grid: dict, nodata=np.nan) -> None:
    """Записывает одноканальный float32-растр (NaN = нет данных)."""
    with rasterio.open(
        path, "w", driver="GTiff", height=grid["height"], width=grid["width"], count=1,
        dtype="float32", crs=grid["crs"], transform=grid["transform"], nodata=nodata,
        compress="deflate", predictor=3, tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER",
    ) as dst:
        dst.write(array.astype("float32"), 1)


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Расширяет бинарную маску на заданное число пикселей (для зоны интереса растяжения)."""
    if pixels <= 0:
        return mask.astype(bool)
    structure = np.ones((5, 5), dtype=bool)
    return ndimage.binary_dilation(mask.astype(bool), structure=structure, iterations=max(1, pixels // 2))


def save_preview(path: Path, rgb: np.ndarray, grid: dict, title: str, contour: np.ndarray | None = None,
                 factor: int = 8) -> None:
    """Уменьшенное превью (output/preview_*.png) с контуром маски воды для визуальной проверки."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    height, width = grid["height"], grid["width"]
    h2, w2 = height // factor * factor, width // factor * factor
    small = np.nan_to_num(rgb[:, :h2, :w2], nan=0.0).astype("float32")
    small = small.reshape(3, h2 // factor, factor, w2 // factor, factor).mean(axis=(2, 4))
    tf = grid["transform"]
    extent = [tf.c / 1000.0, (tf.c + tf.a * w2) / 1000.0, (tf.f - tf.a * h2) / 1000.0, tf.f / 1000.0]
    fig, ax = plt.subplots(figsize=(7.5, 9.0), dpi=110)
    ax.imshow(np.clip(np.moveaxis(small, 0, -1), 0, 255).astype("uint8"), extent=extent, interpolation="nearest")
    if contour is not None:
        c2 = contour[:h2, :w2].reshape(h2 // factor, factor, w2 // factor, factor).mean(axis=(1, 3))
        ax.contour(c2, levels=[0.5], colors="yellow", linewidths=0.6, extent=extent, origin="upper")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("X, км (UTM 40N)", fontsize=8)
    ax.set_ylabel("Y, км (UTM 40N)", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def block_mean(arr: np.ndarray, factor: int) -> np.ndarray:
    h, w = arr.shape
    h2, w2 = h // factor * factor, w // factor * factor
    a = np.nan_to_num(arr[:h2, :w2], nan=0.0).astype("float32")
    return a.reshape(h2 // factor, factor, w2 // factor, factor).mean(axis=(1, 3))


def layer_entry(layer_id: str, title: str, group: str, kind: str, path: Path, description: str, **extra) -> dict:
    entry = {
        "id": layer_id, "title": title, "group": group, "kind": kind,
        "file": str(path.relative_to(kc.ROOT)).replace("\\", "/"), "description": description,
    }
    entry.update(extra)
    return entry


def sensor_dates(inventory: dict, sensor: str) -> list[dict]:
    """Сведения о времени съёмки для панели метаданных."""
    out = []
    for item in inventory.get(sensor, {}).get("items", []):
        out.append({
            "id": item.get("id"), "utc": item.get("datetime_utc_str"), "local": item.get("datetime_local_str"),
            "days_from_target": item.get("days_from_target"), "cloud_cover": item.get("cloud_cover"),
            "coverage": item.get("coverage"),
        })
    return out


# ---------------------------------------------------------------- маска воды

def build_water_mask(cfg: dict, grid: dict, inventory: dict, logger) -> np.ndarray | None:
    """Растеризует полигоны воды OpenStreetMap на единую сетку -> data/layers/water_mask.tif."""
    info = inventory.get("water_mask")
    if not info or not (kc.ROOT / info["file"]).exists():
        logger.warning("Маска воды недоступна: суша на аналитических слоях не скрывается")
        return None
    features = json.loads((kc.ROOT / info["file"]).read_text(encoding="utf-8"))["features"]
    import shapely.geometry

    shapes = []
    for feature in features:
        geometry = shapely.geometry.shape(feature["geometry"])
        projected = transform_geom("EPSG:4326", grid["crs"], geometry.__geo_interface__)
        shapes.append((projected, 1))
    mask = rasterize(shapes, out_shape=(grid["height"], grid["width"]), transform=grid["transform"],
                     fill=0, dtype="uint8", all_touched=False)
    mask = ndimage.binary_opening(mask.astype(bool), structure=np.ones((3, 3), dtype=bool)).astype("uint8")
    with rasterio.open(
        kc.LAYER_DIR / "water_mask.tif", "w", driver="GTiff", height=grid["height"], width=grid["width"],
        count=1, dtype="uint8", crs=grid["crs"], transform=grid["transform"], compress="deflate",
        predictor=2, tiled=True, blockxsize=512, blockysize=512,
    ) as dst:
        dst.write(mask, 1)
    logger.info("Маска воды: %.1f км² (%.1f %% AOI)", mask.sum() * 1e-4, 100.0 * mask.mean())
    return mask


# ---------------------------------------------------------------- Sentinel-2

def date_label(items) -> str:
    """Короткая подпись дат съёмки: '03.12' или '23–25.11'."""
    days = sorted({kc.parse_utc(it.get("datetime_utc")).date() for it in items if it.get("datetime_utc")})
    if not days:
        return ""
    return days[0].strftime("%d.%m") if len(days) == 1 else f"{days[0]:%d.%m}–{days[-1]:%d.%m}"

def process_sentinel2(cfg: dict, grid: dict, inventory: dict, water: np.ndarray | None, logger, layers: list) -> None:
    """Мозаика снимков S2 (перекрытие облаков), True Color, False Color, NDWI, NDSI."""
    items = [it for it in inventory.get("sentinel2", {}).get("items", []) if it.get("files")]
    if not items:
        raise RuntimeError("Нет скачанных снимков Sentinel-2 (запустите fetch_data.py)")
    items.sort(key=lambda it: (abs(it.get("days_from_target") or 0), it.get("cloud_cover") or 0))
    height, width = grid["height"], grid["width"]
    transform = grid["transform"]

    mosaic = np.zeros((4, height, width), dtype="uint16")
    mosaic_b11 = np.zeros((height, width), dtype="uint16")
    tci_mosaic = np.zeros((3, height, width), dtype="uint8")
    filled = np.zeros((height, width), dtype=bool)
    cloud_ok = np.zeros((height, width), dtype=bool)
    tci_filled = np.zeros((height, width), dtype=bool)
    for item in items:
        with rasterio.open(kc.ROOT / item["files"]["20m"]) as src20:
            b11_20 = src20.read(1)
            scl_20 = src20.read(2)
            tf20 = src20.transform
        with rasterio.open(kc.ROOT / item["files"]["10m"]) as src10:
            bands = src10.read()
            tf10 = src10.transform
        invalid = align_20m_to_10m(np.isin(scl_20, SCL_INVALID), tf20, tf10, bands.shape[1:]).astype(bool)
        # мозаика без маски облаков (облака остаются видимыми), но запоминаем чистые пиксели
        valid = bands.max(axis=0) > 0
        overlap = overlap_slices(tf10, bands.shape[1:], transform, (height, width))
        if overlap is None:
            logger.info("Sentinel-2: снимок %s не пересекается с сеткой AOI", item["id"])
            continue
        src_rows, src_cols, dst_rows, dst_cols = overlap
        sub_bands = bands[:, src_rows, src_cols]
        sub_valid = valid[src_rows, src_cols] & ~filled[dst_rows, dst_cols]
        mosaic[:, dst_rows, dst_cols][:, sub_valid] = sub_bands[:, sub_valid]
        mosaic_b11[dst_rows, dst_cols][sub_valid] = align_20m_to_10m(b11_20, tf20, tf10, bands.shape[1:])[src_rows, src_cols][sub_valid]
        filled[dst_rows, dst_cols] |= sub_valid
        cloud_ok[dst_rows, dst_cols][sub_valid] = (~invalid)[src_rows, src_cols][sub_valid]
        tci_file = item.get("files", {}).get("tci")
        if tci_file and (kc.ROOT / tci_file).exists():
            with rasterio.open(kc.ROOT / tci_file) as src_tci:
                tci = src_tci.read()
                tf_tci = src_tci.transform
            if tci.shape[1:] == bands.shape[1:] and tf_tci == tf10:
                tci_sub = tci[:, src_rows, src_cols].copy()
                take = (tci_sub.max(axis=0) > 0) & ~tci_filled[dst_rows, dst_cols]
                tci_mosaic[:, dst_rows, dst_cols][:, take] = tci_sub[:, take]
                tci_filled[dst_rows, dst_cols] |= take
            else:
                logger.warning("Sentinel-2: TCI %s не совпадает по сетке с каналами", item["id"])
            del tci
        logger.info("Sentinel-2: снимок %s добавлен в мозаику (+%.1f %% AOI)", item["id"], 100.0 * sub_valid.mean())
        del bands, valid, invalid

    if not filled.any():
        raise RuntimeError("Мозаика Sentinel-2 пуста")

    # Отражения: L2A с базой обработки 04.00+ = (DN - 1000) / 10000
    reflectance = np.clip((mosaic.astype("float32") - 1000.0) / 10000.0, 0.0, None)
    reflectance[:, ~filled] = np.nan
    swir = np.clip((mosaic_b11.astype("float32") - 1000.0) / 10000.0, 0.0, None)
    swir[~filled] = np.nan
    del mosaic, mosaic_b11
    green = reflectance[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = (green - swir) / (green + swir)
    ndsi[~np.isfinite(ndsi)] = np.nan
    # NDSI: полный (без маски облаков, для карты) и «чистый» (без облаков, для Fusion)
    write_float(kc.LAYER_DIR / "s2_ndsi.tif", ndsi, grid)
    ndsi_clean = ndsi.copy()
    ndsi_clean[~cloud_ok] = np.nan
    write_float(kc.LAYER_DIR / "s2_ndsi_clean.tif", ndsi_clean, grid)

    label = date_label(items)
    if tci_filled.any():
        tci_mosaic[:, ~tci_filled] = 0
        write_rgb(kc.LAYER_DIR / "s2_tci.tif", tci_mosaic, grid, ["TCI R", "TCI G", "TCI B"])
        layers.append(layer_entry("s2_tci", f"TCI (официальный ESA) — {label}", "Sentinel-2", "rgb",
                                  kc.LAYER_DIR / "s2_tci.tif",
                                  "Официальный True Color Image (канал visual ESA) без растяжения и гаммы.",
                                  opacity=1.0, land_alpha=1.0))
        save_preview(kc.ROOT / "output" / "preview_s2_tci.png", tci_mosaic, grid,
                     f"Sentinel-2 TCI — {label}", contour=water)
        layers.append(layer_entry(
            "s2_ndsi", f"NDSI — {label}", "Sentinel-2", "index", kc.LAYER_DIR / "s2_ndsi.tif",
            "NDSI = (B03 - B11) / (B03 + B11): снег и лёд светлые, открытая вода тёмно-синяя. "
            "Облака не маскированы, суша видна.",
            opacity=0.9, land_alpha=1.0, cmap="Blues_r", vmin=-0.3, vmax=1.0))
        logger.info("Sentinel-2: слои TCI и NDSI построены (%s)", label)
    else:
        logger.warning("Sentinel-2: TCI-каналы не найдены, слой TCI не построен")

# ---------------------------------------------------------------- Landsat

LANDSAT_BANDS = ("BLUE", "GREEN", "RED", "SWIR1")


def _landsat_band_on_grid(path: Path, band: int, grid: dict) -> np.ndarray:
    """Переносит канал Landsat L2 (30 м) на единую сетку AOI, 0 — нет данных."""
    from rasterio.warp import Resampling, reproject

    destination = np.zeros((grid["height"], grid["width"]), dtype="uint16")
    with rasterio.open(path) as src:
        reproject(source=src.read(band), destination=destination,
                  src_transform=src.transform, src_crs=src.crs,
                  dst_transform=grid["transform"], dst_crs=grid["crs"],
                  resampling=Resampling.bilinear, src_nodata=0, dst_nodata=0)
    return destination


def process_landsat(cfg: dict, grid: dict, inventory: dict, water: np.ndarray | None, logger, layers: list) -> None:
    """Мозаика Landsat 8/9 L2 по датам: True Color и NDSI (B03 и B06)."""
    items = [it for it in inventory.get("landsat", {}).get("items", []) if it.get("files")]
    if not items:
        raise RuntimeError("Нет скачанных сцен Landsat (запустите fetch_data.py)")
    lcfg = cfg["search"]["landsat"]
    scale = float(lcfg["reflectance_scale"])
    offset = float(lcfg["reflectance_offset"])
    stretch = lcfg.get("true_color_stretch")
    lo, hi = (float(value) for value in stretch) if stretch else (None, None)
    gamma = float(lcfg.get("true_color_gamma", 1.0))
    target = kc.resolve_target_date(cfg)

    items.sort(key=lambda it: (abs(it.get("days_from_target") or 0), it.get("cloud_cover") or 0))
    by_date: dict = {}
    for item in items:
        by_date.setdefault(str(item["datetime_utc"])[:10], []).append(item)
    days = sorted(by_date, key=lambda day: abs((dt.date.fromisoformat(day) - target).days))
    keep = lcfg.get("dates_to_keep")
    if keep:
        days = days[: int(keep)]

    height, width = grid["height"], grid["width"]
    for day in days:
        scenes = by_date[day]
        mosaic = np.zeros((4, height, width), dtype="uint16")
        for item in scenes:
            path = kc.ROOT / item["files"]["sr"]
            for index in range(len(LANDSAT_BANDS)):
                band = _landsat_band_on_grid(path, index + 1, grid)
                take = (band > 0) & (mosaic[index] == 0)
                mosaic[index][take] = band[take]
            logger.info("Landsat: сцена %s (%s) добавлена в мозаику", item["id"], item.get("datetime_utc_str"))
        valid = mosaic.max(axis=0) > 0
        if not valid.any():
            logger.warning("Landsat: мозаика за %s пуста", day)
            continue

        reflectance = np.clip(mosaic.astype("float32") * scale + offset, 0.0, 1.0)
        reflectance[:, ~valid] = np.nan
        blue, green, red, swir = (reflectance[index] for index in range(4))
        rgb = np.zeros((3, height, width), dtype="uint8")
        for index, channel in enumerate((red, green, blue)):
            if lo is None:
                ch_lo, ch_hi = (float(value) for value in np.nanpercentile(channel[valid], [1, 99]))
                if ch_hi - ch_lo < 1e-3:
                    ch_lo, ch_hi = 0.0, 0.2
            else:
                ch_lo, ch_hi = lo, hi
            scaled = np.clip((channel - ch_lo) / max(ch_hi - ch_lo, 1e-6), 0.0, 1.0) ** gamma
            rgb[index] = np.round(np.nan_to_num(scaled, nan=0.0) * 255.0).astype("uint8")
            logger.info("Landsat: %s канал %d — растяжение %.3f..%.3f", day, index + 1, ch_lo, ch_hi)
        with np.errstate(divide="ignore", invalid="ignore"):
            ndsi = (green - swir) / (green + swir)
        ndsi[~np.isfinite(ndsi)] = np.nan

        sid = day.replace("-", "")
        label = date_label(scenes)
        write_rgb(kc.LAYER_DIR / f"landsat_tci_{sid}.tif", rgb, grid, ["Red", "Green", "Blue"])
        write_float(kc.LAYER_DIR / f"landsat_ndsi_{sid}.tif", ndsi, grid)
        layers.append(layer_entry(
            f"landsat_tci_{sid}", f"TCI (Landsat) — {label}", "Landsat", "rgb",
            kc.LAYER_DIR / f"landsat_tci_{sid}.tif",
            "True Color по поверхностному отражению Landsat 8/9 L2 (30 м): процентильное растяжение "
            "1–99 % по каналу, гамма 0.7.",
            opacity=1.0, land_alpha=1.0, zoom_max=12))
        layers.append(layer_entry(
            f"landsat_ndsi_{sid}", f"NDSI (Landsat) — {label}", "Landsat", "index",
            kc.LAYER_DIR / f"landsat_ndsi_{sid}.tif",
            "NDSI = (B03 - B06) / (B03 + B06): снег и лёд светлые, открытая вода тёмно-синяя.",
            opacity=0.9, land_alpha=1.0, cmap="Blues_r", vmin=-0.3, vmax=1.0, zoom_max=12))
        save_preview(kc.ROOT / "output" / f"preview_landsat_tci_{sid}.png", rgb, grid,
                     f"Landsat TCI — {label}", contour=water)
        logger.info("Landsat: слои за %s построены", label)


# ---------------------------------------------------------------- MODIS Aqua (LST)

def _grid_channel(path: Path, grid: dict) -> np.ndarray:
    """Переносит канал MODIS (1 км) на единую сетку AOI без сглаживания."""
    from rasterio.warp import Resampling, reproject

    with rasterio.open(path) as src:
        destination = np.zeros((grid["height"], grid["width"]), dtype=src.dtypes[0])
        reproject(source=src.read(1), destination=destination, src_transform=src.transform,
                  src_crs=src.crs, dst_transform=grid["transform"], dst_crs=grid["crs"],
                  resampling=Resampling.nearest, dst_nodata=0)
    return destination


def process_modis_lst(cfg: dict, grid: dict, inventory: dict, water: np.ndarray | None,
                      logger, layers: list) -> None:
    """Температура поверхности MODIS Aqua (MYD11A1, 1 км): дневной и ночной слои."""
    items = inventory.get("modis", {}).get("items", [])
    if not items:
        raise RuntimeError("Нет скачанных сцен MODIS (запустите fetch_data.py --only modis)")
    for entry in items:
        day = str(entry["date"])
        sid = day.replace("-", "")
        label = dt.date.fromisoformat(day).strftime("%d.%m")
        for kind, suffix, description in (
                ("lst_day", "день", "дневной проход Aqua, около 14:30 местного времени"),
                ("lst_night", "ночь", "ночной проход Aqua, около 01:30 местного времени")):
            acc = np.zeros((grid["height"], grid["width"]), dtype="uint16")
            qc = np.zeros((grid["height"], grid["width"]), dtype="uint8")
            qc_key = "qc_day" if kind == "lst_day" else "qc_night"
            for files in entry.get("files", []):
                data_path = next((name for name in files if name.endswith(f"_{kind}.tif")), None)
                qc_path = next((name for name in files if name.endswith(f"_{qc_key}.tif")), None)
                if data_path is None:
                    continue
                data = _grid_channel(kc.ROOT / data_path, grid)
                take = (data > 0) & (acc == 0)
                acc[take] = data[take]
                if qc_path is not None:
                    qc[take] = _grid_channel(kc.ROOT / qc_path, grid)[take]
            celsius = acc.astype("float32") * 0.02 - 273.15
            valid = (acc > 0) & ((qc & 0b11) <= 1)
            celsius[~valid] = np.nan
            if not valid.any():
                logger.info("MODIS: %s за %s без данных (облака)", suffix, label)
                continue
            short = "day" if kind == "lst_day" else "night"
            path = kc.LAYER_DIR / f"modis_lst_{short}_{sid}.tif"
            write_float(path, celsius, grid)
            layers.append(layer_entry(
                f"modis_lst_{short}_{sid}", f"Температура, {suffix} — {label}", "MODIS Aqua", "single",
                path,
                f"Поверхностная температура MODIS Aqua ({description}), 1 км. Открытая вода теплее, "
                "лёд и заснеженная суша холоднее. Облака вырезаны по QC.",
                opacity=0.85, land_alpha=1.0, cmap="RdYlBu_r", vmin=-25, vmax=5, zoom_max=11))
            logger.info("MODIS: слой %s за %s построен (%.0f %% AOI)", suffix, label, 100 * valid.mean())

# ---------------------------------------------------------------- Sentinel-1

class S1Calibration:
    """Калибровочные константы и шумовые LUT продукта Sentinel-1 GRD (по поляризациям).

    Файлы annotation/calibration/*.xml содержат по одному списку векторов на поляризацию
    (adsHeader + calibrationVectorList / noiseRangeVectorList).
    """

    def __init__(self):
        self.sigma: dict = {}
        self.noise: dict = {}

    def add_calibration(self, xml_bytes: bytes) -> None:
        self.sigma.update(self._parse(xml_bytes, "calibrationVector", "sigmaNought"))

    def add_noise(self, xml_bytes: bytes) -> None:
        self.noise.update(self._parse(xml_bytes, "noiseRangeVector", "noiseRangeLut"))

    @staticmethod
    def _parse(xml_bytes: bytes, vector_tag: str, value_tag: str) -> dict:
        tables: dict = {}
        root = ET.fromstring(xml_bytes)
        polarisation = None
        for child in root:
            tag = child.tag.split("}")[-1]
            if tag == "adsHeader":
                polarisation = (child.findtext("polarisation") or "").strip().upper()
            elif tag == vector_tag + "List":
                vectors = child.findall(vector_tag)
                if not vectors:
                    continue
                lines = np.array([int(v.findtext("line")) for v in vectors], dtype="float64")
                pixel_text = vectors[0].findtext("pixel") or vectors[0].findtext("pixels") or ""
                pixels = np.array([int(p) for p in pixel_text.split()], dtype="int64")
                values = np.stack([np.array(v.findtext(value_tag).split(), dtype="float64") for v in vectors])
                tables[polarisation] = (lines, pixels, values)
        return tables

    @staticmethod
    def _expand(lines: np.ndarray, table: tuple, col_offset: int, width: int) -> np.ndarray:
        """Интерполирует LUT по строкам и столбцам.

        Новый IPF (S1C и новее): sigmaNought/noiseRangeLut заданы на каждый столбец LUT (шаг ~40 px) -
        билинейная интерполяция по строкам и столбцам. Старые продукты: pixels - пары границ
        поддиапазонов (sub-swaths), значения постоянны внутри блока.
        """
        table_lines, pixels, values = table
        n_rows = len(lines)
        if len(table_lines) >= 2:
            idx = np.clip(np.searchsorted(table_lines, lines, side="right") - 1, 0, len(table_lines) - 2)
            l0 = table_lines[idx]
            l1 = table_lines[idx + 1]
            weight = np.clip((lines - l0) / np.maximum(l1 - l0, 1e-9), 0.0, 1.0)
            lut = (1.0 - weight)[:, None] * values[idx] + weight[:, None] * values[idx + 1]
        else:
            lut = np.repeat(values[:1], n_rows, axis=0)
        col_idx = np.arange(col_offset, col_offset + width, dtype="float64")
        if len(pixels) == values.shape[1]:
            j = np.clip(np.searchsorted(pixels, col_idx, side="right") - 1, 0, len(pixels) - 2)
            frac = np.clip((col_idx - pixels[j]) / np.maximum(pixels[j + 1] - pixels[j], 1e-9), 0.0, 1.0)
            out = lut[:, j] * (1.0 - frac)[None, :] + lut[:, j + 1] * frac[None, :]
            return out.astype("float32")
        out = np.full((n_rows, width), np.nan, dtype="float32")
        for k in range(min(values.shape[1], len(pixels) // 2)):
            start, end = int(pixels[2 * k]) - col_offset, int(pixels[2 * k + 1]) - col_offset
            start, end = max(start, 0), min(end, width)
            if end > start:
                out[:, start:end] = lut[:, k:k + 1]
        return out

    def sigma_2d(self, polarisation: str, lines, col_offset: int, width: int) -> np.ndarray:
        return self._expand(lines, self.sigma[polarisation], col_offset, width)

    def noise_2d(self, polarisation: str, lines, col_offset: int, width: int) -> np.ndarray:
        if polarisation not in self.noise:
            return np.zeros((len(lines), width), dtype="float32")
        return self._expand(lines, self.noise[polarisation], col_offset, width)


def read_gcps(annotation_xml: bytes) -> tuple:
    """Геолокационная сетка из аннотации GRD: пиксели, строки, долготы, широты."""
    root = ET.fromstring(annotation_xml)
    pixels, lines, lons, lats = [], [], [], []
    for point in root.findall(".//geolocationGridPoint"):
        pixels.append(int(point.findtext("pixel")))
        lines.append(int(point.findtext("line")))
        lons.append(float(point.findtext("longitude")))
        lats.append(float(point.findtext("latitude")))
    return np.array(pixels, dtype="float64"), np.array(lines, dtype="float64"), np.array(lons), np.array(lats)


def read_polarisations(annotation_xml: bytes, count: int) -> list:
    root = ET.fromstring(annotation_xml)
    text = root.findtext(".//productInformation/polarisations") or ""
    default = ["VV", "VH"] if count >= 2 else ["VV"]
    return (text.split() or default)[:count]


class PolyMap:
    """Полиномиальная связь координат: (x, y) -> (u, v) порядка 2 или 3 (метод наименьших квадратов)."""

    def __init__(self, x, y, u, v, order: int = 2):
        self.order = order
        x, y, u, v = (np.asarray(a, dtype="float64") for a in (x, y, u, v))
        self.x0, self.y0 = float(x.mean()), float(y.mean())
        self.scale = max(float(x.std()), float(y.std()), 1.0)
        design = self._design(x, y)
        self.cu, *_ = np.linalg.lstsq(design, u, rcond=None)
        self.cv, *_ = np.linalg.lstsq(design, v, rcond=None)
        self.rms = float(np.sqrt(np.mean(np.hypot(design @ self.cu - u, design @ self.cv - v) ** 2)))

    def _design(self, x, y):
        a = (np.asarray(x, dtype="float64") - self.x0) / self.scale
        b = (np.asarray(y, dtype="float64") - self.y0) / self.scale
        cols = [np.ones_like(a), a, b, a * a, a * b, b * b]
        if self.order >= 3:
            cols += [a * a * a, a * a * b, a * b * b, b * b * b]
        return np.stack(cols, axis=-1)

    def __call__(self, x, y):
        design = self._design(x, y)
        return design @ self.cu, design @ self.cv


def bilinear_sample(source: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Билинейная выборка из source по дробным индексам; вне массива возвращается NaN."""
    h, w = source.shape
    inside = (rows >= 0) & (cols >= 0) & (rows <= h - 1) & (cols <= w - 1)
    r0 = np.clip(np.floor(rows).astype("int64"), 0, max(h - 2, 0))
    c0 = np.clip(np.floor(cols).astype("int64"), 0, max(w - 2, 0))
    fr = np.clip((rows - r0).astype("float32"), 0.0, 1.0)
    fc = np.clip((cols - c0).astype("float32"), 0.0, 1.0)
    top = source[r0, c0] * (1.0 - fc) + source[r0, c0 + 1] * fc
    bottom = source[r0 + 1, c0] * (1.0 - fc) + source[r0 + 1, c0 + 1] * fc
    out = (top * (1.0 - fr) + bottom * fr).astype("float32")
    out[~inside] = np.nan
    return out


def sar_postprocess(power: np.ndarray) -> np.ndarray:
    """Медианный спекл-фильтр 3x3 (с учётом пропусков) и перевод мощности sigma0 в дБ."""
    finite = np.isfinite(power) & (power > 0)
    if not finite.any():
        return np.full(power.shape, np.nan, dtype="float32")
    filled = np.where(finite, power, float(np.median(power[finite]))).astype("float32")
    smoothed = ndimage.median_filter(filled, size=3)
    out = (10.0 * np.log10(np.maximum(smoothed, 1e-12))).astype("float32")
    out[~finite] = np.nan
    return out


def sar_region(valid: np.ndarray, water: np.ndarray | None) -> np.ndarray:
    """Область для растяжения радарных слоёв: акватория с запасом (или все валидные пиксели)."""
    region = valid.copy()
    if water is not None:
        region &= dilate_mask(water, 20)
    if region.sum() < 1000:
        region = valid
    return region


def dualpol_rgb(co_db: np.ndarray, cross_db: np.ndarray, region: np.ndarray) -> tuple:
    """RGB-композит: R = co-pol, G = cross-pol, B = co-pol - cross-pol (в дБ)."""
    diff = co_db - cross_db
    usable = region & np.isfinite(co_db) & np.isfinite(cross_db)
    bounds = {"co": stretch_bounds(co_db, usable), "cross": stretch_bounds(cross_db, usable),
              "diff": stretch_bounds(diff, usable)}
    rgb = np.stack([to_uint8(co_db, *bounds["co"]), to_uint8(cross_db, *bounds["cross"]),
                    to_uint8(diff, *bounds["diff"])])
    rgb[:, ~usable] = 0
    return rgb, bounds


def resample_to_grid(source: np.ndarray, to_source, grid: dict, accumulator: np.ndarray,
                     row_offset: int, col_offset: int) -> None:
    """Переносит массив из системы координат сенсора на единую сетку (блоками строк), заполняя пропуски."""
    height, width, transform = grid["height"], grid["width"], grid["transform"]
    xs = transform.c + (np.arange(width) + 0.5) * transform.a
    for r0 in range(0, height, 256):
        n = min(256, height - r0)
        ys = transform.f - (np.arange(r0, r0 + n) + 0.5) * transform.a
        gx, gy = np.meshgrid(xs, ys)
        cols_f, rows_f = to_source(gx, gy)
        block = bilinear_sample(source, rows_f - row_offset, cols_f - col_offset)
        target = accumulator[r0:r0 + n]
        update = np.isfinite(block) & ~np.isfinite(target)
        target[update] = block[update]


def _s1_scene_arrays(zip_path: Path, cfg: dict, grid: dict, logger) -> tuple:
    """Калибрует и геокодирует одну сцену GRD; возвращает (co_db, cross_db, co_pol, cross_pol)."""
    height, width = grid["height"], grid["width"]
    aoi_left, aoi_bottom, aoi_right, aoi_top = transform_bounds(
        "EPSG:4326", grid["crs"], *kc.aoi_bbox(cfg), densify_pts=21)
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        measurement_by_pol, annotation_by_pol = {}, {}
        for name in names:
            lower = name.lower()
            match = re.search(r"-(vv|vh|hh|hv)-", lower)
            if not match:
                continue
            pol = match.group(1).upper()
            if "/measurement/" in lower and lower.endswith((".tiff", ".tif")):
                measurement_by_pol[pol] = name
            elif ("/annotation/" in lower and "/calibration/" not in lower and "/rfi/" not in lower
                  and lower.endswith(".xml")):
                annotation_by_pol[pol] = name
        if not measurement_by_pol:
            raise RuntimeError(f"В архиве {zip_path.name} не найдены файлы измерений")
        calibration = [n for n in names if "/annotation/calibration/calibration-" in n]
        noise = [n for n in names if "/annotation/calibration/noise-" in n]
        cal = S1Calibration()
        for name in calibration:
            cal.add_calibration(archive.read(name))
        for name in noise:
            cal.add_noise(archive.read(name))
        pols = list(measurement_by_pol)
        co_pol = next((p for p in ("VV", "HH") if p in measurement_by_pol), pols[0])
        cross_pol = next((p for p in ("VH", "HV") if p in measurement_by_pol), "")
        annotation_xml = archive.read(annotation_by_pol.get(co_pol, next(iter(annotation_by_pol.values()))))

    gcp_pixel, gcp_line, gcp_lon, gcp_lat = read_gcps(annotation_xml)
    gcp_x, gcp_y = (np.asarray(a, dtype="float64") for a in
                    warp_transform("EPSG:4326", grid["crs"], gcp_lon, gcp_lat))
    margin = 40_000.0
    near = ((gcp_x > aoi_left - margin) & (gcp_x < aoi_right + margin)
            & (gcp_y > aoi_bottom - margin) & (gcp_y < aoi_top + margin))
    to_image = (PolyMap(gcp_x[near], gcp_y[near], gcp_pixel[near], gcp_line[near], order=2)
                if near.sum() >= 12 else PolyMap(gcp_x, gcp_y, gcp_pixel, gcp_line, order=3))
    logger.info("Sentinel-1: геометрия GRD аппроксимирована, СКП %.1f м", to_image.rms * 10.0)

    step = 100
    gx, gy = np.meshgrid(np.linspace(aoi_left - 2000, aoi_right + 2000, step),
                         np.linspace(aoi_bottom - 2000, aoi_top + 2000, step))
    px, ln = to_image(gx, gy)
    with rasterio.open("zip://" + zip_path.as_posix() + "!" + measurement_by_pol[co_pol]) as src0:
        col_off = int(max(np.floor(px.min()) - 100, 0))
        col_end = int(min(np.ceil(px.max()) + 100, src0.width))
        row_off = int(max(np.floor(ln.min()) - 100, 0))
        row_end = int(min(np.ceil(ln.max()) + 100, src0.height))
    win_h, win_w = row_end - row_off, col_end - col_off
    if win_h < 2 or win_w < 2:
        raise RuntimeError(f"Сцена {zip_path.name} не пересекается с AOI")
    logger.info("Sentinel-1: окно GRD %d x %d пикселей (10 м), поляризации: %s", win_w, win_h, ", ".join(pols))

    co_acc = np.full((height, width), np.nan, dtype="float32")
    cross_acc = np.full((height, width), np.nan, dtype="float32")
    for pol in [p for p in (co_pol, cross_pol) if p]:
        power = np.full((win_h, win_w), np.nan, dtype="float32")
        with rasterio.open("zip://" + zip_path.as_posix() + "!" + measurement_by_pol[pol]) as src:
            for r0 in range(0, win_h, 256):
                n = min(256, win_h - r0)
                dn = src.read(1, window=Window(col_off, row_off + r0, win_w, n)).astype("float32")
                lines = row_off + r0 + np.arange(n, dtype="float64")
                k = cal.sigma_2d(pol, lines, col_off, win_w)
                noise_lut = cal.noise_2d(pol, lines, col_off, win_w)
                k_sq = np.where(k > 0, k * k, np.nan)
                valid = (dn > 0) & np.isfinite(k_sq)
                power[r0:r0 + n] = np.where(valid, np.maximum(dn ** 2 - noise_lut, 0.0) / k_sq, np.nan)
        resample_to_grid(power, to_image, grid, co_acc if pol == co_pol else cross_acc, row_off, col_off)
        logger.info("Sentinel-1: поляризация %s перенесена на единую сетку", pol)
        del power
    co_db = sar_postprocess(co_acc)
    cross_db = sar_postprocess(cross_acc) if cross_pol else np.full((height, width), np.nan, dtype="float32")
    return co_db, cross_db, co_pol, cross_pol


def process_sentinel1(cfg: dict, grid: dict, inventory: dict, water: np.ndarray | None, logger, layers: list) -> None:
    """Слои Sentinel-1 по каждой дате: VV (дБ), VH (дБ), Dual-Pol RGB; дата в названии и id слоя."""
    items = [it for it in inventory.get("sentinel1", {}).get("items", []) if it.get("downloaded")]
    if not items:
        raise RuntimeError("Нет скачанных сцен Sentinel-1 (запустите fetch_data.py)")
    items.sort(key=lambda it: abs(it.get("days_from_target") or 0))
    for item in items:
        zip_path = kc.ROOT / item["file"]
        moment = kc.parse_utc(item["datetime_utc"])
        sid, label = moment.strftime("%Y%m%d"), moment.strftime("%d.%m")
        logger.info("Sentinel-1: сцена %s (%s)", zip_path.name, kc.fmt_utc(moment))
        co_db, cross_db, co_pol, cross_pol = _s1_scene_arrays(zip_path, cfg, grid, logger)
        valid = np.isfinite(co_db)
        region = sar_region(valid, water)
        co_lo, co_hi = stretch_bounds(co_db, region)
        co_lo = max(co_lo, SAR_FLOOR_DB)
        vv_path = kc.LAYER_DIR / f"s1_vv_db_{sid}.tif"
        write_float(vv_path, co_db, grid)
        layers.append(layer_entry(
            f"s1_vv_db_{sid}", f"{co_pol}, дБ — {label}", "Sentinel-1", "single", vv_path,
            f"sigma0 {co_pol} в дБ после калибровки, удаления шума и медианного фильтра 3x3. "
            "Яркое - рябь на открытой воде (полыньи при ветре) и шероховатый лёд.",
            opacity=0.9, land_alpha=0.0, cmap="gray", vmin=round(co_lo, 1), vmax=round(co_hi, 1)))
        if cross_pol:
            rgb, bounds = dualpol_rgb(co_db, cross_db, region)
            vh_path = kc.LAYER_DIR / f"s1_vh_db_{sid}.tif"
            rgb_path = kc.LAYER_DIR / f"s1_dualpol_rgb_{sid}.tif"
            write_float(vh_path, cross_db, grid)
            write_rgb(rgb_path, rgb, grid, [co_pol, cross_pol, f"{co_pol} - {cross_pol}"])
            layers.append(layer_entry(
                f"s1_vh_db_{sid}", f"{cross_pol}, дБ — {label}", "Sentinel-1", "single", vh_path,
                f"sigma0 {cross_pol} в дБ (кросс-поляризация): объёмное рассеяние в снеге и торосы.",
                opacity=0.9, land_alpha=0.0, cmap="gray",
                vmin=round(bounds["cross"][0], 1), vmax=round(bounds["cross"][1], 1)))
            layers.append(layer_entry(
                f"s1_dualpol_rgb_{sid}", f"Dual-Pol RGB — {label}", "Sentinel-1", "rgb", rgb_path,
                f"R = {co_pol}, G = {cross_pol}, B = {co_pol} - {cross_pol} (дБ).",
                opacity=1.0, land_alpha=0.0))
            save_preview(kc.ROOT / "output" / f"preview_s1_dualpol_{sid}.png", rgb, grid,
                         f"Sentinel-1 Dual-Pol RGB — {label}", contour=water)
        else:
            logger.warning("Sentinel-1: кросс-поляризация недоступна для %s", label)
        logger.info("Sentinel-1: %s — растяжение %s %.1f..%.1f дБ", label, co_pol, co_lo, co_hi)

# ---------------------------------------------------------------- NISAR

def nisar_epsg(grid_group) -> str:
    """Определяет EPSG сетки GCOV: числовой код, строка с зоной UTM или proj-строка."""
    value = grid_group["projection"][()]
    if isinstance(value, np.ndarray):
        value = value.ravel()[0] if value.size else 0
    if isinstance(value, (int, np.integer)):
        return f"EPSG:{int(value)}"
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode("utf-8", errors="ignore")
    text = str(value)
    match = re.search(r"zone\s+(\d+)\s*([NS])", text, flags=re.IGNORECASE)
    if match:
        zone = int(match.group(1))
        return f"EPSG:{32700 + zone if match.group(2).upper() == 'S' else 32600 + zone}"
    match = re.search(r"EPSG:?(\d{4,5})", text)
    if match:
        return f"EPSG:{match.group(1)}"
    return "EPSG:32640"


def index_range(coords: np.ndarray, lo: float, hi: float) -> tuple:
    """Диапазон индексов координатного массива (любого порядка), покрывающий [lo, hi].

    Возвращает (start, end, descending): срез coords[start:end] покрывает диапазон;
    если descending=True, срез идёт в обратном порядке.
    """
    ascending = coords[0] < coords[-1]
    ordered = coords if ascending else coords[::-1]
    start = max(int(np.searchsorted(ordered, lo, side="left")) - 1, 0)
    end = min(int(np.searchsorted(ordered, hi, side="right")) + 1, len(coords))
    if ascending:
        return start, end, False
    return len(coords) - end, len(coords) - start, True


def read_gcov_slab(dataset, rows: tuple, cols: tuple) -> np.ndarray:
    """Читает фрагмент GCOV (вещественная часть) в порядке возрастания x и y."""
    data = np.asarray(dataset[rows[0]:rows[1], cols[0]:cols[1]])
    if np.iscomplexobj(data):
        data = data.real
    data = data.astype("float32")
    if rows[2]:
        data = data[::-1, :]
    if cols[2]:
        data = data[:, ::-1]
    return np.ascontiguousarray(data)


def nisar_noise_floor(h5, freq: str = "frequencyA") -> dict:
    """Медианный шумовой эквивалент обратного рассеяния (NEB) по поляризациям, дБ.

    Если измеренный сигнал выше NEB всего на 2-4 дБ, канал шумовой: яркость на снимке
    отражает не поверхность, а шум приёмника (частый случай для кросс-поляризации).
    """
    base = f"science/LSAR/GCOV/metadata/calibrationInformation/{freq}/noiseEquivalentBackscatter"
    if base not in h5:
        return {}
    result = {}
    for pol in ("HH", "HV", "VV", "VH"):
        if pol not in h5[base]:
            continue
        values = np.asarray(h5[f"{base}/{pol}"], dtype="float32")
        values = values[np.isfinite(values) & (values > 0)]
        if values.size:
            result[pol] = float(10.0 * np.log10(np.median(values)))
    return result


NISAR_NOISE_LIMIT_DB = -18.0  # порог NEB: выше — frequencyA (20 м) шумовой


def choose_nisar_frequency(h5, logger, name: str) -> str:
    """Выбор частотного блока GCOV по шумовому порогу NEB.

    Правило: если в frequencyA (20 м) NEB выше порога, берём frequencyB (80 м),
    когда порог там ниже. Возвращает "frequencyA" или "frequencyB".
    """
    noise_a = nisar_noise_floor(h5, "frequencyA")
    if noise_a:
        logger.info("NISAR: шумовой порог (NEB) frequencyA: %s",
                    ", ".join(f"{pol} {value:.1f} дБ" for pol, value in noise_a.items()))
    if noise_a and max(noise_a.values()) <= NISAR_NOISE_LIMIT_DB:
        return "frequencyA"
    if "science/LSAR/GCOV/grids/frequencyB" in h5:
        noise_b = nisar_noise_floor(h5, "frequencyB")
        if noise_b:
            logger.info("NISAR: шумовой порог (NEB) frequencyB: %s",
                        ", ".join(f"{pol} {value:.1f} дБ" for pol, value in noise_b.items()))
            if not noise_a or max(noise_b.values()) < max(noise_a.values()):
                logger.warning("NISAR: высокий NEB в frequencyA (%s) — беру frequencyB (80 м)",
                               name)
                return "frequencyB"
    if noise_a and max(noise_a.values()) > NISAR_NOISE_LIMIT_DB:
        logger.warning("NISAR: высокий NEB в frequencyA (%s), frequencyB не лучше — оставляю "
                       "frequencyA", name)
    return "frequencyA"


def process_nisar(cfg: dict, grid: dict, inventory: dict, water: np.ndarray | None, logger, layers: list) -> None:
    """Чтение NISAR GCOV по датам: единая сетка, слои HH (дБ), HV (дБ), Dual-Pol RGB на каждый пролёт."""
    import h5py

    items = [it for it in inventory.get("nisar", {}).get("items", []) if it.get("downloaded")]
    if not items:
        raise RuntimeError("Нет скачанных сцен NISAR (запустите fetch_data.py)")
    ncfg = cfg["search"].get("nisar", {})
    keep = int(ncfg.get("dates_to_keep") or 2)
    target = kc.resolve_target_date(cfg)
    by_date: dict = {}
    for item in items:
        by_date.setdefault(str(item["datetime_utc"])[:10], []).append(item)
    days = sorted(by_date, key=lambda day: abs((dt.date.fromisoformat(day) - target).days))[:keep]

    height, width = grid["height"], grid["width"]
    for day in sorted(days):
        scenes = by_date[day]
        sid = day.replace("-", "")
        co_acc = np.full((height, width), np.nan, dtype="float32")
        cross_acc = np.full((height, width), np.nan, dtype="float32")
        pol_names = ["HH", "HV"]

        for item in scenes:
            path = kc.ROOT / item["file"]
            logger.info("NISAR: обработка %s", path.name)
            with h5py.File(path, "r") as h5:
                freq = choose_nisar_frequency(h5, logger, path.name)
                group = h5[f"science/LSAR/GCOV/grids/{freq}"]
                datasets = list(group.keys())
                if "HHHH" in datasets:
                    co_ds, cross_ds, pol_names = "HHHH", "HVHV", ["HH", "HV"]
                elif "VVVV" in datasets:
                    co_ds, cross_ds, pol_names = "VVVV", "HVHV", ["VV", "VH"]
                else:
                    raise RuntimeError(f"В {path.name} нет слоёв HHHH/VVVV: {datasets}")
                crs = nisar_epsg(group)
                x = np.asarray(group["xCoordinates"], dtype="float64")
                y = np.asarray(group["yCoordinates"], dtype="float64")
                aoi_left, aoi_bottom, aoi_right, aoi_top = transform_bounds(
                    "EPSG:4326", crs, *kc.aoi_bbox(cfg), densify_pts=21)
                cols = index_range(x, aoi_left - 2000.0, aoi_right + 2000.0)
                rows = index_range(y, aoi_bottom - 2000.0, aoi_top + 2000.0)
                xs = x[cols[0]:cols[1]]
                ys = y[rows[0]:rows[1]]
                if cols[2]:
                    xs = xs[::-1]
                if rows[2]:
                    ys = ys[::-1]
                co_slab = read_gcov_slab(group[co_ds], rows, cols)
                cross_slab = read_gcov_slab(group[cross_ds], rows, cols)
                logger.info("NISAR: частота %s, сетка %s, шаг %.0f м, фрагмент %d x %d пикселей",
                            freq, crs, float(np.median(np.abs(np.diff(xs)))), co_slab.shape[1],
                            co_slab.shape[0])

            def to_source(gx, gy, xs=xs, ys=ys, crs=crs):
                if crs != grid["crs"]:
                    tx, ty = warp_transform(grid["crs"], crs, gx.ravel().tolist(), gy.ravel().tolist())
                    gx = np.asarray(tx).reshape(gx.shape)
                    gy = np.asarray(ty).reshape(gy.shape)
                cols_f = np.interp(gx.ravel(), xs, np.arange(len(xs), dtype="float64")).reshape(gx.shape)
                rows_f = np.interp(gy.ravel(), ys, np.arange(len(ys), dtype="float64")).reshape(gy.shape)
                return cols_f, rows_f

            co_slab = np.where(np.isfinite(co_slab) & (co_slab > 0), co_slab, np.nan)
            cross_slab = np.where(np.isfinite(cross_slab) & (cross_slab > 0), cross_slab, np.nan)
            resample_to_grid(co_slab, to_source, grid, co_acc, 0, 0)
            resample_to_grid(cross_slab, to_source, grid, cross_acc, 0, 0)
            logger.info("NISAR: сцена %s перенесена на единую сетку", path.name)

        if not np.isfinite(co_acc).any():
            logger.warning("NISAR: сцены за %s не попали на сетку AOI", day)
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            co_db = (10.0 * np.log10(co_acc)).astype("float32")
            cross_db = (10.0 * np.log10(cross_acc)).astype("float32")
        co_db[~np.isfinite(co_db)] = np.nan
        cross_db[~np.isfinite(cross_db)] = np.nan
        valid = np.isfinite(co_db)
        region = sar_region(valid, water)
        co_lo, co_hi = stretch_bounds(co_db, region)
        co_lo = max(co_lo, SAR_FLOOR_DB)
        rgb, bounds = dualpol_rgb(co_db, cross_db, region)
        label = date_label(scenes)
        co_path = kc.LAYER_DIR / f"nisar_hh_db_{sid}.tif"
        cross_path = kc.LAYER_DIR / f"nisar_hv_db_{sid}.tif"
        rgb_path = kc.LAYER_DIR / f"nisar_dualpol_rgb_{sid}.tif"
        write_float(co_path, co_db, grid)
        write_float(cross_path, cross_db, grid)
        write_rgb(rgb_path, rgb, grid, [pol_names[0], pol_names[1], f"{pol_names[0]} - {pol_names[1]}"])
        layers.extend([
            layer_entry(f"nisar_hh_db_{sid}", f"{pol_names[0]}, дБ — {label}", "NISAR", "single", co_path,
                        f"{pol_names[0]} L-диапазон в дБ: «пробивает» сухой снег, выделяет крупные трещины "
                        "и границы ледовых полей.",
                        opacity=0.9, land_alpha=0.0, cmap="gray", vmin=round(co_lo, 1), vmax=round(co_hi, 1)),
            layer_entry(f"nisar_hv_db_{sid}", f"{pol_names[1]}, дБ — {label}", "NISAR", "single", cross_path,
                        f"{pol_names[1]} L-диапазон в дБ (кросс-поляризация): объёмное рассеяние в снежном "
                        "покрове и торосах.",
                        opacity=0.9, land_alpha=0.0, cmap="gray",
                        vmin=round(bounds["cross"][0], 1), vmax=round(bounds["cross"][1], 1)),
            layer_entry(f"nisar_dualpol_rgb_{sid}", f"Dual-Pol RGB — {label}", "NISAR", "rgb", rgb_path,
                        f"R = {pol_names[0]}, G = {pol_names[1]}, B = {pol_names[0]} - {pol_names[1]} (дБ).",
                        opacity=1.0, land_alpha=0.0),
        ])
        save_preview(kc.ROOT / "output" / f"preview_nisar_dualpol_{sid}.png", rgb, grid,
                     f"NISAR Dual-Pol RGB — {label}", contour=water)
        logger.info("NISAR: слои за %s построены (растяжение %s %.1f..%.1f дБ)",
                    label, pol_names[0], co_lo, co_hi)


# ---------------------------------------------------------------- Fusion

def read_float(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1)


def build_fusion(grid: dict, water: np.ndarray | None, logger, layers: list) -> None:
    """Композит «Оптика + Радар»: R = S1 VV, G = NISAR HH, B = NDSI Sentinel-2.

    Если NISAR недоступен, зелёный канал заменяется на VH Sentinel-1; если нет Sentinel-1,
    красный и зелёный берутся из NISAR (HH, HV).
    """
    s1_scenes = sorted(kc.LAYER_DIR.glob("s1_vv_db_2*.tif"))
    s1_vv_path = s1_scenes[-1] if s1_scenes else None
    s1_sid = s1_vv_path.stem.split("_")[-1] if s1_vv_path else ""
    s1_vh_path = kc.LAYER_DIR / f"s1_vh_db_{s1_sid}.tif" if s1_sid else None
    s1_label = dt.datetime.strptime(s1_sid, "%Y%m%d").strftime("%d.%m") if s1_sid else ""
    # NISAR: берём самый свежий слой, который покрывает акваторию не хуже 90 %
    # (у части кадров полоса не доходит до восточной части AOI)
    nisar_hh_path = None
    candidates = sorted(kc.LAYER_DIR.glob("nisar_hh_db_2*.tif"))
    for candidate in reversed(candidates):
        values = read_float(candidate)
        if water is not None and water.any():
            share = float((np.isfinite(values) & water).sum()) / float(water.sum())
        else:
            share = float(np.isfinite(values).mean())
        logger.info("Fusion: NISAR %s — покрытие акватории %.0f %%", candidate.stem, 100 * share)
        if share >= 0.9:
            nisar_hh_path = candidate
            break
    if nisar_hh_path is None and candidates:
        nisar_hh_path = candidates[-1]
    nisar_hv_path = None
    if nisar_hh_path is not None:
        sid = nisar_hh_path.stem.split("_")[-1]
        nisar_hv_path = kc.LAYER_DIR / f"nisar_hv_db_{sid}.tif"
    ndsi_path = kc.LAYER_DIR / "s2_ndsi_clean.tif"
    has_nisar = nisar_hh_path is not None and nisar_hh_path.exists()
    if not ndsi_path.exists() or not ((s1_vv_path is not None and s1_vv_path.exists()) or has_nisar):
        logger.warning("Fusion: не хватает данных (нужны Sentinel-2 и хотя бы один радарный сенсор)")
        return
    ndsi = read_float(ndsi_path)
    if s1_vv_path is not None and s1_vv_path.exists():
        red, red_title = read_float(s1_vv_path), f"Sentinel-1 VV ({s1_label})"
    else:
        red, red_title = read_float(nisar_hh_path), "NISAR HH"
    if has_nisar:
        green, green_title = read_float(nisar_hh_path), "NISAR HH"
    elif s1_vh_path is not None and s1_vh_path.exists():
        green, green_title = read_float(s1_vh_path), f"Sentinel-1 VH ({s1_label})"
    else:
        green, green_title = read_float(nisar_hv_path), "NISAR HV"
    usable = np.isfinite(red) & np.isfinite(green) & np.isfinite(ndsi)
    region = usable.copy()
    if water is not None:
        region &= dilate_mask(water, 20)
    if region.sum() < 1000:
        region = usable
    rgb = np.stack([to_uint8(red, *stretch_bounds(red, region)),
                    to_uint8(green, *stretch_bounds(green, region)),
                    to_uint8(ndsi, *stretch_bounds(ndsi, region))])
    rgb[:, ~usable] = 0
    path = kc.LAYER_DIR / "fusion_optics_sar.tif"
    write_rgb(path, rgb, grid, [red_title, green_title, "Sentinel-2 NDSI"])
    layers.append(layer_entry("fusion_optics_sar", f"Оптика + Радар (Fusion) — S1 {s1_label}", "Fusion", "rgb", path,
                              f"R = {red_title}, G = {green_title}, B = NDSI Sentinel-2: снежный покров "
                              "и подснежная радарная структура в одном слое.", opacity=1.0, land_alpha=0.0))
    save_preview(kc.ROOT / "output" / "preview_fusion.png", rgb, grid,
                 f"Fusion: {red_title} + {green_title} + NDSI", contour=water)
    logger.info("Fusion: R = %s, G = %s, B = NDSI", red_title, green_title)


def save_overview(path: Path, panels: list, grid: dict, water: np.ndarray | None, factor: int = 10) -> None:
    """Сводная проверочная фигура output/preview_overview.png (все построенные слои)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not panels:
        return
    cols = 3
    rows_n = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(6 * cols, 7.4 * rows_n), dpi=90)
    axes = np.atleast_1d(axes).ravel()
    tf = grid["transform"]
    for ax, (title, array, kind) in zip(axes, panels):
        if kind == "rgb":
            small = np.stack([block_mean(array[i], factor) for i in range(3)])
            image = np.clip(np.moveaxis(small, 0, -1), 0, 255).astype("uint8")
        else:
            small = block_mean(array, factor)
            finite = np.isfinite(small)
            lo, hi = np.percentile(small[finite], [2, 98]) if finite.any() else (0.0, 1.0)
            image = np.clip((small - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        h, w = image.shape[:2]
        extent = [tf.c / 1000.0, (tf.c + tf.a * w * factor) / 1000.0,
                  (tf.f - tf.a * h * factor) / 1000.0, tf.f / 1000.0]
        ax.imshow(image, extent=extent, interpolation="nearest")
        if water is not None:
            ax.contour(block_mean(water.astype("float32"), factor), levels=[0.5], colors="yellow",
                       linewidths=0.5, extent=extent, origin="upper")
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=7)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- запуск

def main() -> int:
    parser = argparse.ArgumentParser(description="Построение слоёв карты ледостава из скачанных данных.")
    parser.add_argument("--config", default=None, help="путь к config.yaml (по умолчанию - в корне проекта)")
    parser.add_argument("--only", default=None, help="обработать только сенсоры: s2,landsat,modis,s1,nisar,fusion")
    args = parser.parse_args()
    cfg = kc.load_config(args.config)
    logger = kc.setup_logging("process_layers")
    only = {name.strip().lower() for name in args.only.split(",")} if args.only else None
    grid = kc.master_grid(cfg)
    logger.info("Единая сетка: %s, %d x %d пикселей, шаг %.0f м",
                grid["crs"], grid["width"], grid["height"], grid["transform"].a)
    inventory = kc.load_inventory()
    kc.LAYER_DIR.mkdir(parents=True, exist_ok=True)
    layers: list = []
    failures: list = []

    water = build_water_mask(cfg, grid, inventory, logger)
    stages = (
        ("Sentinel-2", "s2", process_sentinel2), ("Landsat", "landsat", process_landsat),
        ("MODIS Aqua", "modis", process_modis_lst),
        ("Sentinel-1", "s1", process_sentinel1), ("NISAR", "nisar", process_nisar),
    )
    for title, key, function in stages:
        if only is not None and key not in only:
            continue
        try:
            function(cfg, grid, inventory, water, logger, layers)
        except Exception as exc:  # noqa: BLE001 - остальные сенсоры обрабатываются дальше
            logger.exception("%s: слой не построен", title)
            failures.append(f"{title}: {exc}")
    if only is None or "fusion" in only:
        try:
            build_fusion(grid, water, logger, layers)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Fusion: слой не построен")
            failures.append(f"Fusion: {exc}")

    panels = []
    for layer in layers:
        path = kc.ROOT / layer["file"]
        if not path.exists():
            continue
        with rasterio.open(path) as src:
            if layer["kind"] == "rgb":
                panels.append((layer["title"], src.read(), "rgb"))
            elif layer["kind"] == "single":
                panels.append((layer["title"], src.read(1), "single"))
    save_overview(kc.ROOT / "output" / "preview_overview.png", panels, grid, water)

    registry_path = kc.META_DIR / "layers.json"
    if only is not None and registry_path.exists():
        previous = json.loads(registry_path.read_text(encoding="utf-8"))
        new_groups = {layer["group"] for layer in layers}
        kept = [layer for layer in previous.get("layers", []) if layer["group"] not in new_groups]
        layers = layers + kept
        order = {"Sentinel-2": 0, "Landsat": 1, "MODIS Aqua": 2, "Sentinel-1": 3,
                 "NISAR": 4, "Fusion": 5}
        layers.sort(key=lambda layer: order.get(layer["group"], 9))

    available = {group: any(layer["group"] == group for layer in layers)
                 for group in ("Sentinel-2", "Landsat", "MODIS Aqua", "Sentinel-1",
                               "NISAR", "Fusion")}
    registry = {
        "target_date": inventory.get("target_date"),
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "grid": {"crs": grid["crs"], "width": grid["width"], "height": grid["height"],
                 "transform": list(grid["transform"])[:6], "resolution": grid["transform"].a},
        "layers": layers,
        "failures": failures,
        "sensors": {
            "sentinel2": {"available": available["Sentinel-2"], "items": sensor_dates(inventory, "sentinel2")},
            "landsat": {"available": available["Landsat"], "items": sensor_dates(inventory, "landsat")},
            "modis": {"available": available["MODIS Aqua"],
                      "items": [{"id": item["date"], "local": "",
                                 "utc": dt.date.fromisoformat(item["date"]).strftime("%d.%m.%Y")}
                                for item in inventory.get("modis", {}).get("items", [])]},
            "sentinel1": {"available": available["Sentinel-1"], "items": sensor_dates(inventory, "sentinel1")},
            "nisar": {"available": available["NISAR"], "items": sensor_dates(inventory, "nisar")},
        },
    }
    kc.META_DIR.mkdir(parents=True, exist_ok=True)
    (kc.META_DIR / "layers.json").write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Итог: слоёв построено %d, реестр -> %s",
                len(layers), (kc.META_DIR / "layers.json").relative_to(kc.ROOT))
    for layer in layers:
        logger.info("  [%s] %s -> %s", layer["group"], layer["title"], layer["file"])
    for failure in failures:
        logger.error("  не построено: %s", failure)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
