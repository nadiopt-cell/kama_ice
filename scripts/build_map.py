"""Генерация интерактивной карты ледостава kama_ice_map.html (ТЗ s2_s1_nisar.md, раздел 5).

Что делает:
1. Готовит RGBA-версии слоёв (data/layers/_rgba/<id>.tif, EPSG:32640): цвет + альфа-канал,
   где акватория непрозрачна, а суша скрыта или полупрозрачна (параметр land_alpha в реестре слоёв).
2. Нарезает тайлы Web Mercator (EPSG:3857) в data/tiles/<id>/<z>/<x>/<y>.webp: WebP легче PNG
   в 5-10 раз при том же виде (для слоёв с tile_format: png остаётся PNG).
3. Собирает HTML на folium/Leaflet: подложки OpenStreetMap, Esri World Imagery, CartoDB DarkMatter;
   слои, сгруппированные по сенсорам (Sentinel-2, Sentinel-1, NISAR, Fusion, Опасные зоны);
   шторка сравнения (Split-Map); слайдер прозрачности; панель метаданных съёмки (UTC и время Перми);
   ключевые локации с описанием рисков; закреплённый баннер-дисклеймер безопасности.

Запуск из корня проекта (после process_layers.py):
    .venv\\Scripts\\python.exe scripts\\build_map.py [--zoom-max 13] [--skip-tiles]
Открыть kama_ice_map.html в браузере. Подложки и библиотека Leaflet загружаются из интернета,
спутниковые слои читаются из локальной папки data/tiles.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import kama_common as kc  # noqa: E402

TILE_SIZE = 256
ZOOM_MIN = 9
ZOOM_MAX_DEFAULT = 13  # нативное разрешение 10 м примерно соответствует zoom 13 на широте 58°
DISCLAIMER = ("⚠️ ВНИМАНИЕ: Спутниковые снимки (включая радарные) НЕ позволяют определить толщину "
              "тонкого льда и безопасность выхода на него. Гладкий чёрный лёд и штилевая полынья "
              "на радаре могут выглядеть одинаково.")


# ---------------------------------------------------------------- тайлы

def tile_xy(lon: float, lat: float, zoom: int) -> tuple:
    """Дробные координаты тайла для точки WGS84."""
    n = 2.0 ** zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def tile_bounds(zoom: int, x: int, y: int) -> tuple:
    """Границы тайла в WGS84: (left, bottom, right, top)."""
    n = 2.0 ** zoom
    left = x / n * 360.0 - 180.0
    right = (x + 1) / n * 360.0 - 180.0
    top = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    bottom = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    return left, bottom, right, top


def colorize(values: np.ndarray, layer: dict) -> np.ndarray:
    """Одноканальный float-растр -> RGB uint8 по палитре и диапазону из реестра слоя."""
    import matplotlib
    from matplotlib import colormaps

    matplotlib.use("Agg")
    cmap = colormaps[layer.get("cmap", "gray")]
    vmin, vmax = float(layer["vmin"]), float(layer["vmax"])
    norm = np.clip((np.nan_to_num(values, nan=vmin) - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    rgba = cmap(norm)
    rgb = (rgba[..., :3] * 255.0 + 0.5).astype("uint8")
    rgb[~np.isfinite(values)] = 0
    return np.moveaxis(rgb, -1, 0)


def render_rgba(layer: dict, water: np.ndarray | None, logger) -> Path:
    """Слой -> RGBA GeoTIFF с обзорами (пиксели вне валидных данных прозрачны, суша - по land_alpha)."""
    out_dir = kc.LAYER_DIR / "_rgba"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{layer['id']}.tif"
    source = kc.ROOT / layer["file"]
    if out_path.exists() and source.exists() and out_path.stat().st_mtime >= source.stat().st_mtime:
        return out_path
    with rasterio.open(kc.ROOT / layer["file"]) as src:
        if layer["kind"] == "rgb":
            rgb = src.read()
            valid = rgb.max(axis=0) > 0
        else:
            values = src.read(1)
            valid = np.isfinite(values)
            rgb = colorize(values, layer)
    land_alpha = int(round(255 * float(layer.get("land_alpha", 0.0))))
    on_water = water.astype(bool) if water is not None else np.ones(valid.shape, dtype=bool)
    if layer.get("keep_black_on_water"):
        # чёрная вода - осознанный элемент слоя (False Color: открытая вода чёрная по ТЗ)
        valid = valid | on_water
    alpha = np.where(valid, np.where(on_water, 255, land_alpha), 0).astype("uint8")
    rgba = np.concatenate([rgb, alpha[None, :, :]], axis=0)
    height, width = rgba.shape[1:]
    with rasterio.open(
        out_path, "w", driver="GTiff", height=height, width=width, count=4, dtype="uint8",
        crs=src.crs, transform=src.transform, compress="deflate", predictor=2, tiled=True,
        blockxsize=512, blockysize=512,
    ) as dst:
        dst.write(rgba)
        dst.build_overviews([2, 4, 8, 16, 32, 64], Resampling.average)
    logger.info("RGBA: %s (%.1f %% пикселей непрозрачны)", out_path.name, 100.0 * (alpha > 0).mean())
    return out_path


def tile_extension(layer: dict) -> str:
    """Расширение тайлов слоя: WebP по умолчанию, PNG при tile_format: png."""
    return ".png" if layer.get("tile_format") == "png" else ".webp"


def generate_tiles(layer: dict, bbox: tuple, zoom_min: int, zoom_max: int, logger) -> int:
    """Нарезает тайлы слоя (Web Mercator) в data/tiles/<id>/; возвращает число тайлов."""
    out_dir = kc.TILE_DIR / layer["id"]
    out_dir.mkdir(parents=True, exist_ok=True)
    zoom_max = int(layer.get("zoom_max") or zoom_max)
    extension = tile_extension(layer)
    quality = int(layer.get("tile_quality") or (88 if layer.get("kind") == "rgb" else 92))
    left, bottom, right, top = bbox
    count = 0
    with rasterio.open(kc.LAYER_DIR / "_rgba" / f"{layer['id']}.tif") as src:
        for zoom in range(zoom_min, zoom_max + 1):
            x0f, y0f = tile_xy(left, top, zoom)
            x1f, y1f = tile_xy(right, bottom, zoom)
            for x in range(int(math.floor(x0f)), int(math.floor(x1f)) + 1):
                for y in range(int(math.floor(y0f)), int(math.floor(y1f)) + 1):
                    l, b, r, t = tile_bounds(zoom, x, y)
                    sl, sb, sr, st = transform_bounds("EPSG:4326", src.crs, l, b, r, t, densify_pts=21)
                    window = from_bounds(sl, sb, sr, st, src.transform)
                    data = src.read(window=window, out_shape=(4, TILE_SIZE, TILE_SIZE), boundless=True,
                                    fill_value=0, resampling=Resampling.bilinear)
                    tile_dir = out_dir / str(zoom) / str(x)
                    tile_dir.mkdir(parents=True, exist_ok=True)
                    image = Image.fromarray(np.moveaxis(data, 0, -1), mode="RGBA")
                    if extension == ".webp":
                        image.save(tile_dir / f"{y}{extension}", format="WEBP", quality=quality, method=6)
                    else:
                        image.save(tile_dir / f"{y}{extension}", format="PNG", compress_level=6)
                    count += 1
    logger.info("Тайлы: %s -> %d (zoom %d-%d)", layer["id"], count, zoom_min, zoom_max)
    return count


def gradient_data_uri(cmap_name: str, vmin: float, vmax: float) -> str:
    """Полоска градиента палитры как data:URI (для легенды)."""
    import matplotlib
    from matplotlib import colormaps

    matplotlib.use("Agg")
    strip = colormaps[cmap_name](np.linspace(0.0, 1.0, 256))[None, :, :3]
    image = Image.fromarray((strip * 255 + 0.5).astype("uint8"), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


# ---------------------------------------------------------------- карта

LEVEL_STYLES = {
    "info": ("#1e6fd9", "информация"),
    "warning": ("#e08a00", "осторожно"),
    "danger": ("#c62828", "повышенная опасность"),
}

DISCLAIMER_BANNER = DISCLAIMER

PANEL_HTML = """
<div class="kama-title">Слои и сравнение</div>
<label class="kama-row"><input type="checkbox" id="kama-sbs-on"> Шторка сравнения (Split-Map)</label>
<div class="kama-row"><span>Слева</span><select id="kama-sbs-left"></select></div>
<div class="kama-row"><span>Справа</span><select id="kama-sbs-right"></select></div>
<hr class="kama-hr">
<div class="kama-row"><span>Слой</span><select id="kama-opacity-layer"></select></div>
<div class="kama-row"><span>Прозрачность</span><input type="range" id="kama-opacity" min="0" max="100" value="100"></div>
"""

CSS = """
<style>
.kama-panel { background: rgba(255,255,255,0.96); padding: 8px 10px; border-radius: 6px;
  box-shadow: 0 1px 5px rgba(0,0,0,0.4); font-size: 12px; line-height: 1.45; z-index: 1000; margin: 6px; max-width: 260px; }
.kama-panel .kama-title { font-weight: bold; margin-bottom: 6px; }
.kama-panel .kama-row { display: block; margin: 4px 0; }
.kama-panel select { max-width: 180px; font-size: 12px; }
.kama-panel input[type=range] { width: 90px; vertical-align: middle; }
.kama-panel .kama-hr { border: none; border-top: 1px solid #ccc; margin: 6px 0; }
.kama-banner { position: fixed; top: 8px; left: 50%; transform: translateX(-50%); z-index: 1200;
  max-width: 72%; background: #fff3cd; color: #7a4b00; border: 1px solid #e0a800; border-radius: 6px;
  padding: 6px 12px; font-size: 13px; font-weight: bold; box-shadow: 0 1px 5px rgba(0,0,0,0.3); text-align: center; }
.kama-meta { position: fixed; left: 10px; top: 92px; z-index: 1000; max-width: 330px; max-height: 55vh;
  overflow: auto; background: rgba(255,255,255,0.96); border-radius: 6px; box-shadow: 0 1px 5px rgba(0,0,0,0.4);
  padding: 8px 10px; font-size: 12px; line-height: 1.45; }
.kama-meta h4 { margin: 4px 0; font-size: 13px; }
.kama-meta table { border-collapse: collapse; width: 100%; margin: 4px 0; }
.kama-meta td { padding: 2px 4px; vertical-align: top; }
.kama-meta .kama-warn { color: #a44; }
.kama-meta-toggle { cursor: pointer; user-select: none; }
.kama-legend { font-size: 11px; margin-top: 4px; }
.kama-legend img { width: 100%; height: 10px; border-radius: 2px; margin: 2px 0; display: block; }
.leaflet-control-layers { font-size: 12px; max-height: 70vh; overflow: auto; }
.kama-sites { list-style: none; margin: 4px 0; padding-left: 0; }
.kama-sites li { margin: 3px 0; }
.kama-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 6px;
  vertical-align: 1px; }
.kama-level { color: #666; font-size: 10px; }
</style>
"""

JS_TEMPLATE = """
(function() {
  var map = __MAP__;
  // Панель слоёв: раскрытие по клику, а не по наведению мыши
  setTimeout(function () {
    var layersEl = document.querySelector(".leaflet-control-layers");
    if (!layersEl) { return; }
    (map._controls || []).forEach(function (control) {
      if (!control || !control._container || !control._expand || !control._collapse) { return; }
      if (control._container !== layersEl) { return; }
      control._expand = function () { return this; };
      control._collapse = function () { return this; };
    });
    map.on("click", function () {
      layersEl.classList.remove("leaflet-control-layers-expanded");
    });
    var mapEl = map.getContainer();
    function blockHover(e) {
      if (e.target && e.target.closest && e.target.closest(".leaflet-control-layers")) {
        e.stopPropagation();
      }
    }
    mapEl.addEventListener("mouseover", blockHover, true);
    mapEl.addEventListener("mouseout", blockHover, true);
    layersEl.addEventListener("click", function (e) {
      if (e.target.closest(".leaflet-control-layers-list")) { return; }
      e.preventDefault();
      e.stopPropagation();
      layersEl.classList.toggle("leaflet-control-layers-expanded");
    }, true);
  }, 0);
  var sbs = __SBS__;
  var overlays = __OVERLAYS__;
  var panelHtml = __PANEL_HTML__;
  var LEFT_ID = __LEFT__;
  var RIGHT_ID = __RIGHT__;
  var Control = L.Control.extend({
    options: { position: 'bottomright' },
    onAdd: function (map) {
      var el = L.DomUtil.create('div', 'kama-panel');
      el.innerHTML = panelHtml;
      L.DomEvent.disableClickPropagation(el);
      L.DomEvent.disableScrollPropagation(el);
      return el;
    }
  });
  map.addControl(new Control());
  var leftSel = document.getElementById('kama-sbs-left');
  var rightSel = document.getElementById('kama-sbs-right');
  var opSel = document.getElementById('kama-opacity-layer');
  var opRange = document.getElementById('kama-opacity');
  var onCheck = document.getElementById('kama-sbs-on');
  function option(sel, id, label, selected) {
    var o = document.createElement('option');
    o.value = id; o.textContent = label; if (selected) o.selected = true;
    sel.appendChild(o);
  }
  function layerOf(id) { return overlays[id].layer; }
  function rgbIds() { return Object.keys(overlays).filter(function (id) { return overlays[id].kind === 'rgb'; }); }
  rgbIds().forEach(function (id) {
    option(leftSel, id, overlays[id].name, id === LEFT_ID);
    option(rightSel, id, overlays[id].name, id === RIGHT_ID);
  });
  Object.keys(overlays).forEach(function (id) { option(opSel, id, overlays[id].name, false); });
  function ensureVisible(layer) { if (!map.hasLayer(layer)) map.addLayer(layer); }
  function currentLeft() { return layerOf(leftSel.value); }
  function currentRight() { return layerOf(rightSel.value); }
  function clearClip(layer) {
    if (layer && typeof layer.getContainer === 'function') {
      var container = layer.getContainer();
      if (container) { container.style.clip = ""; }
    }
  }
  function clearAllClips() {
    Object.keys(overlays).forEach(function (id) { clearClip(overlays[id].layer); });
  }
  var savedVisibility = null;
  function setCompare(on) {
    if (on) {
      savedVisibility = {};
      Object.keys(overlays).forEach(function (id) { savedVisibility[id] = map.hasLayer(overlays[id].layer); });
      ensureVisible(currentLeft()); ensureVisible(currentRight());
      sbs.setLeftLayers(currentLeft()); sbs.setRightLayers(currentRight());
      map.addControl(sbs);
    } else {
      map.removeControl(sbs);
      clearAllClips();
      if (savedVisibility) {
        Object.keys(overlays).forEach(function (id) {
          if (!savedVisibility[id] && map.hasLayer(overlays[id].layer)) { map.removeLayer(overlays[id].layer); }
        });
        savedVisibility = null;
      }
    }
  }
  onCheck.addEventListener('change', function () { setCompare(onCheck.checked); });
  leftSel.addEventListener('change', function () { if (onCheck.checked) { sbs.setLeftLayers(currentLeft()); ensureVisible(currentLeft()); } });
  rightSel.addEventListener('change', function () { if (onCheck.checked) { sbs.setRightLayers(currentRight()); ensureVisible(currentRight()); } });
  opSel.addEventListener('change', function () { opRange.value = Math.round((layerOf(opSel.value).options.opacity || 1) * 100); });
  opRange.addEventListener('input', function () { layerOf(opSel.value).setOpacity(opRange.value / 100); });
  try { map.removeControl(sbs); } catch (e) { /* контрол ещё не добавлен */ }
  clearAllClips();
  var meta = document.getElementById('kama-meta-body');
  var toggle = document.querySelector('.kama-meta-toggle');
  if (toggle && meta) toggle.addEventListener('click', function () { meta.style.display = meta.style.display === 'none' ? '' : 'none'; });
})();
"""



def escape_html(text) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def meta_html(registry: dict, inventory: dict, target_date: str, cfg: dict | None = None) -> str:
    """Панель метаданных: время съёмки UTC и местное время Перми, разница дат, предупреждения, легенда."""
    parts = ['<div class="kama-meta" id="kama-meta">',
             '<h4 class="kama-meta-toggle">Метаданные съёмки ▾</h4>', '<div id="kama-meta-body">',
             f"<div><b>Целевая дата:</b> {escape_html(target_date)}</div>",
             "<div>Местное время — Пермь (UTC+5)</div>"]
    sensors = registry.get("sensors", {})
    titles = {"sentinel2": "Sentinel-2 (оптика, 10 м)", "landsat": "Landsat 8/9 (оптика, 30 м)",
              "modis": "MODIS Aqua (тепло, 1 км)",
              "sentinel1": "Sentinel-1 (SAR, C-band)", "nisar": "NISAR (SAR, L-band)"}
    for key, title in titles.items():
        info = sensors.get(key, {})
        parts.append(f"<b>{title}</b>")
        items = info.get("items") or []
        if not info.get("available") or not items:
            parts.append('<div class="kama-warn">нет данных / слой не построен</div>')
            continue
        parts.append("<table>")
        target_day = dt.date.fromisoformat(target_date) if target_date else None
        for item in items[:4]:
            delta = None
            if target_day and item.get("utc"):
                delta = (dt.datetime.strptime(item["utc"][:10], "%d.%m.%Y").date() - target_day).days
            delta_txt = "" if delta is None else f" ({'+' if delta > 0 else ''}{delta} дн.)"
            extra = ""
            if item.get("cloud_cover") is not None:
                extra += f", облачность {item['cloud_cover']:.0f} %"
            name = escape_html(item.get("id") or "")
            parts.append(f"<tr><td>{name}</td></tr>")
            parts.append(f"<tr><td>UTC: {escape_html(item.get('utc') or '—')}{delta_txt}<br>"
                         f"Пермь: {escape_html(item.get('local') or '—')}{extra}</td></tr>")
        parts.append("</table>")
    warnings = list(inventory.get("warnings", [])) + list(registry.get("failures", []))
    if warnings:
        parts.append('<hr class="kama-hr"><b>Предупреждения</b><ul class="kama-warn" style="margin:4px 0; padding-left:16px">')
        for warning in warnings[:12]:
            parts.append(f"<li>{escape_html(warning)}</li>")
        parts.append("</ul>")
    # Легенда одноканальных слоёв
    legend_items = [l for l in registry.get("layers", []) if l["kind"] in ("index", "single")]
    if legend_items:
        parts.append('<hr class="kama-hr"><b>Легенда</b><div class="kama-legend">')
        for layer in legend_items:
            gradient = gradient_data_uri(layer.get("cmap", "gray"), layer["vmin"], layer["vmax"])
            parts.append(f"<div>{escape_html(layer['title'])}</div>"
                         f"<img src='{gradient}' alt='градиент'>"
                         f"<div>{layer['vmin']} … {layer['vmax']}</div>")
        parts.append("</div>")
    sites = (cfg or {}).get("key_sites", [])
    if sites:
        parts.append('<hr class="kama-hr"><b>Опасные точки</b><ul class="kama-sites">')
        for site in sites:
            color, level_title = LEVEL_STYLES.get(site.get("level", "info"), LEVEL_STYLES["info"])
            parts.append(f'<li><span class="kama-dot" style="background:{color}"></span>'
                         f'{escape_html(site["name"])} '
                         f'<span class="kama-level">{escape_html(level_title)}</span></li>')
        parts.append("</ul>")
    parts.append("</div></div>")
    return "".join(parts)


def build_html(cfg: dict, registry: dict, inventory: dict, grid: dict, zoom_max: int, logger,
               make_tiles: bool, out_name: str = "kama_ice_map.html", only=None) -> Path:
    """Собирает kama_ice_map.html и при необходимости нарезает тайлы."""
    import folium
    from folium import plugins as folium_plugins

    bbox = kc.aoi_bbox(cfg)
    water = None
    mask_path = kc.LAYER_DIR / "water_mask.tif"
    if mask_path.exists():
        with rasterio.open(mask_path) as src:
            water = src.read(1)
    layers = registry["layers"]
    if make_tiles:
        for layer in layers:
            if only and layer["id"] not in only:
                continue
            render_rgba(layer, water, logger)
            generate_tiles(layer, bbox, ZOOM_MIN, zoom_max, logger)

    minx, miny, maxx, maxy = bbox
    m = folium.Map(location=[(miny + maxy) / 2, (minx + maxx) / 2], zoom_start=10, tiles=None,
                   control_scale=True, min_zoom=ZOOM_MIN - 1, max_zoom=18, prefer_canvas=True,
                   world_copy_jump=True, no_touch=True)
    esri = folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri, Maxar, Earthstar Geographics", name="Esri World Imagery", show=True)
    streets = folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles © Esri", name="Esri World Street Map", show=False)
    osm_de = folium.TileLayer(
        tiles="https://tile.openstreetmap.de/{z}/{x}/{y}.png",
        attr="© OpenStreetMap contributors (tile.openstreetmap.de)", name="OpenStreetMap (DE)", show=False)
    for base in (esri, streets, osm_de):
        base.add_to(m)
    base_layers = [esri, streets, osm_de]

    groups = {}
    overlay_vars = []
    for layer in layers:
        if not (kc.TILE_DIR / layer["id"]).exists():
            continue
        url = f"data/tiles/{layer['id']}/{{z}}/{{x}}/{{y}}{tile_extension(layer)}"
        tile_layer = folium.TileLayer(
            tiles=url, attr="Sentinel-2/Landsat/Sentinel-1/NISAR; панель метаданных", name=layer["title"],
            overlay=True, show=(layer is layers[0]),
            max_native_zoom=int(layer.get("zoom_max") or zoom_max), max_zoom=18,
            min_zoom=ZOOM_MIN - 1, opacity=layer.get("opacity", 1.0),
            bounds=[[miny, minx], [maxy, maxx]])
        tile_layer.add_to(m)
        groups.setdefault(layer["group"], []).append(tile_layer)
        overlay_vars.append((layer, tile_layer))

    # Ключевые локации (ТЗ, раздел 2)
    sites = folium.FeatureGroup(name="Опасные точки", show=True)
    for site in cfg.get("key_sites", []):
        lon, lat = float(site["lon"]), float(site["lat"])
        color, level_title = LEVEL_STYLES.get(site.get("level", "info"), LEVEL_STYLES["info"])
        popup = (f"<b>{escape_html(site['name'])}</b><br><i>{level_title}</i><br>"
                 f"{escape_html(site.get('description', ''))}"
                 + (f"<br><small>{escape_html(site['note'])}</small>" if site.get("note") else "")
                 + f"<br><small>{lat:.4f} N, {lon:.4f} E</small>")
        folium.CircleMarker([lat, lon], radius=8, color=color, weight=2, fill=True, fill_color=color,
                            fill_opacity=0.85, tooltip=site["name"], popup=folium.Popup(popup, max_width=330)).add_to(sites)
        zone = site.get("zone") or {}
        points = [[float(p[0]), float(p[1])] for p in zone.get("points", [[lon, lat]])]
        radius_km = float(zone.get("radius_km", 0.0))
        if zone and radius_km > 0:
            if len(points) > 1:
                folium.PolyLine([[p[1], p[0]] for p in points], color=color, weight=2, dash_array="6,4",
                                opacity=0.8, tooltip=site["name"]).add_to(sites)
            for px, py in points:
                folium.Circle([py, px], radius=radius_km * 1000.0, color=color, weight=1, fill=True,
                              fill_color=color, fill_opacity=0.08, interactive=False).add_to(sites)
    sites.add_to(m)
    groups["Опасные точки"] = [sites]

    order = ["Sentinel-2", "Landsat", "MODIS Aqua", "Sentinel-1", "NISAR", "Fusion", "Опасные точки"]
    ordered_groups = {k: groups[k] for k in order if k in groups}
    ordered_groups.update({k: v for k, v in groups.items() if k not in ordered_groups})
    folium_plugins.GroupedLayerControl(groups=ordered_groups, exclusive_groups=False, collapsed=True,
                                       base_layers=base_layers).add_to(m)

    # Шторка сравнения
    by_id = {layer["id"]: (layer, tl) for layer, tl in overlay_vars}
    left_default = by_id.get("s2_tci", (None, overlay_vars[0][1] if overlay_vars else None))[1]
    right_layer = None
    for prefix in ("s1_dualpol_rgb", "nisar_dualpol_rgb", "s1_vv_db"):
        matches = [tl for layer, tl in overlay_vars if layer["id"].startswith(prefix)]
        if matches:
            right_layer = matches[0]
            break
    right_default = right_layer or left_default
    sbs = folium_plugins.SideBySideLayers(left_default, right_default)
    sbs.add_to(m)
    left_id = next((layer["id"] for layer, tl in overlay_vars if tl is left_default), "")
    right_id = next((layer["id"] for layer, tl in overlay_vars if tl is right_default), "")

    overlays_js = ",".join(
        json.dumps(layer["id"]) + ":" + json.dumps({"name": layer["title"], "kind": layer["kind"]}).replace(
            "}", ",\"layer\":" + tl.get_name() + "}")
        for layer, tl in overlay_vars
    )
    js = (JS_TEMPLATE.replace("__MAP__", m.get_name()).replace("__SBS__", sbs.get_name())
          .replace("__OVERLAYS__", "{" + overlays_js + "}")
          .replace("__PANEL_HTML__", json.dumps(PANEL_HTML))
          .replace("__LEFT__", json.dumps(left_id)).replace("__RIGHT__", json.dumps(right_id)))

    target_date = registry.get("target_date") or inventory.get("target_date") or ""
    m.get_root().title = "Карта ледостава — Камское водохранилище"
    m.get_root().html.add_child(folium.Element(CSS))
    m.get_root().html.add_child(folium.Element(f'<div class="kama-banner">{escape_html(DISCLAIMER_BANNER)}</div>'))
    m.get_root().html.add_child(folium.Element(meta_html(registry, inventory, target_date, cfg)))
    m.get_root().html.add_child(folium.Element(
        "<script>document.addEventListener(\"DOMContentLoaded\", function () {\n" + js + "\n});</script>"))
    m.fit_bounds([[miny, minx], [maxy, maxx]])

    out_path = kc.ROOT / out_name
    m.save(str(out_path))
    logger.info("Карта: %s (%.1f КБ, слоёв: %d)", out_path.relative_to(kc.ROOT),
                out_path.stat().st_size / 1024, len(overlay_vars))
    return out_path


# ---------------------------------------------------------------- запуск

def main() -> int:
    parser = argparse.ArgumentParser(description="Генерация интерактивной карты kama_ice_map.html.")
    parser.add_argument("--zoom-max", type=int, default=ZOOM_MAX_DEFAULT, help="максимальный zoom тайлов")
    parser.add_argument("--skip-tiles", action="store_true", help="не перенарезать тайлы, только HTML")
    parser.add_argument("--only", default=None, help="пересобрать тайлы только этих слоёв (id через запятую)")
    parser.add_argument("--config", default=None, help="путь к config.yaml (по умолчанию - в корне проекта)")
    args = parser.parse_args()
    cfg = kc.load_config(args.config)
    logger = kc.setup_logging("build_map")
    grid = kc.master_grid(cfg)
    inventory = kc.load_inventory()
    registry_path = kc.META_DIR / "layers.json"
    if not registry_path.exists():
        raise SystemExit(f"Нет реестра слоёв {registry_path} - сначала запустите process_layers.py")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    only = {name.strip() for name in args.only.split(",")} if args.only else None
    out_path = build_html(cfg, registry, inventory, grid, args.zoom_max, logger, make_tiles=not args.skip_tiles, only=only)
    logger.info("Готово: %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
