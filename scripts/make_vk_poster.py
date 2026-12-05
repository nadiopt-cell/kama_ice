"""Плакат для ВКонтакте: мини-карта всей акватории и крупные врезки опасных участков.

Альбомный лист 1440×1080: слева мини-карта (TCI, вся акватория) с рамками зон и легендой,
справа 2×2 крупные врезки Левшино и Пермской ГРЭС — Sentinel-1 VV за 23.11 и 05.12.
Сохраняет output/vk_poster.png.
Запуск: .venv\\Scripts\\python.exe scripts\\make_vk_poster.py
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.patheffects as pe
import numpy as np
import rasterio
from matplotlib.patches import Rectangle
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

FACTOR = 4
DPI = 150
W_IN, H_IN = 9.6, 7.2
LEVEL_COLORS = {"info": "#1565c0", "warning": "#e08a00", "danger": "#c62828"}
SHORT = {
    "sylva_bridge": "Мост у Сылвы",
    "golovanovo": "Левшино / Голованово",
    "chusovoy_lower": "Чусовской залив",
    "kama_gres_dobryanka": "Пермская ГРЭС — Добрянка",
    "sludka_obva": "Слудка",
}
NOTES = {
    "golovanovo": "полыньи, тонкий лёд",
    "chusovoy_lower": "автомост, тёплый шлейф",
    "kama_gres_dobryanka": "подогретая вода, тонкий лёд",
    "sylva_bridge": "граница старого/свежего льда",
    "sludka_obva": "прозрачный чёрный лёд",
}
ZONES = {
    "levshino": {
        "title": "Левшино / Голованово",
        "short": "Левшино",
        "lon": (56.31, 56.48), "lat": (58.095, 58.167),
        "labels": {"golovanovo": ("Левшино", -8, 6, "right"), "chusovoy_lower": ("Чусовской залив", 8, -8, "left")},
    },
    "gres": {
        "title": "Пермская ГРЭС — Добрянка",
        "short": "ГРЭС",
        "lon": (56.30, 56.47), "lat": (58.45, 58.522),
        "labels": {"kama_gres_dobryanka": ("ГРЭС — Добрянка", -8, 6, "right")},
    },
}


def decimated_shape(grid: dict) -> tuple:
    return max(grid["height"] // FACTOR, 1), max(grid["width"] // FACTOR, 1)


def read_rgba_on_white(path: Path, grid: dict) -> np.ndarray:
    h, w = decimated_shape(grid)
    with rasterio.open(path) as src:
        data = src.read(out_shape=(4, h, w), resampling=Resampling.bilinear).astype("float32")
    rgb, alpha = data[:3], data[3:4] / 255.0
    return np.moveaxis((rgb * alpha + 255.0 * (1.0 - alpha)).astype("uint8"), 0, -1)


def extent_km(grid: dict) -> list:
    tf, H, W = grid["transform"], grid["height"], grid["width"]
    return [tf.c / 1000.0, (tf.c + tf.a * W) / 1000.0,
            (tf.f + tf.e * H) / 1000.0, tf.f / 1000.0]


def zone_extent(bbox: tuple, grid: dict) -> list:
    left, bottom, right, top = transform_bounds("EPSG:4326", grid["crs"], *bbox, densify_pts=21)
    return [left / 1000.0, right / 1000.0, bottom / 1000.0, top / 1000.0]


def sites_xy(cfg: dict, grid: dict) -> list:
    lon = [s["lon"] for s in cfg["key_sites"]]
    lat = [s["lat"] for s in cfg["key_sites"]]
    xs, ys = warp_transform("EPSG:4326", grid["crs"], lon, lat)
    return [(x / 1000.0, y / 1000.0, site) for x, y, site in zip(xs, ys, cfg["key_sites"])]


def read_zone(path: Path, bbox: tuple, grid: dict, shape: tuple) -> np.ndarray:
    left, bottom, right, top = transform_bounds("EPSG:4326", grid["crs"], *bbox, densify_pts=21)
    with rasterio.open(path) as src:
        window = from_bounds(left, bottom, right, top, src.transform).round_lengths().round_offsets()
        return src.read(1, window=window, out_shape=shape, resampling=Resampling.average)


def panel(ax, image, extent: list, title: str, **imshow_kw):
    artist = ax.imshow(image, extent=extent, origin="upper", zorder=1, **imshow_kw)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#888888")
        spine.set_linewidth(0.7)
    ax.set_title(title, loc="left", fontsize=7.6, fontweight="bold", color="#1a1a1a", pad=2.5)
    return artist


def main() -> None:
    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    layers = kc.LAYER_DIR
    sites = sites_xy(cfg, grid)
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")

    # ---------- мини-карта слева ----------
    mx, mw, mh = 0.025, 0.16, 0.262
    ax_map = fig.add_axes([mx, 0.635, mw, mh])
    ext = extent_km(grid)
    panel(ax_map, read_rgba_on_white(layers / "_rgba" / "s2_tci.tif", grid), ext,
          "Вся акватория (TCI 03.12)", interpolation="bilinear")
    for x, y, site in sites:
        color = LEVEL_COLORS.get(site.get("level", "info"), "#1565c0")
        ax_map.plot(x, y, "o", ms=3.2, mfc=color, mec="white", mew=0.5, zorder=6)
    for zone in ZONES.values():
        zb = (zone["lon"][0], zone["lat"][0], zone["lon"][1], zone["lat"][1])
        z = zone_extent(zb, grid)
        ax_map.add_patch(Rectangle((z[0], z[2]), z[1] - z[0], z[3] - z[2], fill=False,
                                   edgecolor="#ffd54f", linewidth=1.1, zorder=8))
        ax_map.annotate(zone["short"], ((z[0] + z[1]) / 2, (z[2] + z[3]) / 2), ha="center", va="center",
                        fontsize=5.0, color="white", zorder=9,
                        path_effects=[pe.withStroke(linewidth=2.0, foreground="#202020")])
    fig.text(mx, 0.622, "Жёлтые рамки — зоны на врезках справа", fontsize=4.9, color="#444444", va="top")

    # ---------- легенда ----------
    by_id = {s.get("id"): s for s in cfg["key_sites"]}
    fig.text(mx, 0.575, "Опасные участки", fontsize=7.2, fontweight="bold", color="#111111")
    y = 0.556
    for site_id in ["golovanovo", "chusovoy_lower", "kama_gres_dobryanka", "sylva_bridge", "sludka_obva"]:
        site = by_id.get(site_id)
        if not site:
            continue
        color = LEVEL_COLORS.get(site.get("level", "info"), "#1565c0")
        fig.text(mx, y, "●", fontsize=5.8, color=color, va="center")
        fig.text(mx + 0.012, y, SHORT.get(site_id, ""), fontsize=5.4, color="#222222", va="center")
        fig.text(mx + 0.012, y - 0.0105, NOTES[site_id], fontsize=4.7, color="#666666", va="center")
        y -= 0.0295

    fig.text(mx, 0.395, "Как читать", fontsize=6.4, fontweight="bold", color="#111111")
    fig.text(mx, 0.381, "VV, дБ: тёмное — гладкий лёд или вода,\nсветлое — шероховатый лёд (торосы).\n"
             "На 05.12 полыньи замёрзли — стали темнее.", fontsize=4.8, color="#333333", va="top", linespacing=1.45)
    fig.text(mx, 0.300, "Радарные и оптические снимки НЕ\nпозволяют определить толщину тонкого\n"
             "льда и безопасность выхода: гладкий\nчёрный лёд и штилевая полынья на\nрадаре выглядят одинаково.",
             fontsize=4.8, color="#7a1f1f", va="top", linespacing=1.45)
    fig.text(mx, 0.022, "Данные: Copernicus Sentinel-1/2 (ESA),\nNISAR (NASA), OpenStreetMap.\nОбработка: kama-ice-monitor.",
             fontsize=4.4, color="#555555", va="bottom", linespacing=1.4)

    # ---------- врезки 2×2 ----------
    px = [0.215, 0.60]
    py = [0.525, 0.12]
    pw, ph = 0.345, 0.375
    for zi, (key, zone) in enumerate(ZONES.items()):
        bbox = (zone["lon"][0], zone["lat"][0], zone["lon"][1], zone["lat"][1])
        zext = zone_extent(bbox, grid)
        # общая шкала внутри зоны по обеим датам - только по акватории
        wmask = read_zone(layers / "water_mask.tif", bbox, grid, (450, 600)) > 0.5
        img23 = read_zone(layers / "s1_vv_db_20261123.tif", bbox, grid, (450, 600))
        img05 = read_zone(layers / "s1_vv_db_20261205.tif", bbox, grid, (450, 600))
        vals = np.concatenate([img23[wmask & np.isfinite(img23)], img05[wmask & np.isfinite(img05)]])
        lo, hi = np.percentile(vals, [2, 98])
        for ci, (img, label) in enumerate(((img23, "23.11.2026"), (img05, "05.12.2026"))):
            ax = fig.add_axes([px[ci], py[zi], pw, ph])
            wet = np.ma.masked_where(~wmask | ~np.isfinite(img), img)
            # суша - светло-синеватая подложка с лёгкой текстурой, чтобы не «слепить» картинку
            land_norm = np.clip((img - lo) / (hi - lo), 0.0, 1.0)
            land_rgb = np.stack([0.68 + 0.14 * land_norm, 0.73 + 0.12 * land_norm, 0.80 + 0.09 * land_norm], axis=-1)
            land_rgb[~np.isfinite(img)] = 1.0
            ax.imshow(land_rgb, extent=zext, origin="upper", interpolation="bilinear", zorder=1)
            artist = panel(ax, wet, zext, f"{zone['title']} · VV {label}",
                           cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
            for site_id, (text, dx, dy, ha) in zone["labels"].items():
                site = next((s for s in cfg["key_sites"] if s.get("id") == site_id), None)
                if not site:
                    continue
                sx, sy = warp_transform("EPSG:4326", grid["crs"], [site["lon"]], [site["lat"]])
                ax.plot(sx[0] / 1000.0, sy[0] / 1000.0, "o", ms=5.4, mfc="#ffd54f", mec="#202020", mew=0.6, zorder=7)
                ax.annotate(text, (sx[0] / 1000.0, sy[0] / 1000.0), xytext=(dx, dy), textcoords="offset points",
                            fontsize=5.6, color="white", ha=ha, va="center", zorder=8,
                            path_effects=[pe.withStroke(linewidth=2.0, foreground="#202020")])
            if ci == 1:
                cax = ax.inset_axes([0.64, 0.02, 0.33, 0.022])
                cb = fig.colorbar(artist, cax=cax, orientation="horizontal")
                cb.set_ticks(np.linspace(lo, hi, 3).round(0))
                cb.ax.tick_params(labelsize=4.6, length=0, pad=1)
                cb.outline.set_linewidth(0.4)

    fig.text(0.025, 0.965, "КАМСКОЕ ВОДОХРАНИЛИЩЕ · ЛЕДОСТАВ", fontsize=19, fontweight="bold", color="#111111")
    fig.text(0.025, 0.936, "Левшино и Пермская ГРЭС крупно · Sentinel-1 VV (23.11 и 05.12.2026) · Sentinel-2 (03.12)",
             fontsize=8.4, color="#333333")

    out = kc.ROOT / "output" / "vk_poster.png"
    fig.savefig(out, dpi=DPI, facecolor="white")
    print("saved", out, "size:", out.stat().st_size // 1024, "КБ")


if __name__ == "__main__":
    main()
