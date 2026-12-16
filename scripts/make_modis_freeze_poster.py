"""Плакат ВК: ледостав по ночным проходам MODIS Aqua — 03.12 vs 12.12.2026.

Обе карты — ночной пролёт Aqua (~03:50 местного): до ледостава вода теплее суши,
после — температура поверхности следует за воздухом. Тонкая ночная облачность
отфильтрована: тёплые (>= -10 °C) пиксели с флагом качества qc&3==1.
Запуск: .venv\Scripts\python.exe scripts\make_modis_freeze_poster.py [--lang ru|en]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject
from rasterio.warp import transform as warp_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

POSTER_SIZE = (10.8, 10.8)
DPI = 100
CROP = (435.0, 495.0, 6425.0, 6502.0)  # x0, x1, y0, y1 (км, UTM 40N)
WARM_CUT = -10.0  # пиксели теплее порога с флагом qc&3==1 считаем тонкой облачностью

SITE_LABELS = {
    "ru": {"golovanovo": "Левшино", "chusovoy_lower": "Переволоки"},
    "en": {"golovanovo": "Levshino", "chusovoy_lower": "Perevoloki"},
}

TEXTS = {
    "ru": {
        "title": "Ледостав по температуре поверхности",
        "subtitle": "MODIS Aqua, 1 км, ночные проходы (~03:50): 3 декабря — открытая вода, "
                    "12 декабря — лёд встал",
        "left": "03.12, ночь — вода теплее суши на 9 °C",
        "right": "12.12, ночь — лёд встал (91 % акватории)",
        "caption": ["3 декабря ночью открытое русло −10,9 °C при заснеженной суше −20,2 °C —",
                    "запас тепла воды перед ледоставом. К 12 декабрю лёд встал: вода −12,8 °C",
                    "и суша −12,5 °C сравнялись, поверхность следует за воздухом.",
                    "Тонкая ночная облачность (слегка «тёплые» пятна) отфильтрована по флагу",
                    "качества; облака сплошным покровом показаны серым."],
        "footer": "Камское водохранилище, Пермский край · карта: nadiopt-cell.github.io/kama_ice",
    },
    "en": {
        "title": "Freeze-up in surface temperature",
        "subtitle": "MODIS Aqua, 1 km, night passes (~03:50 local): 3 December — open water, "
                    "12 December — ice is on",
        "left": "3 Dec, night — water 9 °C warmer than land",
        "right": "12 Dec, night — ice is on (91 % of the water area)",
        "caption": ["On the night of 3 December the open channel is −10.9 °C against snow-covered",
                    "land at −20.2 °C — the heat stored in the water before freeze-up. By 12",
                    "December the ice is on: water −12.8 °C and land −12.5 °C have converged,",
                    "the surface now follows the air.",
                    "Thin night clouds (slightly 'warm' patches) are filtered by the quality flag;",
                    "solid cloud cover is shown in grey."],
        "footer": "Kama Reservoir, Perm Region · map: nadiopt-cell.github.io/kama_ice",
    },
}


def crop_window(array: np.ndarray, tf, x0, x1, y0, y1):
    col0 = max(int((x0 * 1000.0 - tf.c) / tf.a), 0)
    col1 = min(int((x1 * 1000.0 - tf.c) / tf.a), int((x1 * 1000.0 - tf.c) / tf.a) + 1)
    row0 = max(int((tf.f - y1 * 1000.0) / tf.a), 0)
    row1 = min(int((tf.f - y0 * 1000.0) / tf.a), int((tf.f - y0 * 1000.0) / tf.a) + 1)
    extent = (tf.c / 1000.0 + col0 * tf.a / 1000.0, tf.c / 1000.0 + col1 * tf.a / 1000.0,
              tf.f / 1000.0 - row1 * tf.a / 1000.0, tf.f / 1000.0 - row0 * tf.a / 1000.0)
    return array[row0:row1, col0:col1], extent


def build_night(cfg, grid, day: str, drop_warm_water: bool) -> np.ndarray:
    """Ночной слой LST из сырых тайлов; тёплые пиксели с qc&3==1 = тонкая облачность.

    drop_warm_water=True — тёплые пиксели выбрасываются и над водой (для ночи
    после ледостава, когда тёплой воды уже нет). Иначе — только над сушей,
    чтобы не потерять реальную тёплую воду (ночь перед ледоставом).
    """
    tf = grid["transform"]
    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        water = src.read(1) > 0.5
    acc = np.zeros((grid["height"], grid["width"]), dtype="uint16")
    qc = np.zeros((grid["height"], grid["width"]), dtype="uint8")
    for tile in ("h20v03", "h21v03"):
        lst = kc.RAW_DIR / "modis" / f"{day}_{tile}_lst_night.tif"
        qcf = kc.RAW_DIR / "modis" / f"{day}_{tile}_qc_night.tif"
        if not lst.exists():
            continue
        d = np.zeros((grid["height"], grid["width"]), dtype="uint16")
        q = np.zeros((grid["height"], grid["width"]), dtype="uint8")
        with rasterio.open(lst) as src:
            reproject(source=src.read(1), destination=d, src_transform=src.transform,
                      src_crs=src.crs, dst_transform=tf, dst_crs=grid["crs"],
                      resampling=Resampling.nearest, dst_nodata=0)
        with rasterio.open(qcf) as src:
            reproject(source=src.read(1), destination=q, src_transform=src.transform,
                      src_crs=src.crs, dst_transform=tf, dst_crs=grid["crs"],
                      resampling=Resampling.nearest, dst_nodata=0)
        take = (d > 0) & (acc == 0)
        acc[take] = d[take]
        qc[take] = q[take]
    celsius = acc.astype("float32") * 0.02 - 273.15
    valid = (acc > 0) & ((qc & 0b11) <= 1)
    thin_cloud = (celsius >= WARM_CUT) & ((qc & 0b11) == 1) & (water if drop_warm_water else ~water)
    celsius[~valid | thin_cloud] = np.nan
    return celsius


def water_coarse(cfg, grid) -> np.ndarray:
    """Маска воды в сетке мастер-растра (для контура)."""
    tf = grid["transform"]
    water = np.zeros((grid["height"], grid["width"]), "float32")
    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        reproject(source=src.read(1).astype("float32"), destination=water,
                  src_transform=src.transform, src_crs=src.crs,
                  dst_transform=tf, dst_crs=grid["crs"],
                  resampling=Resampling.average, dst_nodata=0)
    return water


def annotate_sites(ax, grid, sites, labels: dict):
    cols, rows = warp_transform("EPSG:4326", grid["crs"],
                                [site["lon"] for site in sites], [site["lat"] for site in sites])
    for site, col, row in zip(sites, cols, rows):
        ax.scatter([col / 1000.0], [row / 1000.0], s=70, c="black", marker="+", linewidths=1.6)
        ax.annotate(labels.get(site["id"], site["name"][:18]), (col / 1000.0, row / 1000.0),
                    fontsize=9, xytext=(7, 9), textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, lw=0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Плакат «до/после ледостава» по ночным MODIS Aqua.")
    parser.add_argument("--lang", default="ru", choices=["ru", "en"])
    args = parser.parse_args()
    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    tf = grid["transform"]
    text = TEXTS[args.lang]
    labels = SITE_LABELS[args.lang]
    suffix = "" if args.lang == "ru" else "_en"

    night03 = build_night(cfg, grid, "2026-12-03", drop_warm_water=False)
    night12 = build_night(cfg, grid, "2026-12-12", drop_warm_water=True)
    water = water_coarse(cfg, grid)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=POSTER_SIZE, dpi=DPI, facecolor="white")
    axes = [fig.add_axes([0.03, 0.26, 0.40, 0.56]), fig.add_axes([0.565, 0.26, 0.40, 0.56])]
    for ax, array, label in zip(axes, (night03, night12), (text["left"], text["right"])):
        chunk, extent = crop_window(array, tf, *CROP)
        wchunk, _ = crop_window(water, tf, *CROP)
        cmap = plt.get_cmap("RdYlBu_r").copy()
        cmap.set_bad("#dcdcdc")  # облака/пропуски - светло-серые, не белый фон
        image = ax.imshow(chunk, cmap=cmap, vmin=-25, vmax=5, extent=extent,
                          origin="upper", interpolation="nearest")
        ax.contour(wchunk, levels=[0.5], colors="white", linewidths=2.6,
                   extent=extent, origin="upper", alpha=0.9)
        ax.contour(wchunk, levels=[0.5], colors="#111111", linewidths=1.2,
                   extent=extent, origin="upper")
        ax.set_title(label, fontsize=13)
        ax.tick_params(labelsize=8)
        annotate_sites(ax, grid, [site for site in cfg["key_sites"]
                                  if site["id"] in ("golovanovo", "chusovoy_lower")], labels)
    axes[0].set_yticklabels([])
    cax = fig.add_axes([0.465, 0.26, 0.018, 0.56])
    fig.colorbar(image, cax=cax)
    cax.set_title("°C", fontsize=11)

    fig.text(0.05, 0.95, text["title"], fontsize=23, weight="bold", va="top")
    fig.text(0.05, 0.905, text["subtitle"], fontsize=12, va="top")
    for index, line in enumerate(text["caption"]):
        fig.text(0.05, 0.225 - 0.033 * index, line, fontsize=10.5, va="top")
    fig.text(0.05, 0.02, text["footer"], fontsize=10, style="italic", va="top")

    out = kc.ROOT / "output" / f"vk_poster_freeze{suffix}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
