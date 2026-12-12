"""Тепловая карта MODIS Aqua (1 км) над AOI: дневной и ночной проходы.

Данные берутся из STAC Planetary Computer (коллекция modis-11A1-061, продукт MYD11A1).
LST хранится в DN с масштабом 0.02 K; QC отбрасывает пиксели низкого качества.

Запуск: .venv\Scripts\python.exe scripts\modis_thermal.py --date 2026-12-10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject, transform as warp_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "modis-11A1-061"
SCALE_K = 0.02


def read_window(href: str, grid: dict, kind: str) -> np.ndarray:
    """Читает слой MODIS и перепроецирует на сетку AOI (nearest, 1 км -> 10 м)."""
    with rasterio.open(href) as src:
        data = src.read(1)
        destination = np.zeros((grid["height"], grid["width"]), dtype=data.dtype)
        reproject(source=data, destination=destination, src_transform=src.transform,
                  src_crs=src.crs, dst_transform=grid["transform"], dst_crs=grid["crs"],
                  resampling=Resampling.nearest, src_nodata=0, dst_nodata=0)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="MODIS Aqua LST над AOI.")
    parser.add_argument("--date", default=None, help="дата, YYYY-MM-DD (по умолчанию вчера)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = kc.load_config()
    import datetime as dt
    import planetary_computer as pc
    from pystac_client import Client

    day = args.date or (dt.date.today() - dt.timedelta(days=1)).isoformat()
    grid = kc.master_grid(cfg)
    client = Client.open(STAC_URL, timeout=120, modifier=pc.sign_inplace)
    search = client.search(collections=[COLLECTION], bbox=list(kc.aoi_bbox(cfg)),
                           datetime=f"{day}/{day}", max_items=20)
    items = list(search.items())
    print(f"MODIS {day}: сцен {len(items)}")
    if not items:
        raise SystemExit("сцен нет")

    layers = {"day": np.zeros((grid["height"], grid["width"]), "uint16"),
              "night": np.zeros((grid["height"], grid["width"]), "uint16"),
              "qc_day": np.zeros((grid["height"], grid["width"]), "uint8"),
              "qc_night": np.zeros((grid["height"], grid["width"]), "uint8")}
    for item in items:
        assets = item.assets
        pairs = (("day", "LST_Day_1km"), ("night", "LST_Night_1km"),
                 ("qc_day", "QC_Day"), ("qc_night", "QC_Night"))
        for key, asset in pairs:
            href = assets[asset].href
            data = read_window(href, grid, key)
            take = (data > 0) & (layers[key] == 0)
            layers[key][take] = data[take]

    water = None
    water_path = kc.LAYER_DIR / "water_mask.tif"
    if water_path.exists():
        with rasterio.open(water_path) as src:
            water = src.read(1) > 0

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tf = grid["transform"]
    extent = (tf.c / 1000.0, (tf.c + tf.a * grid["width"]) / 1000.0,
              (tf.f - tf.a * grid["height"]) / 1000.0, tf.f / 1000.0)
    fig = plt.figure(figsize=(14, 7.0), dpi=115)
    left_ax = fig.add_axes([0.05, 0.10, 0.40, 0.80])
    right_ax = fig.add_axes([0.53, 0.10, 0.40, 0.80])
    axes = [left_ax, right_ax]
    for ax, (key, qc_key, label) in zip(axes, (("day", "qc_day", "день (закат, ~16:45)"),
                                               ("night", "qc_night", "ночь (~03:50)"))):
        celsius = layers[key].astype("float32") * SCALE_K - 273.15
        quality = layers[qc_key] & 0b11
        valid = (layers[key] > 0) & (quality <= 1)
        celsius[~valid] = np.nan
        image = ax.imshow(celsius, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent,
                          origin="upper", interpolation="nearest")
        if water is not None:
            ax.contour(water, levels=[0.5], colors="black", linewidths=0.4, extent=extent,
                       origin="upper")
        ax.set_title(label, fontsize=11)
        ax.tick_params(labelsize=8)
        if water is not None and (water & valid).any():
            values = celsius[water & valid]
            print(f"  {label}: покрытие AOI {100.0 * valid.mean():.0f} %, над водой медиана "
                  f"{np.nanmedian(values):.1f} °C (10–90 %: {np.nanpercentile(values, 10):.1f}"
                  f"..{np.nanpercentile(values, 90):.1f})")
        else:
            print(f"  {label}: покрытие AOI {100.0 * valid.mean():.0f} %")
    sites = [site for site in cfg.get("key_sites", [])
             if site["id"] in ("golovanovo", "chusovoy_lower", "kama_gres_dobryanka")]
    if sites:
        cols, rows = warp_transform("EPSG:4326", grid["crs"],
                                    [site["lon"] for site in sites], [site["lat"] for site in sites])
        for ax in axes:
            ax.scatter([col / 1000.0 for col in cols], [row / 1000.0 for row in rows],
                       s=45, c="black", marker="+", linewidths=1.2)
    cax = fig.add_axes([0.955, 0.10, 0.015, 0.80])
    fig.colorbar(image, cax=cax)
    cax.set_title("°C", fontsize=10)
    fig.suptitle(f"MODIS Aqua, поверхностная температура — {day}", fontsize=12)
    fig.tight_layout()
    out = kc.ROOT / (args.out or f"output/modis_thermal_{day.replace('-', '')}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
