"""Демонстрация теплового канала ASTER (AST_08, 90 м) над AOI.

Ищет в NASA CMR готовый продукт поверхностной температуры (AST_08), скачивает GeoTIFF,
перепроецирует на единую сетку и рисует карту температуры с контуром акватории.
Значения в файле — кельвины с масштабом 0.1 (2000 = заполнитель).

Запуск: .venv\Scripts\python.exe scripts\aster_thermal_demo.py [--date 2025-12-08]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import Resampling, reproject, transform as warp_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

CMR_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
FILL_DN = 2000.0


def find_granule(bbox: tuple, day: str) -> dict:
    """Лучшая по облачности сцена AST_08 за указанную дату."""
    response = requests.get(CMR_URL, params={
        "short_name": "AST_08", "bounding_box": ",".join(str(v) for v in bbox),
        "temporal": f"{day}T00:00:00Z,{day}T23:59:59Z", "page_size": 50}, timeout=120)
    entries = response.json().get("feed", {}).get("entry", [])
    if not entries:
        raise SystemExit(f"AST_08 за {day} над AOI нет")
    entries.sort(key=lambda entry: float(entry.get("cloud_cover") or 100))
    return entries[0]


def download(granule: dict, out_dir: Path, token: str | None) -> dict:
    """Скачивает GeoTIFF температуры и маску качества."""
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    files: dict = {}
    for link in granule.get("links", []):
        href = str(link.get("href", ""))
        if not href.startswith("https://data.lpdaac") or not href.endswith(".tif"):
            continue
        name = href.rsplit("/", 1)[-1]
        if "_SKT.tif" in name:
            key = "skt"
        elif "QA_DataPlane.tif" in name:
            key = "qa"
        else:
            continue
        target = out_dir / name
        files[key] = target
        if target.exists() and target.stat().st_size > 50_000:
            print(f"  уже скачан: {name}")
            continue
        print(f"  загрузка {name}…")
        with requests.get(href, headers=headers, stream=True, timeout=600) as response:
            response.raise_for_status()
            with target.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    handle.write(chunk)
        print(f"  готово: {name} ({target.stat().st_size / 1e6:.1f} МБ)")
    return files


def to_grid(path: Path, grid: dict) -> np.ndarray:
    """Перепроецирует температуру на единую сетку AOI и переводит в °C."""
    with rasterio.open(path) as src:
        data = src.read(1).astype("float32")
        tags = {key.lower(): value for key, value in src.tags().items()}
        scale = float(tags.get("scale_factor", 0.1))
        fill = src.nodata if src.nodata is not None else FILL_DN
        raw_min, raw_max = float(data.min()), float(data.max())
        destination = np.full((grid["height"], grid["width"]), np.nan, dtype="float32")
        reproject(source=data, destination=destination, src_transform=src.transform, src_crs=src.crs,
                  dst_transform=grid["transform"], dst_crs=grid["crs"],
                  resampling=Resampling.bilinear, src_nodata=fill, dst_nodata=np.nan)
    print(f"  масштаб {scale}, fill {fill:.0f}, исходный диапазон {raw_min:.0f}..{raw_max:.0f}")
    kelvin = destination * scale
    valid = np.isfinite(kelvin) & (kelvin > 230.0) & (kelvin < 330.0)
    return np.where(valid, kelvin - 273.15, np.nan)


def main() -> None:
    parser = argparse.ArgumentParser(description="Тепловая карта ASTER над AOI.")
    parser.add_argument("--date", default="2025-12-08", help="дата съёмки, YYYY-MM-DD")
    parser.add_argument("--out", default=None, help="имя выходного PNG")
    args = parser.parse_args()
    cfg = kc.load_config()
    bbox = kc.aoi_bbox(cfg)
    grid = kc.master_grid(cfg)

    granule = find_granule(bbox, args.date)
    title = granule.get("title", "")
    print(f"Сцена: {title}, облачность {granule.get('cloud_cover')}")

    creds = kc.load_earthdata_credentials(cfg)
    files = download(granule, kc.RAW_DIR / "aster" / title, creds.token)
    if "skt" not in files:
        raise SystemExit("В сцене нет файла SKT.tif")

    celsius = to_grid(files["skt"], grid)
    water = None
    water_path = kc.LAYER_DIR / "water_mask.tif"
    if water_path.exists():
        with rasterio.open(water_path) as src:
            water = src.read(1) > 0

    valid = np.isfinite(celsius)
    print(f"  данных {100.0 * valid.mean():.0f} % AOI")
    if water is not None and (water & valid).any():
        values = celsius[water & valid]
        print(f"  над акваторией: медиана {np.median(values):.1f} °C, "
              f"10–90 % {np.percentile(values, 10):.1f}..{np.percentile(values, 90):.1f} °C")
    land = valid & (~water if water is not None else True)
    if land.any():
        print(f"  над сушей: медиана {np.median(celsius[land]):.1f} °C")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tf = grid["transform"]
    extent = (tf.c / 1000.0, (tf.c + tf.a * grid["width"]) / 1000.0,
              (tf.f - tf.a * grid["height"]) / 1000.0, tf.f / 1000.0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), dpi=115)
    image = None
    for ax, limits in ((axes[0], None), (axes[1], (452, 492, 6445, 6502))):
        image = ax.imshow(celsius, cmap="RdYlBu_r", vmin=-20, vmax=5, extent=extent,
                          origin="upper", interpolation="nearest")
        if water is not None:
            ax.contour(water, levels=[0.5], colors="black", linewidths=0.4, extent=extent,
                       origin="upper")
        ax.tick_params(labelsize=7)
        if limits:
            ax.set_xlim(limits[0], limits[1])
            ax.set_ylim(limits[2], limits[3])
    axes[0].set_title(f"ASTER LST, °C — {args.date}", fontsize=10)
    axes[1].set_title("Увеличение: Кама и заливы", fontsize=10)
    sites = [site for site in cfg.get("key_sites", [])
             if site["id"] in ("golovanovo", "chusovoy_lower", "kama_gres_dobryanka")]
    if sites:
        cols, rows = warp_transform("EPSG:4326", grid["crs"],
                                    [site["lon"] for site in sites], [site["lat"] for site in sites])
        for ax in axes:
            ax.scatter([col / 1000.0 for col in cols], [row / 1000.0 for row in rows],
                       s=45, c="black", marker="+", linewidths=1.2)
        for site, col, row in zip(sites, cols, rows):
            axes[0].annotate(site["name"].split(" /")[0], (col / 1000.0, row / 1000.0), fontsize=6,
                             xytext=(4, 4), textcoords="offset points")
    fig.colorbar(image, ax=axes, shrink=0.8, label="°C")
    fig.suptitle(f"ASTER (Terra), поверхностная температура — {title}", fontsize=11)
    fig.tight_layout()
    out = kc.ROOT / (args.out or f"output/aster_thermal_{args.date.replace('-', '')}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
