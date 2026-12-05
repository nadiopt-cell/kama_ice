"""Сравнение Sentinel-1 у Пермской ГРЭС: 23.11.2026 vs 05.12.2026.

Калибрует обе сцены, переносит VV на общую сетку в окне участка «Пермская ГРЭС — Добрянка»,
считает медиану/p10 и доли тёмной (низкой обратной связи) воды, строит сравнение с фиксированной шкалой.
Запуск: .venv\\Scripts\\python.exe scripts\\analyze_gres.py
"""

import re
import sys
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402
from process_layers import (S1Calibration, PolyMap, bilinear_sample, read_gcps,  # noqa: E402
                            resample_to_grid, sar_postprocess)

BBOX = (56.28, 58.43, 56.45, 58.53)  # lon_min, lat_min, lon_max, lat_max (участок ГРЭС — Добрянка)
DARK_DB = -22.0  # порог «тёмной» воды/гладкого льда


def sub_grid(grid: dict) -> tuple:
    left, bottom, right, top = transform_bounds("EPSG:4326", grid["crs"], *BBOX, densify_pts=21)
    tfm = grid["transform"]
    col0 = int((left - tfm.c) / tfm.a); col1 = int((right - tfm.c) / tfm.a)
    row0 = int((tfm.f - top) / tfm.a); row1 = int((tfm.f - bottom) / tfm.a)
    sub = {"crs": grid["crs"], "transform": from_origin(tfm.c + col0 * tfm.a, tfm.f - row0 * tfm.a, tfm.a, tfm.a),
           "width": col1 - col0, "height": row1 - row0}
    return sub, (row0, col0, row1 - row0, col1 - col0)


def vv_db(zip_path: Path, sub: dict, logger) -> np.ndarray:
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        measurement = {}
        for name in names:
            if "/measurement/" in name and name.lower().endswith(".tiff"):
                match = re.search(r"-(vv|vh|hh|hv)-", name.lower())
                if match:
                    measurement[match.group(1).upper()] = name
        annotation = [n for n in names if "/annotation/" in n and "/calibration/" not in n and "/rfi/" not in n
                      and n.lower().endswith(".xml")][0]
        calibration = [n for n in names if "/annotation/calibration/calibration-" in n]
        noise = [n for n in names if "/annotation/calibration/noise-" in n]
        cal = S1Calibration()
        for n in calibration:
            cal.add_calibration(archive.read(n))
        for n in noise:
            cal.add_noise(archive.read(n))
        annotation_xml = archive.read(annotation)
    gcp_pixel, gcp_line, gcp_lon, gcp_lat = read_gcps(annotation_xml)
    gcp_x, gcp_y = (np.asarray(a, dtype="float64") for a in
                    __import__("rasterio").warp.transform("EPSG:4326", sub["crs"], gcp_lon, gcp_lat))
    to_image = PolyMap(gcp_x, gcp_y, gcp_pixel, gcp_line, order=2)
    tfm = sub["transform"]
    xs = tfm.c + (np.arange(sub["width"]) + 0.5) * tfm.a
    ys = tfm.f - (np.arange(sub["height"]) + 0.5) * tfm.a
    gx, gy = np.meshgrid(xs, ys)
    px, ln = to_image(gx, gy)
    acc = np.full((sub["height"], sub["width"]), np.nan, dtype="float32")
    uri = "zip://" + zip_path.as_posix() + "!" + measurement["VV"]
    with rasterio.open(uri) as src:
        col_off = int(max(np.floor(px.min()) - 50, 0)); col_end = int(min(np.ceil(px.max()) + 50, src.width))
        row_off = int(max(np.floor(ln.min()) - 50, 0)); row_end = int(min(np.ceil(ln.max()) + 50, src.height))
        h, w = row_end - row_off, col_end - col_off
        power = np.full((h, w), np.nan, dtype="float32")
        for r0 in range(0, h, 256):
            n = min(256, h - r0)
            dn = src.read(1, window=rasterio.windows.Window(col_off, row_off + r0, w, n)).astype("float32")
            lines = row_off + r0 + np.arange(n, dtype="float64")
            k = cal.sigma_2d("VV", lines, col_off, w)
            noise_lut = cal.noise_2d("VV", lines, col_off, w)
            k_sq = np.where(k > 0, k * k, np.nan)
            valid = (dn > 0) & np.isfinite(k_sq)
            power[r0:r0 + n] = np.where(valid, np.maximum(dn ** 2 - noise_lut, 0.0) / k_sq, np.nan)
    resample_to_grid(power, to_image, sub, acc, row_off, col_off)
    return sar_postprocess(acc)


def main() -> None:
    logger = kc.setup_logging("analyze_gres")
    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    sub, (row0, col0, hh, ww) = sub_grid(grid)
    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        water = src.read(1, window=rasterio.windows.Window(col0, row0, ww, hh)).astype(bool)
    zips = sorted((kc.RAW_DIR / "sentinel1").glob("*.zip"))
    print(f"Окно: {ww} x {hh} px, акватория: {water.sum()} px; сцен: {len(zips)}")
    results = []
    for zip_path in zips:
        db = vv_db(zip_path, sub, logger)
        wet = water & np.isfinite(db)
        values = db[wet]
        date = zip_path.name[17:25]
        print(f"\n{zip_path.name[:30]}… ({date})")
        print(f"  медиана {np.median(values):.1f} дБ, p10 {np.percentile(values, 10):.1f}, p90 {np.percentile(values, 90):.1f}")
        print(f"  доля < {DARK_DB:.0f} дБ (тёмная вода/гладкий лёд): {100.0 * (values < DARK_DB).mean():.1f} %")
        print(f"  доля > -12 дБ (шероховатый лёд/торосы): {100.0 * (values > -12).mean():.1f} %")
        results.append((zip_path.name, db, values))
    # оптика (03.12) в том же окне - что на поверхности: вода или лёд
    win = rasterio.windows.Window(col0, row0, ww, hh)
    for name, fname in (("NDWI", "s2_ndwi.tif"), ("NDSI", "s2_ndsi.tif")):
        with rasterio.open(kc.LAYER_DIR / fname) as src:
            arr = src.read(1, window=win)
        values = arr[water & np.isfinite(arr)]
        if values.size:
            print(f"  S2 {name}: медиана {np.median(values):.2f}, доля > 0.15: {100.0 * (values > 0.15).mean():.1f} %")
    with rasterio.open(kc.LAYER_DIR / "s2_true_color.tif") as src:
        rgb = src.read(window=win).astype("float32")
    lum = rgb.mean(axis=0)
    mask = water & (rgb.max(axis=0) > 0)
    if mask.any():
        print(f"  S2 True Color: яркость медиана {np.median(lum[mask]):.0f}/255, доля тёмных (<60): {100.0 * (lum[mask] < 60).mean():.1f} %")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=100)
    for ax, (name, db, values) in zip(axes[:2], results):
        im = ax.imshow(db, cmap="gray", vmin=-30, vmax=-5)
        ax.set_title(f"{name[17:25]}  медиана {np.median(values):.1f} дБ")
        ax.axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.04)
    if len(results) == 2:
        diff = results[1][1] - results[0][1]
        im2 = axes[2].imshow(diff, cmap="RdBu_r", vmin=-5, vmax=5)
        axes[2].set_title("Разница 05.12 − 23.11, дБ")
        axes[2].axis("off")
        fig.colorbar(im2, ax=axes[2], fraction=0.04)
    fig.tight_layout()
    out = kc.ROOT / "output" / "s1_gres_compare.png"
    fig.savefig(out)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
