"""Animated GIF: MODIS LST 5-day composites and a progressive time series (Dec 2025).

Clouds make single-day maps look like random fragments, so each frame shows a
5-day median composite of valid pixels. The chart is drawn day by day.

Usage: .venv\\Scripts\\python.exe scripts\\make_modis_gif.py [--platform MOD] [--window 5]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "modis-11A1-061"
SCALE_K = 0.02
RES_KM = 1.0


def coarse_grid(grid: dict) -> dict:
    res = RES_KM * 1000.0
    tf = grid["transform"]
    return {"crs": grid["crs"], "transform": rasterio.Affine(res, tf.b, tf.c, tf.d, -res, tf.f),
            "width": int(np.ceil(grid["width"] * abs(tf.a) / res)),
            "height": int(np.ceil(grid["height"] * abs(tf.e) / res))}


def reproject_band(href: str, grid: dict, dst: np.ndarray) -> np.ndarray:
    with rasterio.open(href) as src:
        reproject(source=src.read(1), destination=dst, src_transform=src.transform,
                  src_crs=src.crs, dst_transform=grid["transform"], dst_crs=grid["crs"],
                  resampling=Resampling.nearest, dst_nodata=0)
    return dst


def parse_day(item_id: str, platform: str) -> dt.date | None:
    match = re.match(rf"{platform}11A1\.A(\d{{4}})(\d{{3}})\.", item_id)
    if not match:
        return None
    return dt.date(int(match.group(1)), 1, 1) + dt.timedelta(days=int(match.group(2)) - 1)


def load_daily(cfg, args, coarse, row0, row1, col0, col1):
    """Дневные массивы LST (обрезанные) с кэшем в tmp/."""
    cache = kc.ROOT / "tmp" / f"gif_days_{args.start[:7]}_{args.platform}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        return [str(day) for day in data["days"]], data["arrays"]
    import planetary_computer as pc
    from pystac_client import Client

    client = Client.open(STAC_URL, timeout=120, modifier=pc.sign_inplace)
    items = list(client.search(collections=[COLLECTION], bbox=list(kc.aoi_bbox(cfg)),
                               datetime=f"{args.start}/{args.end}", max_items=500).items())
    by_day: dict = {}
    for item in items:
        if item.id.startswith(f"{args.platform}11A1"):
            day = parse_day(item.id, args.platform)
            if day:
                by_day.setdefault(day, []).append(item)
    days, arrays = [], []
    for day in sorted(by_day):
        acc = np.zeros((coarse["height"], coarse["width"]), "float32")
        qc = np.zeros((coarse["height"], coarse["width"]), dtype="uint8")
        for item in by_day[day]:
            data = reproject_band(item.assets["LST_Day_1km"].href, coarse, acc.copy())
            take = (data > 0) & (acc == 0)
            acc[take] = data[take]
            quality = reproject_band(item.assets["QC_Day"].href, coarse,
                                     np.zeros_like(qc))
            qc[take] = quality[take]
        celsius = acc * SCALE_K - 273.15
        valid = (acc > 0) & ((qc & 0b11) <= 1)
        celsius[~valid] = np.nan
        days.append(day.isoformat())
        arrays.append(celsius[row0:row1, col0:col1].astype("float32"))
        print(f"  {day} готов", flush=True)
    np.savez_compressed(cache, days=np.array(days), arrays=np.stack(arrays))
    return days, np.stack(arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description="GIF с композитом температуры MODIS.")
    parser.add_argument("--start", default="2025-12-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--platform", default="MOD", choices=["MOD", "MYD"])
    parser.add_argument("--window", type=int, default=5, help="окно композита, дней")
    parser.add_argument("--duration", type=int, default=260)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    coarse = coarse_grid(grid)

    tf = coarse["transform"]
    x0, x1, y0, y1 = 435.0, 495.0, 6425.0, 6502.0
    col0 = max(int((x0 * 1000 - tf.c) / tf.a), 0)
    col1 = min(int((x1 * 1000 - tf.c) / tf.a), coarse["width"])
    row0 = max(int((tf.f - y1 * 1000) / tf.a), 0)
    row1 = min(int((tf.f - y0 * 1000) / tf.a), coarse["height"])
    extent = (tf.c / 1000 + col0 * tf.a / 1000, tf.c / 1000 + col1 * tf.a / 1000,
              tf.f / 1000 - row1 * tf.a / 1000, tf.f / 1000 - row0 * tf.a / 1000)

    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        water_full = src.read(1)
    water = np.zeros((coarse["height"], coarse["width"]), "float32")
    reproject(source=water_full.astype("float32"), destination=water,
              src_transform=grid["transform"], src_crs=grid["crs"],
              dst_transform=coarse["transform"], dst_crs=coarse["crs"],
              resampling=Resampling.average, dst_nodata=0)
    water_crop = water[row0:row1, col0:col1]

    days_iso, arrays = load_daily(cfg, args, coarse, row0, row1, col0, col1)
    days = [dt.date.fromisoformat(day) for day in days_iso]
    print(f"кадров: {len(days)}, окно композита {args.window} дн.")

    base = f"modis_timeseries_{args.start[:7]}_{args.platform.lower()}"
    csv_path = kc.ROOT / "output" / f"{base}.csv"
    stats = {}
    if csv_path.exists():
        for record in csv.DictReader(csv_path.open(encoding="utf-8")):
            stats[record["date"]] = record
    dates = [dt.date.fromisoformat(day) for day in sorted(stats)] or days

    def series(key):
        values = []
        for day in dates:
            raw = stats.get(day.isoformat(), {}).get(key, "")
            values.append(float(raw) if raw not in ("", None) else np.nan)
        return np.array(values, dtype="float32")

    def smooth(values, window=3):
        out = np.full_like(values, np.nan)
        for index in range(len(values)):
            chunk = values[max(0, index - window // 2): index + window // 2 + 1]
            chunk = chunk[np.isfinite(chunk)]
            if chunk.size:
                out[index] = np.median(chunk)
        return out

    water_day = smooth(series("water_day"))
    land_day = smooth(series("land_day"))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from PIL import Image

    frames = []
    for index, day in enumerate(days):
        window = arrays[max(0, index - args.window + 1): index + 1]
        composite = np.nanmedian(window, axis=0) if window.size else arrays[index]
        fig = plt.figure(figsize=(13, 6.6), dpi=110, facecolor="white")
        ax_map = fig.add_axes([0.04, 0.09, 0.42, 0.70])
        ax_line = fig.add_axes([0.55, 0.13, 0.42, 0.66])
        image = ax_map.imshow(composite, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent,
                              origin="upper", interpolation="nearest")
        ax_map.set_title(f"{args.window}-day composite, {day:%d %B %Y}", fontsize=12, pad=6)
        ax_map.contour(water_crop, levels=[0.5], colors="white", linewidths=3.0,
                       extent=extent, origin="upper", alpha=0.9)
        ax_map.contour(water_crop, levels=[0.5], colors="#111111", linewidths=1.5,
                       extent=extent, origin="upper")
        ax_map.set_xlabel("X, km (UTM 40N)", fontsize=9)
        ax_map.tick_params(labelsize=8)
        cax = fig.add_axes([0.472, 0.09, 0.014, 0.70])
        fig.colorbar(image, cax=cax)
        cax.set_title("°C", fontsize=10)

        upto = max((i for i, item in enumerate(dates) if item <= day), default=-1)
        xs = dates[: upto + 1]
        ax_line.plot(xs, water_day[: upto + 1], "-o", ms=4, lw=2, color="#d7301f", label="open water")
        ax_line.plot(xs, land_day[: upto + 1], "--s", ms=3, lw=1.5, color="#2166ac", label="land")
        ax_line.axhline(0, color="black", lw=0.7, ls=":", alpha=0.6)
        ax_line.set_xlim(dates[0], dates[-1])
        ax_line.set_ylim(-35, 2)
        ax_line.grid(alpha=0.25)
        ax_line.legend(fontsize=9, loc="lower left")
        ax_line.set_title("Surface temperature, °C", fontsize=11)
        ax_line.tick_params(labelsize=8, axis="x", rotation=0)
        ax_line.tick_params(labelsize=8, axis="y")
        ax_line.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax_line.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

        fig.text(0.04, 0.965, "MODIS Terra — Kama Reservoir, December 2025", fontsize=15, weight="bold")
        fig.text(0.04, 0.925, f"{args.window}-day median composite of clear-sky days (1 km)", fontsize=10)
        fig.savefig(f"tmp/gif_frame_{index:03d}.png")
        plt.close(fig)
        frames.append(Image.open(f"tmp/gif_frame_{index:03d}.png").convert("P", palette=Image.ADAPTIVE))
        print(f"кадр {index + 1}/{len(days)}", flush=True)

    out = kc.ROOT / (args.out or f"output/modis_dec2025_{args.platform.lower()}.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=args.duration,
                   loop=0, optimize=True)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
