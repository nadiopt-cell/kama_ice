"""Временной ряд температуры поверхности MODIS Aqua: вода и суша, день и ночь.

Медианы LST по маске акватории и по суше за каждый день; облачные пиксели
отбрасываются по QC. Результат — CSV и график для публикации.

Запуск: .venv\Scripts\python.exe scripts\modis_timeseries.py --start 2025-12-01 --end 2025-12-31
"""
from __future__ import annotations

import argparse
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
COARSE_KM = 1.0


def coarse_grid(grid: dict) -> dict:
    """Грубая сетка 1 км с тем же началом, что и основная (для быстрых выборок)."""
    res = COARSE_KM * 1000.0
    tf = grid["transform"]
    return {"crs": grid["crs"], "transform": rasterio.Affine(res, tf.b, tf.c, tf.d, -res, tf.f),
            "width": int(np.ceil(grid["width"] * abs(tf.a) / res)),
            "height": int(np.ceil(grid["height"] * abs(tf.e) / res))}


def reproject_band(href: str, grid: dict, dtype: str = "float32") -> np.ndarray:
    destination = np.zeros((grid["height"], grid["width"]), dtype=dtype)
    with rasterio.open(href) as src:
        reproject(source=src.read(1), destination=destination, src_transform=src.transform,
                  src_crs=src.crs, dst_transform=grid["transform"], dst_crs=grid["crs"],
                  resampling=Resampling.nearest, dst_nodata=0)
    return destination


def parse_day(item_id: str, platform: str) -> dt.date | None:
    match = re.match(rf"{platform}11A1\.A(\d{{4}})(\d{{3}})\.", item_id)
    if not match:
        return None
    return dt.date(int(match.group(1)), 1, 1) + dt.timedelta(days=int(match.group(2)) - 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Временной ряд LST MODIS.")
    parser.add_argument("--start", default="2025-12-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--platform", default="MYD", choices=["MYD", "MOD"], help="MYD — Aqua, MOD — Terra")
    parser.add_argument("--out", default=None, help="базовое имя выходных файлов")
    args = parser.parse_args()
    cfg = kc.load_config()
    import planetary_computer as pc
    from pystac_client import Client

    grid = kc.master_grid(cfg)
    coarse = grid
    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        water_mask = src.read(1) > 0

    client = Client.open(STAC_URL, timeout=120, modifier=pc.sign_inplace)
    items = list(client.search(collections=[COLLECTION], bbox=list(kc.aoi_bbox(cfg)),
                               datetime=f"{args.start}/{args.end}", max_items=500).items())
    by_day: dict = {}
    for item in items:
        if not item.id.startswith(f"{args.platform}11A1"):
            continue
        day = parse_day(item.id, args.platform)
        if day is not None:
            by_day.setdefault(day, []).append(item)
    print(f"дней с данными: {len(by_day)} ({args.start} .. {args.end})")

    rows = []
    for day in sorted(by_day):
        day_acc = np.zeros((coarse["height"], coarse["width"]), "float32")
        night_acc = np.zeros_like(day_acc)
        day_qc = np.zeros((coarse["height"], coarse["width"]), dtype="uint8")
        night_qc = np.zeros((coarse["height"], coarse["width"]), dtype="uint8")
        for item in by_day[day]:
            for key, acc, qc_key, qc_acc in (("LST_Day_1km", day_acc, "QC_Day", day_qc),
                                             ("LST_Night_1km", night_acc, "QC_Night", night_qc)):
                data = reproject_band(item.assets[key].href, coarse)
                take = (data > 0) & (acc == 0)
                acc[take] = data[take]
                quality = reproject_band(item.assets[qc_key].href, coarse, dtype="uint8")
                qc_acc[take] = quality[take]
        record = {"date": day.isoformat()}
        for name, acc, qc in (("day", day_acc, day_qc), ("night", night_acc, night_qc)):
            celsius = acc * SCALE_K - 273.15
            valid = (acc > 0) & ((qc & 0b11) <= 1)
            for mask_name, mask in (("water", water_mask), ("land", ~water_mask)):
                sel = valid & mask
                record[f"{mask_name}_{name}"] = float(np.median(celsius[sel])) if sel.any() else None
            record[f"coverage_{name}"] = float(valid.mean())
        rows.append(record)
        print(f"  {day}: вода день {record['water_day'] and round(record['water_day'], 1)}, "
              f"вода ночь {record['water_night'] and round(record['water_night'], 1)}, "
              f"покрытие {record['coverage_day'] and round(100 * record['coverage_day'])} %")

    base = args.out or f"modis_timeseries_{args.start[:7]}_{args.platform.lower()}"
    csv_path = kc.ROOT / "output" / f"{base}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["date", "water_day", "water_night", "land_day", "land_night", "coverage_day", "coverage_night"]
    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write(",".join(header) + "\n")
        for record in rows:
            handle.write(",".join("" if record[key] is None else f"{record[key]:.2f}"
                                  if isinstance(record[key], float) else str(record[key])
                                  for key in header) + "\n")
    print(f"Сохранено: {csv_path.relative_to(kc.ROOT)}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    dates = [dt.date.fromisoformat(record["date"]) for record in rows]

    def series(key):
        return np.array([np.nan if record[key] is None else record[key] for record in rows], dtype="float32")

    def smooth(values, window=3):
        out = np.full_like(values, np.nan)
        for index in range(len(values)):
            chunk = values[max(0, index - window // 2): index + window // 2 + 1]
            chunk = chunk[np.isfinite(chunk)]
            if chunk.size:
                out[index] = np.median(chunk)
        return out

    water_day = smooth(series("water_day"))
    water_night = smooth(series("water_night"))
    land_day = smooth(series("land_day"))
    land_night = smooth(series("land_night"))

    fig, ax = plt.subplots(figsize=(13, 6.6), dpi=120, facecolor="white")
    ax.plot(dates, series("land_day"), "s", ms=3, color="#9ecae1", alpha=0.5)
    ax.plot(dates, series("land_night"), "s", ms=3, color="#6baed6", alpha=0.5)
    ax.plot(dates, water_day, "-o", ms=5, lw=2.2, color="#d7301f", label="вода, дневной пролёт")
    ax.plot(dates, water_night, "-o", ms=5, lw=2.2, color="#fc8d59", label="вода, ночной пролёт")
    ax.plot(dates, land_day, "--", lw=1.4, color="#2166ac", label="суша, день")
    ax.plot(dates, land_night, "--", lw=1.4, color="#67a9cf", label="суша, ночь")
    ax.axhline(0, color="black", lw=0.8, ls=":", alpha=0.6)
    ax.set_ylim(-36, 2)
    ax.annotate("похолодание 23–25.12\nдо −30 °C", xy=(dt.date(2025, 12, 24), -30),
                xytext=(dt.date(2025, 12, 26.5) if False else dt.date(2025, 12, 27), -33.5),
                fontsize=9, color="#444", arrowprops=dict(arrowstyle="->", color="#444", lw=1))
    ax.annotate("открытая вода теплее суши", xy=(dt.date(2025, 12, 8), -10.5),
                xytext=(dt.date(2025, 12, 2), -4.5), fontsize=9, color="#444",
                arrowprops=dict(arrowstyle="->", color="#444", lw=1))
    ax.set_ylabel("Температура поверхности, °C", fontsize=11)
    platform_name = "Terra" if args.platform == "MOD" else "Aqua"
    months = {1: "январь", 2: "февраль", 3: "март", 4: "апрель", 5: "май", 6: "июнь",
              7: "июль", 8: "август", 9: "сентябрь", 10: "октябрь", 11: "ноябрь", 12: "декабрь"}
    start_day = dt.date.fromisoformat(args.start)
    ax.set_title(f"Температура поверхности по MODIS {platform_name} — Камское водохранилище, "
                 f"{months[start_day.month]} {start_day.year}", fontsize=13)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower left")
    ax.tick_params(labelsize=9)
    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()
    png_path = kc.ROOT / "output" / f"{base}.png"
    fig.savefig(png_path)
    print(f"Сохранено: {png_path.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
