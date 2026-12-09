"""Разбор одной сцены NISAR GCOV: метаданные + превью над AOI + обзор кадра.

Нужен, чтобы быстро понять, что на сцене, не подключая её к общей сетке карты.
С флагом --grid дополнительно переносит сцену на единую сетку AOI, фильтрует
спекл и строит превью с увеличениями опасных участков (файлы в data/layers/
и output/, в реестр слоёв карты не попадают).

Запуск: .venv\Scripts\python.exe scripts\inspect_nisar_scene.py --date 2026-11-30 --grid
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402


def find_scene(date: str) -> Path:
    matches = sorted((kc.RAW_DIR / "nisar").glob(f"*{date.replace('-', '')}*.h5"))
    if not matches:
        raise SystemExit(f"Нет файла за {date} в data/raw/nisar")
    return matches[-1]


def print_identification(h5) -> None:
    print("Идентификация:")
    try:
        ident = h5["science/LSAR/identification"]
    except KeyError:
        print("  (группа identification не найдена)")
        return
    for key in ident.keys():
        try:
            value = ident[key][()]
        except Exception:  # noqa: BLE001
            continue
        if isinstance(value, np.ndarray):
            value = value.ravel().tolist()
            if len(value) > 6:
                value = value[:6] + ["..."]
        elif isinstance(value, bytes):
            value = value.decode("utf-8", "ignore")
        if key == "boundingPolygon" and isinstance(value, str):
            value = value[:60] + " ..."
        print(f"  {key:28s} {value}")


def compute_db(data: np.ndarray) -> np.ndarray:
    data = np.where(np.isfinite(data) & (data > 0), data, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(data)
    db[~np.isfinite(db)] = np.nan
    return db.astype("float32")


def smooth_db(power: np.ndarray) -> np.ndarray:
    """Медианный фильтр по мощности (как для Sentinel-1), затем перевод в дБ."""
    from scipy import ndimage

    finite = np.isfinite(power) & (power > 0)
    if not finite.any():
        return np.full(power.shape, np.nan, dtype="float32")
    filled = np.where(finite, power, float(np.median(power[finite]))).astype("float32")
    smoothed = ndimage.median_filter(filled, size=3)
    out = (10.0 * np.log10(np.maximum(smoothed, 1e-12))).astype("float32")
    out[~finite] = np.nan
    return out


def save_aoi_preview(path: Path, panels: list, extent_km: tuple, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(13, 7), dpi=110, squeeze=False)
    for ax, (label, image, lo, hi) in zip(axes[0], panels):
        ax.imshow(image, cmap="gray", vmin=lo, vmax=hi, extent=extent_km, origin="upper",
                  interpolation="nearest")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("X, км", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.contour(np.isfinite(image), levels=[0.5], colors="yellow", linewidths=0.5,
                   extent=extent_km, origin="upper")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def save_frame_overview(path: Path, panels: list, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(12, 6), dpi=110, squeeze=False)
    for ax, (label, image, lo, hi) in zip(axes[0], panels):
        ax.imshow(image, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        ax.set_title(label, fontsize=9)
        ax.tick_params(labelsize=6)
        h, w = image.shape
        ax.text(0.01, 0.99, f"{w}x{h}", transform=ax.transAxes, fontsize=7, color="yellow",
                va="top")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def grid_preview(cfg: dict, co_power: np.ndarray, cross_power: np.ndarray, to_source,
                 pol_names: tuple, sid: str) -> None:
    """Переносит сцену на единую сетку, фильтрует спекл и рисует превью с увеличениями."""
    import rasterio

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rasterio.warp import transform as warp_transform

    from process_layers import SAR_FLOOR_DB, resample_to_grid, sar_region, stretch_bounds

    grid = kc.master_grid(cfg)
    height, width = grid["height"], grid["width"]
    co_acc = np.full((height, width), np.nan, dtype="float32")
    cross_acc = np.full((height, width), np.nan, dtype="float32")
    resample_to_grid(co_power, to_source, grid, co_acc, 0, 0)
    resample_to_grid(cross_power, to_source, grid, cross_acc, 0, 0)

    water_path = kc.LAYER_DIR / "water_mask.tif"
    water = None
    if water_path.exists():
        with rasterio.open(water_path) as src:
            water = src.read(1) > 0
        if water.shape != co_acc.shape:
            water = None

    co_db, cross_db = smooth_db(co_acc), smooth_db(cross_acc)
    valid = np.isfinite(co_db)
    region = sar_region(valid, water)
    co_lo, co_hi = stretch_bounds(co_db, region)
    co_lo = max(co_lo, SAR_FLOOR_DB)
    cross_lo, cross_hi = stretch_bounds(cross_db, region)
    cross_lo = max(cross_lo, SAR_FLOOR_DB)

    for name, arr in ((pol_names[0], co_db), (pol_names[1], cross_db)):
        out_tif = kc.LAYER_DIR / f"nisar_aoi_{name.lower()}_db_{sid}.tif"
        profile = {"driver": "GTiff", "height": height, "width": width, "count": 1,
                   "dtype": "float32", "crs": grid["crs"], "transform": grid["transform"],
                   "nodata": np.nan, "compress": "deflate", "predictor": 3}
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(arr, 1)
        print(f"Сохранено: {out_tif.relative_to(kc.ROOT)}")

    # статистика по акватории
    if water is not None:
        inside = water & np.isfinite(co_db)
        q = np.nanpercentile(co_db[inside], [10, 25, 50, 75, 90]) if inside.any() else []
        print(f"{pol_names[0]} по акватории: медиана {q[2]:.1f} дБ, 10-90% {q[0]:.1f}..{q[4]:.1f} дБ" if inside.any() else "")


    tf = grid["transform"]
    extent = (tf.c / 1000.0, (tf.c + tf.a * width) / 1000.0,
              (tf.f - tf.a * height) / 1000.0, tf.f / 1000.0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), dpi=110, squeeze=False)
    for ax, (name, arr, lo, hi) in zip(axes[0], [(pol_names[0], co_db, co_lo, co_hi),
                                                 (pol_names[1], cross_db, cross_lo, cross_hi)]):
        ax.imshow(arr, cmap="gray", vmin=lo, vmax=hi, extent=extent, origin="upper",
                  interpolation="nearest")
        if water is not None:
            ax.contour(water, levels=[0.5], colors="cyan", linewidths=0.4, extent=extent, origin="upper")
        ax.set_title(f"{name}, {lo:.0f}..{hi:.0f} дБ", fontsize=10)
        ax.set_xlabel("X, км", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"NISAR {pol_names[0]}/{pol_names[1]} — {sid}, единая сетка AOI", fontsize=11)
    fig.tight_layout()
    out = kc.ROOT / "output" / f"nisar_scene_{sid}_grid.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")

    # увеличения опасных участков
    sites = [s for s in cfg.get("key_sites", []) if s.get("zone") and s.get("level") in ("danger", "warning")]
    if not sites:
        return
    fig, axes = plt.subplots(1, len(sites), figsize=(5.0 * len(sites), 5.0), dpi=120, squeeze=False)
    for ax, site in zip(axes[0], sites):
        lon, lat = warp_transform("EPSG:4326", grid["crs"], [site["lon"]], [site["lat"]])
        col = int((lon[0] - tf.c) / tf.a)
        row = int((tf.f - lat[0]) / tf.a)
        half = int(3000.0 / abs(tf.a))
        r0, r1 = max(row - half, 0), min(row + half, height)
        c0, c1 = max(col - half, 0), min(col + half, width)
        chunk = co_db[r0:r1, c0:c1]
        if chunk.size == 0:
            ax.set_axis_off()
            continue
        zext = (c0 * tf.a / 1000.0, c1 * tf.a / 1000.0, (tf.f - r1 * tf.a) / 1000.0, (tf.f - r0 * tf.a) / 1000.0)
        ax.imshow(chunk, cmap="gray", vmin=co_lo, vmax=co_hi, extent=zext, origin="upper",
                  interpolation="nearest")
        if water is not None:
            ax.contour(water[r0:r1, c0:c1], levels=[0.5], colors="cyan", linewidths=0.5,
                       extent=zext, origin="upper")
        ax.set_title(f"{site['name']}, {pol_names[0]}", fontsize=9)
        ax.set_xlabel("X, км", fontsize=7)
        ax.set_ylabel("Y, км", fontsize=7)
        ax.tick_params(labelsize=6)
    fig.suptitle(f"NISAR {pol_names[0]} — {sid}: опасные участки", fontsize=11)
    fig.tight_layout()
    out = kc.ROOT / "output" / f"nisar_scene_{sid}_sites.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Разбор сцены NISAR GCOV.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--date", help="дата сцены, YYYY-MM-DD")
    group.add_argument("--path", help="путь к файлу .h5")
    parser.add_argument("--sid", default=None, help="суффикс имени выходных файлов")
    parser.add_argument("--grid", action="store_true", help="дополнительно перенести на единую сетку AOI")
    parser.add_argument("--freq", default="A", choices=["A", "B"], help="частотный блок GCOV (A — 20 м, B — 80 м)")
    args = parser.parse_args()
    cfg = kc.load_config()

    path = Path(args.path) if args.path else find_scene(args.date)
    sid = args.sid or (args.date.replace("-", "") if args.date else path.stem.split("_")[-1][:8])
    if args.freq != "A":
        sid = f"{sid}_f{args.freq.lower()}"
    print(f"Файл: {path.name} ({path.stat().st_size / 1e9:.2f} ГБ)")

    import h5py
    from rasterio.warp import transform_bounds

    from process_layers import index_range, nisar_epsg, nisar_noise_floor, read_gcov_slab

    with h5py.File(path, "r") as h5:
        print_identification(h5)
        grid_group = h5[f"science/LSAR/GCOV/grids/frequency{args.freq}"]
        datasets = list(grid_group.keys())
        crs = nisar_epsg(grid_group)
        x = np.asarray(grid_group["xCoordinates"], dtype="float64")
        y = np.asarray(grid_group["yCoordinates"], dtype="float64")
        if "HHHH" in datasets:
            pol_names, co_ds, cross_ds = ("HH", "HV"), "HHHH", "HVHV"
        elif "VVVV" in datasets:
            pol_names, co_ds, cross_ds = ("VV", "VH"), "VVVV", "HVHV"
        else:
            raise SystemExit(f"Нет HHHH/VVVV в grids/frequencyA: {datasets}")
        print(f"\nБлок frequency{args.freq}: {crs}, массив {len(x)} x {len(y)} пикселей, шаг {np.abs(np.diff(x)).mean():.1f} м")
        print(f"Поляризации: {pol_names[0]}/{pol_names[1]} ({co_ds}, {cross_ds})")
        noise = nisar_noise_floor(h5, f"frequency{args.freq}")
        if noise:
            print("Шумовой порог NEB: " + ", ".join(f"{p} {v:.1f} дБ" for p, v in noise.items()))
            if max(noise.values()) > -18.0:
                print("  ВНИМАНИЕ: высокий шумовой порог — кросс-поляризация может быть шумовой, "
                      "проверьте frequencyB")

        left, bottom, right, top = transform_bounds("EPSG:4326", crs, *kc.aoi_bbox(cfg), densify_pts=21)
        cols = index_range(x, left, right)
        rows = index_range(y, bottom, top)
        xs = x[cols[0]:cols[1]]
        ys = y[rows[0]:rows[1]]
        if len(xs) == 0 or len(ys) == 0:
            raise SystemExit("AOI не пересекается со сценой")
        if cols[2]:
            xs = xs[::-1]
        if rows[2]:
            ys = ys[::-1]
        print(f"AOI в проекции сцены: {left:.0f}..{right:.0f} / {bottom:.0f}..{top:.0f}")
        print(f"Фрагмент AOI: {len(xs)} x {len(ys)} пикселей")

        co_slab = read_gcov_slab(grid_group[co_ds], rows, cols)
        cross_slab = read_gcov_slab(grid_group[cross_ds], rows, cols)
        co_slab = np.where(np.isfinite(co_slab) & (co_slab > 0), co_slab, np.nan)
        cross_slab = np.where(np.isfinite(cross_slab) & (cross_slab > 0), cross_slab, np.nan)

        step = max(int(round((x.max() - x.min()) / 900.0)), 1)
        co_frame = compute_db(np.asarray(grid_group[co_ds][::step, ::step], dtype="float32"))
        cross_frame = compute_db(np.asarray(grid_group[cross_ds][::step, ::step], dtype="float32"))

    co_aoi_db, cross_aoi_db = compute_db(co_slab), compute_db(cross_slab)
    panels, frame_panels = [], []
    for name, arr, frame in zip(pol_names, (co_aoi_db, cross_aoi_db), (co_frame, cross_frame)):
        for target, image, tag in ((panels, arr, "AOI"), (frame_panels, frame, "кадр")):
            valid = np.isfinite(image)
            lo, hi = np.nanpercentile(image[valid], [2, 98]) if valid.any() else (-25.0, 0.0)
            target.append((f"{name}, {lo:.0f}..{hi:.0f} дБ", image, lo, hi))
        print(f"{name}: {panels[-1][2]:.1f}..{panels[-1][3]:.1f} дБ над AOI, данных {np.isfinite(arr).mean() * 100:.0f}%")

    extent_km = (xs.min() / 1000.0, xs.max() / 1000.0, ys.min() / 1000.0, ys.max() / 1000.0)
    out = kc.ROOT / "output" / f"nisar_scene_{sid}_aoi.png"
    save_aoi_preview(out, panels, extent_km, f"NISAR {pol_names[0]}/{pol_names[1]} — {sid}, фрагмент AOI ({crs})")
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")

    out_frame = kc.ROOT / "output" / f"nisar_scene_{sid}_frame.png"
    save_frame_overview(out_frame, frame_panels, f"NISAR {pol_names[0]}/{pol_names[1]} — {sid}, весь кадр (шаг {step} px)")
    print(f"Сохранено: {out_frame.relative_to(kc.ROOT)}")

    if args.grid:
        def to_source(gx, gy, xs=xs, ys=ys, crs=crs, grid=kc.master_grid(cfg)):
            if crs != grid["crs"]:
                from rasterio.warp import transform as warp_transform
                tx, ty = warp_transform(grid["crs"], crs, gx.ravel().tolist(), gy.ravel().tolist())
                gx = np.asarray(tx).reshape(gx.shape)
                gy = np.asarray(ty).reshape(gy.shape)
            cols_f = np.interp(gx.ravel(), xs, np.arange(len(xs), dtype="float64")).reshape(gx.shape)
            rows_f = np.interp(gy.ravel(), ys, np.arange(len(ys), dtype="float64")).reshape(gy.shape)
            return cols_f, rows_f

        grid_preview(cfg, co_slab, cross_slab, to_source, pol_names, sid)


if __name__ == "__main__":
    main()
