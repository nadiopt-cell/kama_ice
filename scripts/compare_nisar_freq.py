"""Сравнение двух сцен NISAR GCOV за разные даты (HH/HV, дБ) на единой сетке.

Частотный блок выбирается по NEB (как в process_layers.choose_nisar_frequency):
если frequencyA шумовой — frequencyB (80 м). Печатает медианы по акватории и зонам,
строит превью: HH до/после, ΔHH после медианного фильтра, HV после.

Запуск:
  .venv\Scripts\python.exe scripts\compare_nisar_freq.py \
      --a data/raw/nisar/NISAR_L2_PR_GCOV_037_012_A_031_2005_DHDH_A_20261130T003747_20261130T003822_P05036_N_F_J_001.h5 \
      --b data/raw/nisar/NISAR_L2_PR_GCOV_038_012_A_031_2005_DHDH_A_20261212T003747_20261212T003823_P05036_N_F_J_001.h5
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402
from process_layers import (  # noqa: E402
    choose_nisar_frequency, index_range, nisar_epsg, read_gcov_slab, resample_to_grid)

ZONES = {
    "Камское русло (Пермь–Переволоки)": (440.0, 466.0, 6429.0, 6446.0),
    "Центральный плёс": (455.0, 480.0, 6446.0, 6470.0),
    "Западные рукава (Левшино)": (448.0, 472.0, 6470.0, 6501.0),
    "Чусовской залив": (466.0, 491.0, 6435.0, 6466.0),
    "Шлейф ГРЭС (Переволоки)": (458.0, 463.0, 6444.0, 6450.0),
}


def scene_to_grid(path: Path, cfg: dict, grid: dict, logger, freq: str | None = None):
    """Читает HH/HV из HDF5 и переносит на единую сетку. Возвращает (hh_db, hv_db, freq)."""
    import h5py
    with h5py.File(path, "r") as h5:
        if freq is None:
            freq = choose_nisar_frequency(h5, logger, path.name)
        group = h5[f"science/LSAR/GCOV/grids/{freq}"]
        datasets = list(group.keys())
        if "HHHH" in datasets:
            co_ds, cross_ds = "HHHH", "HVHV"
        elif "VVVV" in datasets:
            co_ds, cross_ds = "VVVV", "HVHV"
        else:
            raise SystemExit(f"нет HHHH/VVVV в {path.name}: {datasets}")
        crs = nisar_epsg(group)
        x = np.asarray(group["xCoordinates"], dtype="float64")
        y = np.asarray(group["yCoordinates"], dtype="float64")
        from rasterio.warp import transform_bounds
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
        step = float(np.median(np.abs(np.diff(xs))))
        logger.info("%s: %s, шаг %.0f м", path.name[:40], freq, step)

    from rasterio.warp import transform as warp_transform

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
    shape = (grid["height"], grid["width"])
    co_acc = np.full(shape, np.nan, dtype="float32")
    cross_acc = np.full(shape, np.nan, dtype="float32")
    resample_to_grid(co_slab, to_source, grid, co_acc, 0, 0)
    resample_to_grid(cross_slab, to_source, grid, cross_acc, 0, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        hh = (10.0 * np.log10(co_acc)).astype("float32")
        hv = (10.0 * np.log10(cross_acc)).astype("float32")
    hh[~np.isfinite(hh)] = np.nan
    hv[~np.isfinite(hv)] = np.nan
    return hh, hv, freq


def scene_date(path: Path) -> str:
    """Дата съёмки из имени файла: '12.12'."""
    import re
    m = re.search(r"_(\d{8})T\d{6}_", path.stem)
    return f"{m.group(1)[6:8]}.{m.group(1)[4:6]}" if m else "?"


def median9(arr: np.ndarray) -> np.ndarray:
    return ndimage.median_filter(np.nan_to_num(arr, nan=-99.0), size=9)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--freq", default=None, choices=["frequencyA", "frequencyB"])
    parser.add_argument("--out", default="output/compare_nisar_12.png")
    args = parser.parse_args()

    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    tf = grid["transform"]
    logger = logging.getLogger("compare_nisar")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    path_a, path_b = kc.ROOT / args.a, kc.ROOT / args.b
    hh_a, hv_a, freq_a = scene_to_grid(path_a, cfg, grid, logger, args.freq)
    hh_b, hv_b, freq_b = scene_to_grid(path_b, cfg, grid, logger, args.freq)

    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        water = src.read(1) > 0.5

    hh_a_s, hh_b_s = median9(hh_a), median9(hh_b)
    hv_a_s, hv_b_s = median9(hv_a), median9(hv_b)
    valid = water & (hh_a_s > -60) & (hh_b_s > -60)

    print(f"\nЧастоты: A={freq_a}, B={freq_b}")
    print(f"Акватория (медиана, дБ): HH {np.nanmedian(hh_a_s[valid]):.1f} -> "
          f"{np.nanmedian(hh_b_s[valid]):.1f} (Δ {np.nanmedian((hh_b_s - hh_a_s)[valid]):+.1f}); "
          f"HV {np.nanmedian(hv_a_s[valid]):.1f} -> {np.nanmedian(hv_b_s[valid]):.1f} "
          f"(Δ {np.nanmedian((hv_b_s - hv_a_s)[valid]):+.1f})")

    print(f"\n{'зона':36s} {'HH до':>7s} {'HH после':>9s} {'ΔHH':>6s} {'HV до':>7s} "
          f"{'HV после':>9s} {'ΔHV':>6s}   px")
    for name, (x0, x1, y0, y1) in ZONES.items():
        c0 = max(int((x0 * 1000.0 - tf.c) / tf.a), 0)
        c1 = min(int((x1 * 1000.0 - tf.c) / tf.a), grid["width"])
        r0 = max(int((tf.f - y1 * 1000.0) / tf.a), 0)
        r1 = min(int((tf.f - y0 * 1000.0) / tf.a), grid["height"])
        sl = (slice(r0, r1), slice(c0, c1))
        m = valid[sl]
        if m.sum() < 500:
            print(f"{name:36s}  мало данных")
            continue
        a_hh, b_hh = hh_a_s[sl][m], hh_b_s[sl][m]
        a_hv, b_hv = hv_a_s[sl][m], hv_b_s[sl][m]
        print(f"{name:36s} {np.median(a_hh):7.1f} {np.median(b_hh):9.1f} "
              f"{np.median(b_hh - a_hh):+6.1f} {np.median(a_hv):7.1f} {np.median(b_hv):9.1f} "
              f"{np.median(b_hv - a_hv):+6.1f}   {int(m.sum())}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extent = (tf.c / 1000, (tf.c + tf.a * grid["width"]) / 1000,
              (tf.f + tf.e * grid["height"]) / 1000, tf.f / 1000)
    delta = np.where(valid, hh_b_s - hh_a_s, np.nan)
    lo = np.nanpercentile(hh_a_s[valid], 2)
    hi = np.nanpercentile(np.concatenate([hh_a_s[valid], hh_b_s[valid]]), 98)

    fig, axes = plt.subplots(2, 2, figsize=(14, 15), dpi=100)
    for ax, arr, title in ((axes[0, 0], np.where(valid, hh_a_s, np.nan), f"HH, {scene_date(path_a)} ({freq_a})"),
                           (axes[0, 1], np.where(valid, hh_b_s, np.nan), f"HH, {scene_date(path_b)} ({freq_b})")):
        im = ax.imshow(arr, cmap="gray", vmin=lo, vmax=hi, extent=extent, origin="upper",
                       interpolation="nearest")
        ax.set_title(title + ", дБ", fontsize=12)
        ax.tick_params(labelsize=8)
        fig.colorbar(im, ax=ax, shrink=0.75, label="дБ")
    ax = axes[1, 0]
    im = ax.imshow(delta, cmap="RdBu_r", vmin=-5, vmax=5, extent=extent, origin="upper",
                   interpolation="nearest")
    ax.set_title("ΔHH (после − до), медианный фильтр 9×9, дБ", fontsize=12)
    ax.tick_params(labelsize=8)
    fig.colorbar(im, ax=ax, shrink=0.75, label="дБ")
    ax = axes[1, 1]
    im = ax.imshow(np.where(valid, hv_b_s, np.nan), cmap="gray",
                   vmin=np.nanpercentile(hv_b_s[valid], 2), vmax=np.nanpercentile(hv_b_s[valid], 98),
                   extent=extent, origin="upper", interpolation="nearest")
    ax.set_title(f"HV, {scene_date(path_b)} ({freq_b}), дБ", fontsize=12)
    ax.tick_params(labelsize=8)
    fig.colorbar(im, ax=ax, shrink=0.75, label="дБ")
    fig.tight_layout()
    out = kc.ROOT / args.out
    fig.savefig(out)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
