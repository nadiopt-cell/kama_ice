"""Превью нового снимка Sentinel-1: VV/VH 05.12 vs 17.12, Dual-Pol RGB и разница.

Запуск: .venv\Scripts\python.exe scripts\preview_s1.py --date 20261217 --prev 20261205
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402


def read(path: Path):
    with rasterio.open(path) as src:
        return src.read().astype("float32"), src.bounds, src.transform


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default="20261217")
    parser.add_argument("--prev", default="20261205")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = kc.load_config()

    vv, bounds, tf = read(kc.LAYER_DIR / f"s1_vv_db_{args.date}.tif")
    vh, _, _ = read(kc.LAYER_DIR / f"s1_vh_db_{args.date}.tif")
    rgb, _, _ = read(kc.LAYER_DIR / f"s1_dualpol_rgb_{args.date}.tif")
    rgb = np.clip(rgb, 0, 255).astype("uint8")
    vv_p, _, _ = read(kc.LAYER_DIR / f"s1_vv_db_{args.prev}.tif")
    vh_p, _, _ = read(kc.LAYER_DIR / f"s1_vh_db_{args.prev}.tif")
    vv, vh, vv_p, vh_p = vv[0], vh[0], vv_p[0], vh_p[0]
    extent = (bounds.left / 1000, bounds.right / 1000, bounds.bottom / 1000, bounds.top / 1000)

    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        water = src.read(1) > 0.5
    ok = np.isfinite(vv) & np.isfinite(vv_p) & (vv > -60) & (vv_p > -60)
    print(f"вода: VV {args.prev} медиана {np.nanmedian(vv_p[water & ok]):.1f} дБ, "
          f"{args.date} медиана {np.nanmedian(vv[water & ok]):.1f} дБ")
    print(f"      VH {args.prev} медиана {np.nanmedian(vh_p[water & ok]):.1f} дБ, "
          f"{args.date} медиана {np.nanmedian(vh[water & ok]):.1f} дБ")
    print(f"      ΔVV медиана {np.nanmedian((vv - vv_p)[water & ok]):+.1f} дБ, "
          f"ΔVH медиана {np.nanmedian((vh - vh_p)[water & ok]):+.1f} дБ")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16, 12), dpi=100)
    panels = [
        (vv_p, "VV, " + args.prev[:4] + "." + args.prev[4:6], "viridis", -25, -5, None),
        (vv, "VV, " + args.date[:4] + "." + args.date[4:6], "viridis", -25, -5, None),
        (None, f"Dual-Pol RGB, {args.date[:4]}.{args.date[4:6]}", None, None, None,
         np.moveaxis(rgb, 0, -1)),
        (vh_p, "VH, " + args.prev[:4] + "." + args.prev[4:6], "viridis", -30, -10, None),
        (vh, "VH, " + args.date[:4] + "." + args.date[4:6], "viridis", -30, -10, None),
        (vv - vv_p, "ΔVV (новый − старый), дБ", "RdBu_r", -5, 5, None),
    ]
    cols, rows = kc.wgs84_to_grid(cfg, [cfg["key_sites"][1]["lon"]], [cfg["key_sites"][1]["lat"]]) \
        if hasattr(kc, "wgs84_to_grid") else (None, None)
    for ax, (arr, title, cmap, vmin, vmax, rgb_img) in zip(axes.ravel(), panels):
        if rgb_img is not None:
            ax.imshow(rgb_img, extent=extent, origin="upper", interpolation="nearest")
        else:
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent,
                           origin="upper", interpolation="nearest")
            fig.colorbar(im, ax=ax, shrink=0.75, label="дБ")
        ax.set_title(title, fontsize=11)
        ax.tick_params(labelsize=7)
    fig.suptitle("Sentinel-1 GRD, Kama Reservoir: 05.12 vs 17.12.2026", fontsize=14)
    fig.tight_layout()
    out = kc.ROOT / (args.out or f"output/s1_{args.date}_overview.png")
    fig.savefig(out)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")
    zoom_figure(kc, args, vv, vh, vv_p, vh_p, rgb, bounds, tf)


def zoom_figure(kc, args, vv, vh, vv_p, vh_p, rgb, bounds, tf):
    """Крупный план русла: VV до/после, ΔVV и Dual-Pol RGB."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0, x1, y0, y1 = 448.0, 491.0, 6430.0, 6501.0
    col0 = int((x0 * 1000.0 - tf.c) / tf.a)
    col1 = int((x1 * 1000.0 - tf.c) / tf.a) + 1
    row0 = int((tf.f - y1 * 1000.0) / abs(tf.e))
    row1 = int((tf.f - y0 * 1000.0) / abs(tf.e)) + 1
    extent = (tf.c / 1000 + col0 * tf.a / 1000, tf.c / 1000 + (col1 - 1) * tf.a / 1000,
              tf.f / 1000 - (row1 - 1) * abs(tf.e) / 1000, tf.f / 1000 - row0 * abs(tf.e) / 1000)
    sl = (slice(row0, row1), slice(col0, col1))

    fig, axes = plt.subplots(2, 2, figsize=(14, 15), dpi=100)
    panels = [
        (vv_p[sl], f"VV, {args.prev[:4]}.{args.prev[4:6]}", "viridis", -27, -14, None),
        (vv[sl], f"VV, {args.date[:4]}.{args.date[4:6]}", "viridis", -27, -14, None),
        ((vv - vv_p)[sl], "ΔVV (новый − старый), дБ", "RdBu_r", -3, 3, None),
        (None, f"Dual-Pol RGB, {args.date[:4]}.{args.date[4:6]}", None, None, None,
         np.moveaxis(rgb[:, row0:row1, col0:col1], 0, -1)),
    ]
    for ax, (arr, title, cmap, vmin, vmax, rgb_img) in zip(axes.ravel(), panels):
        if rgb_img is not None:
            ax.imshow(rgb_img, extent=extent, origin="upper", interpolation="nearest")
        else:
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent,
                           origin="upper", interpolation="nearest")
            fig.colorbar(im, ax=ax, shrink=0.75, label="дБ")
        ax.set_title(title, fontsize=12)
        ax.tick_params(labelsize=8)
    fig.suptitle("Sentinel-1: русло Камского водохранилища, 05.12 vs 17.12.2026", fontsize=14)
    fig.tight_layout()
    out = kc.ROOT / f"output/s1_{args.date}_zoom.png"
    fig.savefig(out)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
