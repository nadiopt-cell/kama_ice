"""Сравнение сцены NISAR с Sentinel-1 над AOI и в опасных зонах.

Нужен для быстрой глазной оценки: где лёд, где открытая вода, совпадает ли
геопривязка. Работает по готовым слоям из data/layers (общая сетка AOI).

Запуск: .venv\Scripts\python.exe scripts\compare_nisar_s1_zoom.py
       [--nisar data/layers/nisar_aoi_hh_db_20261130_fb.tif] [--s1 data/layers/s1_vv_db_20261205.tif]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402
from process_layers import SAR_FLOOR_DB, dilate_mask, stretch_bounds  # noqa: E402


def load(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser(description="NISAR против Sentinel-1 в опасных зонах.")
    parser.add_argument("--nisar", default="data/layers/nisar_aoi_hh_db_20261130_fb.tif")
    parser.add_argument("--s1", default="data/layers/s1_vv_db_20261205.tif")
    parser.add_argument("--out", default="output/compare_nisar_s1_zones.png")
    args = parser.parse_args()
    cfg = kc.load_config()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rasterio.warp import transform as warp_transform

    grid = kc.master_grid(cfg)
    tf = grid["transform"]
    water = load(kc.LAYER_DIR / "water_mask.tif") > 0
    region = dilate_mask(water, 20)

    ni, s1 = load(kc.ROOT / args.nisar), load(kc.ROOT / args.s1)
    pairs = []
    for name, arr in (("NISAR 30.11 HH (freq B)", ni), ("S1 05.12 VV", s1)):
        valid = np.isfinite(arr)
        reg = region & valid
        if reg.sum() < 1000:
            reg = valid
        lo, hi = stretch_bounds(arr, reg)
        pairs.append((name, arr, max(lo, SAR_FLOOR_DB), hi))
        print(f"{name}: {lo:.1f}..{hi:.1f} дБ")

    extent = (tf.c / 1000.0, (tf.c + tf.a * grid["width"]) / 1000.0,
              (tf.f - tf.a * grid["height"]) / 1000.0, tf.f / 1000.0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 7.5), dpi=110)
    for ax, (name, arr, lo, hi) in zip(axes, pairs):
        ax.imshow(arr, cmap="gray", vmin=lo, vmax=hi, extent=extent, origin="upper", interpolation="nearest")
        ax.contour(water, levels=[0.5], colors="cyan", linewidths=0.5, extent=extent, origin="upper")
        ax.set_title(f"{name} ({lo:.0f}..{hi:.0f} дБ)", fontsize=10)
        ax.set_xlabel("X, км", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle("NISAR 30.11 против Sentinel-1 05.12, акватория с маской OSM", fontsize=11)
    fig.tight_layout()
    out = kc.ROOT / args.out
    fig.savefig(out)
    plt.close(fig)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")

    sites = [s for s in cfg.get("key_sites", []) if s["id"] in ("golovanovo", "chusovoy_lower", "kama_gres_dobryanka")]
    if not sites:
        return
    fig, axes = plt.subplots(len(pairs), len(sites), figsize=(4.6 * len(sites), 4.4 * len(pairs)), dpi=120, squeeze=False)
    for r, (name, arr, lo, hi) in enumerate(pairs):
        for c, site in enumerate(sites):
            ax = axes[r][c]
            lon, lat = warp_transform("EPSG:4326", grid["crs"], [site["lon"]], [site["lat"]])
            col = int((lon[0] - tf.c) / tf.a)
            row = int((tf.f - lat[0]) / tf.a)
            half = int(3000.0 / abs(tf.a))
            r0, r1 = max(row - half, 0), min(row + half, grid["height"])
            c0, c1 = max(col - half, 0), min(col + half, grid["width"])
            zext = (c0 * tf.a / 1000.0, c1 * tf.a / 1000.0,
                    (tf.f - r1 * tf.a) / 1000.0, (tf.f - r0 * tf.a) / 1000.0)
            ax.imshow(arr[r0:r1, c0:c1], cmap="gray", vmin=lo, vmax=hi, extent=zext, origin="upper",
                      interpolation="nearest")
            ax.contour(water[r0:r1, c0:c1], levels=[0.5], colors="cyan", linewidths=0.6,
                       extent=zext, origin="upper")
            ax.set_title(f"{name}\n{site['name']}", fontsize=8)
            ax.tick_params(labelsize=6)
    fig.suptitle("NISAR 30.11 (HH) и Sentinel-1 05.12 (VV): опасные участки", fontsize=11)
    fig.tight_layout()
    out2 = (kc.ROOT / args.out).with_name(Path(args.out).stem + "_sites.png")
    fig.savefig(out2)
    plt.close(fig)
    print(f"Сохранено: {out2.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
