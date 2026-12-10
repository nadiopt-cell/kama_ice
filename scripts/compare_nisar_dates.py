"""Сравнение двух слоёв NISAR HH по датам: A, B и разность B − A.

Запуск: .venv\Scripts\python.exe scripts\compare_nisar_dates.py \
           --a data/layers/nisar_hh_db_20261130.tif --b data/layers/nisar_hh_db_20261207.tif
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


def read(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение двух дат NISAR.")
    parser.add_argument("--a", default="data/layers/nisar_hh_db_20261130.tif")
    parser.add_argument("--b", default="data/layers/nisar_hh_db_20261207.tif")
    parser.add_argument("--out", default="output/compare_nisar_dates.png")
    args = parser.parse_args()
    cfg = kc.load_config()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = kc.master_grid(cfg)
    tf = grid["transform"]
    water = read(kc.LAYER_DIR / "water_mask.tif") > 0
    region = dilate_mask(water, 20)
    a, b = read(kc.ROOT / args.a), read(kc.ROOT / args.b)
    common = np.isfinite(a) & np.isfinite(b) & region
    lo, hi = stretch_bounds(a, common if common.any() else region)
    lo = max(lo, SAR_FLOOR_DB)
    diff = b - a
    diff[~common] = np.nan
    if common.any():
        values = diff[common]
        print(f"ΔHH (B − A) по акватории: медиана {np.median(values):+.1f} дБ, "
              f"10–90 % {np.percentile(values, 10):+.1f}..{np.percentile(values, 90):+.1f} дБ")
        print(f"|Δ| > 2 дБ: {100 * float((np.abs(values) > 2).mean()):.0f} % пикселей")
        print(f"Покрытие акватории: A {100 * (np.isfinite(a) & water).sum() / water.sum():.0f} %, "
              f"B {100 * (np.isfinite(b) & water).sum() / water.sum():.0f} %, "
              f"общая область {100 * (common & water).sum() / water.sum():.0f} %")

    extent = (tf.c / 1000.0, (tf.c + tf.a * grid["width"]) / 1000.0,
              (tf.f - tf.a * grid["height"]) / 1000.0, tf.f / 1000.0)
    fig, axes = plt.subplots(1, 3, figsize=(18, 7.5), dpi=110)
    for ax, (title, data, vmin, vmax, cmap) in zip(axes, (
            (f"A: {Path(args.a).stem}", a, lo, hi, "gray"),
            (f"B: {Path(args.b).stem}", b, lo, hi, "gray"),
            ("ΔHH = B − A, дБ", diff, -4, 4, "RdBu_r"))):
        image = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, origin="upper",
                          interpolation="nearest")
        ax.contour(water, levels=[0.5], colors="cyan", linewidths=0.4, extent=extent, origin="upper")
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelsize=7)
        fig.colorbar(image, ax=ax, shrink=0.75)
    fig.suptitle("NISAR HH: сравнение дат (акватория)", fontsize=11)
    fig.tight_layout()
    out = kc.ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
