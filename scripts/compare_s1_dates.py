"""Сравнение двух снимков Sentinel-1 по акватории: VV/VH, Δ и зоны.

Оба снимка S1C, один и тот же пролёт ~02:30 UTC (одинаковая геометрия),
поэтому разница в дБ осмысленна. Спекл подавляется медианным фильтром.

Запуск: .venv\Scripts\python.exe scripts\compare_s1_dates.py --a 20261205 --b 20261217
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

# зоны акватории: x0, x1, y0, y1 (км, UTM 40N)
ZONES = {
    "Камское русло (Пермь–Переволоки)": (440.0, 466.0, 6429.0, 6446.0),
    "Центральный плёс": (455.0, 480.0, 6446.0, 6470.0),
    "Западные рукава (Левшино)": (448.0, 472.0, 6470.0, 6501.0),
    "Чусовской залив": (466.0, 491.0, 6435.0, 6466.0),
    "Шлейф ГРЭС (Переволоки)": (458.0, 463.0, 6444.0, 6450.0),
}


def read_layer(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", default="20261205")
    parser.add_argument("--b", default="20261217")
    args = parser.parse_args()

    grid = kc.master_grid(kc.load_config())
    tf = grid["transform"]
    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        water = src.read(1) > 0.5

    vv_a = read_layer(kc.LAYER_DIR / f"s1_vv_db_{args.a}.tif")
    vv_b = read_layer(kc.LAYER_DIR / f"s1_vv_db_{args.b}.tif")
    vh_a = read_layer(kc.LAYER_DIR / f"s1_vh_db_{args.a}.tif")
    vh_b = read_layer(kc.LAYER_DIR / f"s1_vh_db_{args.b}.tif")

    # спекл: медианный фильтр 5x5
    vv_a_s = ndimage.median_filter(np.nan_to_num(vv_a, nan=-99.0), size=5)
    vv_b_s = ndimage.median_filter(np.nan_to_num(vv_b, nan=-99.0), size=5)
    vh_a_s = ndimage.median_filter(np.nan_to_num(vh_a, nan=-99.0), size=5)
    vh_b_s = ndimage.median_filter(np.nan_to_num(vh_b, nan=-99.0), size=5)
    valid = water & (vv_a_s > -60) & (vv_b_s > -60)

    print(f"Акватория, медианы: VV {args.a} {np.median(vv_a_s[valid]):.1f} -> "
          f"{args.b} {np.median(vv_b_s[valid]):.1f} дБ; "
          f"VH {np.median(vh_a_s[valid]):.1f} -> {np.median(vh_b_s[valid]):.1f} дБ")
    print(f"{'зона':40s} {'VV ' + args.a:>9s} {'VV ' + args.b:>9s} {'ΔVV':>7s} "
          f"{'VH ' + args.a:>9s} {'VH ' + args.b:>9s} {'ΔVH':>7s}  px")

    rows = []
    for name, (x0, x1, y0, y1) in ZONES.items():
        col0 = max(int((x0 * 1000.0 - tf.c) / tf.a), 0)
        col1 = min(int((x1 * 1000.0 - tf.c) / tf.a), grid["width"])
        row0 = max(int((tf.f - y1 * 1000.0) / tf.a), 0)
        row1 = min(int((tf.f - y0 * 1000.0) / tf.a), grid["height"])
        sl = (slice(row0, row1), slice(col0, col1))
        m = valid[sl]
        if m.sum() < 500:
            print(f"{name:40s}  мало данных ({m.sum()} px)")
            continue
        va, vb = vv_a_s[sl][m], vv_b_s[sl][m]
        ha, hb = vh_a_s[sl][m], vh_b_s[sl][m]
        row = {"zone": name, "vv_a": np.median(va), "vv_b": np.median(vb),
               "dvv": np.median(vb - va), "vh_a": np.median(ha), "vh_b": np.median(hb),
               "dvh": np.median(hb - ha), "px": int(m.sum())}
        rows.append(row)
        print(f"{name:40s} {row['vv_a']:9.1f} {row['vv_b']:9.1f} {row['dvv']:+7.1f} "
              f"{row['vh_a']:9.1f} {row['vh_b']:9.1f} {row['dvh']:+7.1f}  {row['px']}")

    out_csv = kc.ROOT / "output" / f"s1_zones_{args.a}_{args.b}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Сохранено: {out_csv.relative_to(kc.ROOT)}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    extent = (tf.c / 1000, (tf.c + tf.a * grid["width"]) / 1000,
              (tf.f + tf.e * grid["height"]) / 1000, tf.f / 1000)
    delta = np.where(valid, vv_b_s - vv_a_s, np.nan)
    fig, axes = plt.subplots(2, 2, figsize=(14, 14), dpi=100)
    for ax, arr, title, cmap, vmin, vmax in (
            (axes[0, 0], np.where(valid, vv_a_s, np.nan), f"VV, {args.a[:4]}.{args.a[4:6]}",
             "viridis", -27, -14),
            (axes[0, 1], np.where(valid, vv_b_s, np.nan), f"VV, {args.b[:4]}.{args.b[4:6]}",
             "viridis", -27, -14),
            (axes[1, 0], delta, "ΔVV (после медианного фильтра), дБ", "RdBu_r", -4, 4)):
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, origin="upper",
                       interpolation="nearest")
        ax.set_title(title, fontsize=12)
        fig.colorbar(im, ax=ax, shrink=0.75, label="дБ")
        ax.tick_params(labelsize=8)
    hist_ax = axes[1, 1]
    bins = np.linspace(-30, -14, 65)
    hist_ax.hist(vv_a_s[valid], bins=bins, alpha=0.55, label=f"{args.a[:4]}.{args.a[4:6]}",
                 color="#2166ac", density=True)
    hist_ax.hist(vv_b_s[valid], bins=bins, alpha=0.55, label=f"{args.b[:4]}.{args.b[4:6]}",
                 color="#d7301f", density=True)
    hist_ax.set_xlabel("VV по акватории, дБ")
    hist_ax.set_ylabel("плотность")
    hist_ax.set_title("Распределение VV по воде", fontsize=12)
    hist_ax.legend()
    hist_ax.grid(alpha=0.25)
    fig.suptitle(f"Sentinel-1: акватория Камского водохранилища, {args.a} vs {args.b}",
                 fontsize=14)
    fig.tight_layout()
    out_png = kc.ROOT / "output" / f"s1_compare_{args.a}_{args.b}.png"
    fig.savefig(out_png)
    print(f"Сохранено: {out_png.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
