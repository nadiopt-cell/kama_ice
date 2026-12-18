"""Плакат ВК: Sentinel-1 до/после ледостава (05.12 vs 17.12.2026).

Шесть панелей: VV обоих снимков, ΔVV после медианного фильтра,
Dual-Pol RGB обоих снимков и гистограмма VV по акватории.
Пояснения — в тексте поста, на плакате только подписи панелей.

Запуск: .venv\Scripts\python.exe scripts\make_s1_poster.py [--lang ru|en]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

POSTER_SIZE = (14.0, 24.0)
DPI = 100
DATE_A = "20261205"
DATE_B = "20261217"

TEXTS = {
    "ru": {
        "title": "Камское водохранилище: что изменил лёд",
        "subtitle": "Sentinel-1, 05.12 → 17.12.2026 · VV, дБ · один и тот же пролёт, ~02:30 UTC"
                    " · ΔVV — медианный фильтр 9×9",
        "vv_a": "VV, 5 декабря",
        "vv_b": "VV, 17 декабря",
        "diff": "ΔVV, 17.12 − 05.12",
        "rgb_a": "Dual-Pol RGB, 5 декабря",
        "rgb_b": "Dual-Pol RGB, 17 декабря",
        "hist": "VV по акватории",
        "hist_x": "VV, дБ",
        "group_before": "ДО · 5 декабря",
        "group_after": "ПОСЛЕ · 17 декабря",
        "group_diff": "РАЗНИЦА",
        "footer": "Камское водохранилище, Пермский край · карта: nadiopt-cell.github.io/kama_ice",
    },
    "en": {
        "title": "Kama Reservoir: what the ice changed",
        "subtitle": "Sentinel-1, 5 Dec → 17 Dec 2026 · VV, dB · same pass, ~02:30 UTC"
                    " · ΔVV is a 9×9 median-filter difference",
        "vv_a": "VV, 5 December",
        "vv_b": "VV, 17 December",
        "diff": "ΔVV, 17 Dec − 5 Dec",
        "rgb_a": "Dual-Pol RGB, 5 December",
        "rgb_b": "Dual-Pol RGB, 17 December",
        "hist": "VV over water",
        "hist_x": "VV, dB",
        "group_before": "BEFORE · 5 December",
        "group_after": "AFTER · 17 December",
        "group_diff": "DIFFERENCE",
        "footer": "Kama Reservoir, Perm Region · map: nadiopt-cell.github.io/kama_ice",
    },
}


def read_layer(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read().astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="ru", choices=["ru", "en"])
    args = parser.parse_args()
    text = TEXTS[args.lang]
    suffix = "" if args.lang == "ru" else "_en"

    grid = kc.master_grid(kc.load_config())
    tf = grid["transform"]
    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        water = src.read(1) > 0.5

    vv_a = read_layer(kc.LAYER_DIR / f"s1_vv_db_{DATE_A}.tif")[0]
    vv_b = read_layer(kc.LAYER_DIR / f"s1_vv_db_{DATE_B}.tif")[0]
    rgb_a = np.clip(read_layer(kc.LAYER_DIR / f"s1_dualpol_rgb_{DATE_A}.tif"), 0, 255).astype("uint8")
    rgb_b = np.clip(read_layer(kc.LAYER_DIR / f"s1_dualpol_rgb_{DATE_B}.tif"), 0, 255).astype("uint8")

    vv_a_s = ndimage.median_filter(np.nan_to_num(vv_a, nan=-99.0), size=9)
    vv_b_s = ndimage.median_filter(np.nan_to_num(vv_b, nan=-99.0), size=9)
    valid = water & (vv_a_s > -60) & (vv_b_s > -60)
    delta = np.where(valid, vv_b_s - vv_a_s, np.nan)
    # для показа: боксовое усреднение по валидным пикселям (спекл уже приглушён медианой)
    num = ndimage.uniform_filter(np.where(valid, delta, 0.0), size=25)
    den = ndimage.uniform_filter(valid.astype("float32"), size=25)
    delta_show = np.where(valid & (den > 0.5), num / np.maximum(den, 1e-6), np.nan)

    extent = (tf.c / 1000, (tf.c + tf.a * grid["width"]) / 1000,
              (tf.f + tf.e * grid["height"]) / 1000, tf.f / 1000)
    land_rgb = np.array([233, 233, 233], dtype="uint8")

    def water_only(rgb: np.ndarray) -> np.ndarray:
        img = np.moveaxis(rgb, 0, -1).copy()
        img[~water] = land_rgb
        return img

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=POSTER_SIZE, dpi=DPI, facecolor="white")
    # галерея 2 x 3: до (VV + RGB), после (VV + RGB), разница + гистограмма
    col_left, col_right, width = 0.10, 0.545, 0.36
    row_top, row_mid, row_bot, height = 0.655, 0.36, 0.065, 0.26

    def add_map(ax, arr, title, cmap, vmin, vmax):
        ax.set_facecolor("#e9e9e9")
        image = ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=vmin, vmax=vmax,
                          extent=extent, origin="upper", interpolation="nearest")
        ax.set_title(title, fontsize=13, pad=6)
        ax.tick_params(labelsize=7, labelbottom=False, labelleft=False)
        pos = ax.get_position()
        cax = fig.add_axes([pos.x1 + 0.012, pos.y0, 0.009, pos.height])
        cb = fig.colorbar(image, cax=cax)
        cb.ax.tick_params(labelsize=7)
        return image

    ax_vv_a = fig.add_axes([col_left, row_top, width, height])
    ax_vv_b = fig.add_axes([col_left, row_mid, width, height])
    ax_d = fig.add_axes([col_left, row_bot, width, height])
    ax_rgb_a = fig.add_axes([col_right, row_top, width, height])
    ax_rgb_b = fig.add_axes([col_right, row_mid, width, height])
    ax_hist = fig.add_axes([col_right + 0.035, row_bot + 0.045, width - 0.07, 0.175])

    add_map(ax_vv_a, np.where(valid, vv_a_s, np.nan), text["vv_a"],
            cmap="viridis", vmin=-28, vmax=-16)
    add_map(ax_vv_b, np.where(valid, vv_b_s, np.nan), text["vv_b"],
            cmap="viridis", vmin=-28, vmax=-16)
    add_map(ax_d, delta_show, text["diff"], cmap="RdBu_r", vmin=-5, vmax=5)

    for ax, rgb, title in ((ax_rgb_a, rgb_a, text["rgb_a"]),
                           (ax_rgb_b, rgb_b, text["rgb_b"])):
        ax.imshow(water_only(rgb), extent=extent, origin="upper", interpolation="nearest")
        ax.set_title(title, fontsize=13, pad=6)
        ax.tick_params(labelsize=7, labelbottom=False, labelleft=False)

    bins = np.linspace(-30, -14, 49)
    ax_hist.hist(vv_a_s[valid], bins=bins, alpha=0.55, density=True, color="#2166ac",
                 label="05.12" if args.lang == "ru" else "5 Dec")
    ax_hist.hist(vv_b_s[valid], bins=bins, alpha=0.55, density=True, color="#d7301f",
                 label="17.12" if args.lang == "ru" else "17 Dec")
    ax_hist.set_xlabel(text["hist_x"], fontsize=11)
    ax_hist.set_ylabel("плотность" if args.lang == "ru" else "density", fontsize=10)
    ax_hist.set_title(text["hist"], fontsize=13, pad=6)
    ax_hist.tick_params(labelsize=9)
    ax_hist.legend(fontsize=10)
    ax_hist.grid(alpha=0.25)

    fig.text(0.045, 0.978, text["title"], fontsize=24, weight="bold", va="top")
    fig.text(0.045, 0.949, text["subtitle"], fontsize=11, va="top")
    fig.text(0.030, 0.785, text["group_before"], fontsize=12, weight="bold", color="#555555",
             rotation=90, va="center", ha="center")
    fig.text(0.030, 0.490, text["group_after"], fontsize=12, weight="bold", color="#555555",
             rotation=90, va="center", ha="center")
    fig.text(0.030, 0.195, text["group_diff"], fontsize=12, weight="bold", color="#555555",
             rotation=90, va="center", ha="center")
    fig.text(0.045, 0.022, text["footer"], fontsize=10, style="italic", va="top")

    out = kc.ROOT / "output" / f"vk_poster_s1{suffix}.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
