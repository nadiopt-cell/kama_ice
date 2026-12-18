"""Кандидаты синтезов для показа ледовой обстановки (Sentinel-2, 03.12.2026), без маски облаков.

Собирает мозаику по AOI только из валидных пикселей (SCL не используется), считает отражения
и несколько композитов: True Color, False Color (SWIR/NIR/Red), NIR/Red/Green, NDSI, NDWI.
Сохраняет output/composite_candidates.png (ru) или output/composite_candidates_en.png (en).
В пайплайн/карту ничего не добавляет.
Запуск: .venv\\Scripts\\python.exe scripts\\compare_composites.py [--lang ru|en]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import rasterio
from matplotlib.colors import LinearSegmentedColormap

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402
from process_layers import align_20m_to_10m, overlap_slices  # noqa: E402

FACTOR = 4
DPI = 150

TEXT = {
    "ru": {
        "suptitle": "Sentinel-2 · 03.12.2026 · кандидаты синтезов для ледовой обстановки (без маски облаков)",
        "titles": [
            "1. True Color (B04/B03/B02)",
            "2. False Color: SWIR/NIR/Red",
            "3. False Color: NIR/Red/Green",
            "4. NDSI (снег/лёд — светлый)",
            "5. NDWI (вода — синий)",
        ],
        "note_title": "Что лучше для чего",
        "note_body": (
            "1. True Color — общий вид, понятен без подготовки.\n\n"
            "2. SWIR/NIR/Red — сильнее всего разделяет лёд и воду:\n"
            "   лёд светлый/розовый, открытая вода чёрная.\n\n"
            "3. NIR/Red/Green — лёд яркий, суша тёмная;\n"
            "   хорошо видна кромка льда.\n\n"
            "4. NDSI — снег и лёд (светлый), вода тёмная;\n"
            "   но снег на суше тоже светлый — нужна маска воды.\n\n"
            "5. NDWI — открытая вода и полыньи (синие);\n"
            "   лёд и суша светлые.\n\n"
            "Облака не маскированы — видны как есть."
        ),
        "out": "composite_candidates.png",
    },
    "en": {
        "suptitle": "Sentinel-2 · 3 Dec 2026 · candidate composites for ice conditions (no cloud masking)",
        "titles": [
            "1. True Color (B04/B03/B02)",
            "2. False Color: SWIR/NIR/Red",
            "3. False Color: NIR/Red/Green",
            "4. NDSI (snow/ice — light)",
            "5. NDWI (water — blue)",
        ],
        "note_title": "What works best for what",
        "note_body": (
            "1. True Color — general view, easy to read.\n\n"
            "2. SWIR/NIR/Red — best separation of ice and water:\n"
            "   ice light/pink, open water black.\n\n"
            "3. NIR/Red/Green — ice bright, land dark;\n"
            "   the ice edge stands out.\n\n"
            "4. NDSI — snow and ice (light), water dark;\n"
            "   but snow on land is light too — a water mask helps.\n\n"
            "5. NDWI — open water and polynyas (blue);\n"
            "   ice and land light.\n\n"
            "Clouds are not masked — shown as is."
        ),
        "out": "composite_candidates_en.png",
    },
}


def stretch(values: np.ndarray, mask: np.ndarray, lo_p: float = 2.0, hi_p: float = 98.0) -> tuple:
    sel = values[mask & np.isfinite(values)]
    if sel.size > 1_000_000:
        sel = np.random.default_rng(0).choice(sel, 1_000_000, replace=False)
    lo, hi = np.percentile(sel, [lo_p, hi_p])
    return float(lo), float(hi) if hi > lo else float(lo) + 1e-6


def to_u8(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    scaled = np.clip((values - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return np.where(np.isfinite(scaled), scaled, 0.0).astype("uint8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Кандидаты синтезов Sentinel-2 для ледовой обстановки.")
    parser.add_argument("--lang", choices=["ru", "en"], default="ru")
    args = parser.parse_args()
    text = TEXT[args.lang]

    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    inventory = kc.load_inventory()
    items = [it for it in inventory["sentinel2"]["items"] if it.get("files")]
    items.sort(key=lambda it: (it.get("cloud_cover") or 0, it.get("datetime_utc") or ""))
    height, width, transform = grid["height"], grid["width"], grid["transform"]

    mosaic = np.zeros((4, height, width), dtype="uint16")
    swir = np.zeros((height, width), dtype="uint16")
    filled = np.zeros((height, width), dtype=bool)
    for item in items:
        with rasterio.open(kc.ROOT / item["files"]["20m"]) as src20:
            b11 = src20.read(1)
            tf20 = src20.transform
        with rasterio.open(kc.ROOT / item["files"]["10m"]) as src10:
            bands = src10.read()
            tf10 = src10.transform
        valid = bands.max(axis=0) > 0
        overlap = overlap_slices(tf10, bands.shape[1:], transform, (height, width))
        if overlap is None:
            continue
        sr, sc, dr, dc = overlap
        sub = bands[:, sr, sc]
        take = valid[sr, sc] & ~filled[dr, dc]
        mosaic[:, dr, dc][:, take] = sub[:, take]
        swir[dr, dc][take] = align_20m_to_10m(b11, tf20, tf10, bands.shape[1:])[sr, sc][take]
        filled[dr, dc] |= take
        del bands

    refl = np.clip((mosaic.astype("float32") - 1000.0) / 10000.0, 0.0, None)
    refl[:, ~filled] = np.nan
    swir_r = np.clip((swir.astype("float32") - 1000.0) / 10000.0, 0.0, None)
    swir_r[~filled] = np.nan
    del mosaic, swir
    blue, green, red, nir = refl[0], refl[1], refl[2], refl[3]
    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = (green - swir_r) / (green + swir_r)
        ndwi = (green - nir) / (green + nir)
    ndsi[~np.isfinite(ndsi)] = np.nan
    ndwi[~np.isfinite(ndwi)] = np.nan

    def small(arr):
        h, w = arr.shape[-2] // FACTOR, arr.shape[-1] // FACTOR
        return arr[..., :h * FACTOR, :w * FACTOR].reshape(arr.shape[:-2] + (h, FACTOR, w, FACTOR)).mean(axis=(-3, -1))

    def small_mask(arr):
        h, w = arr.shape[0] // FACTOR, arr.shape[1] // FACTOR
        return arr[:h * FACTOR, :w * FACTOR].reshape(h, FACTOR, w, FACTOR).mean(axis=(1, 3)) > 0.5

    mask_s = small_mask(filled)
    b = {name: small(arr) for name, arr in (("blue", blue), ("green", green), ("red", red), ("nir", nir), ("swir", swir_r))}
    ndsi_s, ndwi_s = small(ndsi), small(ndwi)

    def rgb(*arrays):
        chans = []
        for arr in arrays:
            lo, hi = stretch(arr, mask_s)
            chans.append(to_u8(arr, lo, hi))
        return np.moveaxis(np.stack(chans), 0, -1)

    true_rgb = rgb(b["red"], b["green"], b["blue"])
    false_rgb = rgb(b["swir"], b["nir"], b["red"])
    nrg_rgb = rgb(b["nir"], b["red"], b["green"])

    ice_cmap = LinearSegmentedColormap.from_list(
        "ice", ["#0b1d3a", "#1f4e79", "#7fb3d5", "#e8f4fb", "#ffffff"])

    panels = list(zip(text["titles"], (true_rgb, false_rgb, nrg_rgb, ndsi_s, ndwi_s),
                      ("rgb", "rgb", "rgb", "ndsi", "ndwi")))
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 7.8), dpi=DPI, facecolor="white")
    note_ax = axes.ravel()[5]
    note_ax.axis("off")
    note_ax.text(0.02, 0.98, text["note_title"], fontsize=9.5, fontweight="bold", va="top")
    note_ax.text(0.02, 0.90, text["note_body"], fontsize=6.6, va="top", linespacing=1.45)
    for ax, (title, image, kind) in zip(axes.ravel()[:5], panels):
        if kind == "rgb":
            ax.imshow(image, interpolation="bilinear")
        elif kind == "ndsi":
            im = ax.imshow(image, cmap=ice_cmap, vmin=-0.3, vmax=1.0, interpolation="bilinear")
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01).ax.tick_params(labelsize=5)
        else:
            im = ax.imshow(image, cmap="RdBu", vmin=-0.6, vmax=0.6, interpolation="bilinear")
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.01).ax.tick_params(labelsize=5)
        ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(text["suptitle"], fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out = kc.ROOT / "output" / text["out"]
    fig.savefig(out, dpi=DPI, facecolor="white")
    print("saved", out, "size:", out.stat().st_size // 1024, "КБ")


if __name__ == "__main__":
    main()
