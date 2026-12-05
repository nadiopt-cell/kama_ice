"""Плакат для ВКонтакте: Sentinel-2 (TCI), Sentinel-1 (два пролёта) и опасные зоны.

Собирает постер 1080×1350 px: TCI (03.12), Sentinel-1 Dual-Pol за 23.11 и 05.12,
разницу σ⁰ VV между пролётами, метки опасных зон, легенду и дисклеймер.
Сохраняет output/vk_poster.png.
Запуск: .venv\\Scripts\\python.exe scripts\\make_vk_poster.py
"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.patheffects as pe
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
from scipy import ndimage

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402
from process_layers import to_uint8  # noqa: E402

FACTOR = 4
DPI = 150
W_IN, H_IN = 7.2, 9.0
LEVEL_COLORS = {"info": "#1565c0", "warning": "#e08a00", "danger": "#c62828"}
SHORT = {
    "sylva_bridge": "Мост у Сылвы",
    "golovanovo": "Левшино / Голованово",
    "chusovoy_lower": "Чусовской залив",
    "kama_gres_dobryanka": "Пермская ГРЭС — Добрянка",
    "sludka_obva": "Слудка",
}
NOTES = {
    "golovanovo": "полыньи, тонкий лёд",
    "chusovoy_lower": "автомост, тёплый шлейф, провалы",
    "kama_gres_dobryanka": "подогретая вода, тонкий лёд",
    "sylva_bridge": "граница старого и свежего льда",
    "sludka_obva": "прозрачный чёрный лёд",
}
LABEL_OFFSETS = {
    "sylva_bridge": (6, 4, "left"),
    "golovanovo": (-6, 2, "right"),
    "chusovoy_lower": (7, -9, "left"),
    "kama_gres_dobryanka": (-6, 5, "right"),
    "sludka_obva": (-6, 4, "right"),
}


def decimated_shape(grid: dict) -> tuple:
    return max(grid["height"] // FACTOR, 1), max(grid["width"] // FACTOR, 1)


def read_rgba_on_white(path: Path, grid: dict) -> np.ndarray:
    h, w = decimated_shape(grid)
    with rasterio.open(path) as src:
        data = src.read(out_shape=(4, h, w), resampling=Resampling.bilinear).astype("float32")
    rgb, alpha = data[:3], data[3:4] / 255.0
    return np.moveaxis((rgb * alpha + 255.0 * (1.0 - alpha)).astype("uint8"), 0, -1)


def read_db(path: Path, grid: dict, resampling: Resampling = Resampling.average) -> np.ndarray:
    h, w = decimated_shape(grid)
    with rasterio.open(path) as src:
        return src.read(1, out_shape=(h, w), resampling=resampling)


def extent_km(grid: dict) -> list:
    tf, H, W = grid["transform"], grid["height"], grid["width"]
    return [tf.c / 1000.0, (tf.c + tf.a * W) / 1000.0,
            (tf.f + tf.e * H) / 1000.0, tf.f / 1000.0]


def sites_xy(cfg: dict, grid: dict) -> list:
    lon = [s["lon"] for s in cfg["key_sites"]]
    lat = [s["lat"] for s in cfg["key_sites"]]
    xs, ys = warp_transform("EPSG:4326", grid["crs"], lon, lat)
    return [(x / 1000.0, y / 1000.0, site) for x, y, site in zip(xs, ys, cfg["key_sites"])]


def draw_sites(ax, site_list: list, labels: bool) -> None:
    for x, y, site in site_list:
        color = LEVEL_COLORS.get(site.get("level", "info"), "#1565c0")
        ax.plot(x, y, "o", ms=6.0, mfc=color, mec="white", mew=0.9, zorder=6)
        if labels:
            dx, dy, ha = LABEL_OFFSETS.get(site.get("id"), (6, 4, "left"))
            ax.annotate(SHORT.get(site.get("id"), site.get("name", "")), (x, y), xytext=(dx, dy),
                        textcoords="offset points", fontsize=5.6, color="white", ha=ha, va="center",
                        zorder=7, path_effects=[pe.withStroke(linewidth=2.2, foreground="#202020")])


def panel(ax, image, extent: list, title: str) -> None:
    ax.imshow(image, extent=extent, origin="upper", interpolation="bilinear", zorder=1)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#888888")
        spine.set_linewidth(0.7)
    ax.set_title(title, loc="left", fontsize=7.4, fontweight="bold", color="#1a1a1a", pad=2.5)


def dualpol_common(layers: Path, grid: dict, water: np.ndarray) -> tuple:
    """Оба Dual-Pol RGB с общей шкалой (по обеим датам) - для честного сравнения."""
    vv05 = read_db(layers / "s1_vv_db_20261205.tif", grid)
    vh05 = read_db(layers / "s1_vh_db_20261205.tif", grid)
    vv23 = read_db(layers / "s1_vv_db_20261123.tif", grid)
    vh23 = read_db(layers / "s1_vh_db_20261123.tif", grid)

    def bounds(values: list) -> tuple:
        parts = [v[water & np.isfinite(v)] for v in values if v is not None]
        flat = np.concatenate([p for p in parts if p.size] or [np.array([0.0, 1.0])])
        return tuple(np.percentile(flat, [2, 98]))

    co = bounds([vv05, vv23])
    cross = bounds([vh05, vh23])
    delta = bounds([vv05 - vh05, vv23 - vh23])

    def compose(vv, vh):
        usable = water & np.isfinite(vv) & np.isfinite(vh)
        rgb = np.stack([to_uint8(vv, *co), to_uint8(vh, *cross), to_uint8(vv - vh, *delta)])
        image = np.moveaxis(rgb, 0, -1).astype("float32")
        image[~usable] = 255.0
        return image.astype("uint8")

    return compose(vv05, vh05), compose(vv23, vh23)

def main() -> None:
    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    ext = extent_km(grid)
    site_list = sites_xy(cfg, grid)
    layers = kc.LAYER_DIR

    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor="white")
    pw = 0.36
    ph = W_IN * pw * (grid["height"] / grid["width"]) / H_IN
    x1, x2 = 0.06, 0.58
    y1, y2 = 0.531, 0.146

    water_mask = read_db(layers / "water_mask.tif", grid, resampling=Resampling.nearest) > 0.5
    s1_05, s1_23 = dualpol_common(layers, grid, water_mask)
    panels = [
        (x1, y1, read_rgba_on_white(layers / "_rgba" / "s2_tci.tif", grid), "Sentinel-2 · 03.12.2026 · TCI"),
        (x2, y1, s1_23, "Sentinel-1 · 23.11.2026 · Dual-Pol"),
        (x1, y2, s1_05, "Sentinel-1 · 05.12.2026 · Dual-Pol"),
    ]
    for x, y, image, title in panels:
        ax = fig.add_axes([x, y, pw, ph])
        panel(ax, image, ext, title)
        draw_sites(ax, site_list, labels=title.startswith("Sentinel-2"))

    ax4 = fig.add_axes([x2, y2, pw, ph])
    vv05 = read_db(layers / "s1_vv_db_20261205.tif", grid)
    vv23 = read_db(layers / "s1_vv_db_20261123.tif", grid)
    both = np.isfinite(vv05) & np.isfinite(vv23)
    diff = ndimage.median_filter(np.where(both, vv05 - vv23, 0.0), size=5)
    diff[~both] = np.nan
    masked = np.ma.masked_where(~water_mask | ~np.isfinite(diff), diff)
    im = ax4.imshow(masked, extent=ext, origin="upper", cmap="RdBu_r", vmin=-6, vmax=6,
                    interpolation="bilinear", zorder=1)
    ax4.set_xlim(ext[0], ext[1])
    ax4.set_ylim(ext[2], ext[3])
    ax4.set_xticks([])
    ax4.set_yticks([])
    for spine in ax4.spines.values():
        spine.set_color("#888888")
        spine.set_linewidth(0.7)
    ax4.set_title("Изменение σ⁰ VV · 05.12 − 23.11, дБ", loc="left", fontsize=7.4,
                  fontweight="bold", color="#1a1a1a", pad=2.5)
    draw_sites(ax4, site_list, labels=False)
    cax = ax4.inset_axes([0.63, 0.02, 0.34, 0.024])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_ticks([-6, -3, 0, 3, 6])
    cbar.ax.tick_params(labelsize=5.0, length=0, pad=1)
    cbar.outline.set_linewidth(0.4)

    fig.text(0.06, 0.962, "КАМСКОЕ ВОДОХРАНИЛИЩЕ · ЛЕДОСТАВ", fontsize=19, fontweight="bold", color="#111111")
    fig.text(0.06, 0.934, "Sentinel-2 (03.12.2026, TCI) · Sentinel-1 (23.11 и 05.12.2026) · опасные участки",
             fontsize=9.2, color="#333333")

    fig.text(0.06, 0.118, "Опасные участки", fontsize=7.0, fontweight="bold", color="#111111")
    by_id = {s.get("id"): s for s in cfg["key_sites"]}
    order = ["golovanovo", "chusovoy_lower", "kama_gres_dobryanka", "sylva_bridge", "sludka_obva"]
    y = 0.103
    for site_id in order:
        site = by_id.get(site_id)
        if not site:
            continue
        color = LEVEL_COLORS.get(site.get("level", "info"), "#1565c0")
        fig.text(0.06, y, "●", fontsize=6.0, color=color, va="center")
        fig.text(0.078, y, f"{SHORT.get(site_id, '')} — {NOTES[site_id]}", fontsize=5.4,
                 color="#222222", va="center")
        y -= 0.0128

    disclaimer = ("Радарные и оптические снимки НЕ позволяют\n"
                  "определить толщину тонкого льда и безопасность\n"
                  "выхода на него. Гладкий чёрный лёд и штилевая\n"
                  "полынья на радаре могут выглядеть одинаково.")
    fig.text(0.56, 0.118, disclaimer, fontsize=5.4, color="#7a1f1f", va="top", linespacing=1.55)
    fig.text(0.56, 0.048, "Δ σ⁰ (правый нижний кадр): синее — поверхность стала\n"
             "глаже/темнее, красное — шероховатее.", fontsize=4.9, color="#333333",
             va="top", linespacing=1.4)
    fig.text(0.06, 0.012, "Данные: Copernicus Sentinel-1/2 (ESA), NISAR (NASA), OpenStreetMap. "
             "Карта и обработка: kama-ice-monitor.", fontsize=4.8, color="#555555")

    out = kc.ROOT / "output" / "vk_poster.png"
    fig.savefig(out, dpi=DPI, facecolor="white")
    print("saved", out, "size:", out.stat().st_size // 1024, "КБ")


if __name__ == "__main__":
    main()
