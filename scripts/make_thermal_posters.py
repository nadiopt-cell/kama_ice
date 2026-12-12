"""Два плаката для соцсетей: ASTER (утрачен) и MODIS Aqua (работает).

1. ASTER: тепловой канал 90 м, сцена 08.12.2025 (архив) — как мог бы выглядеть мониторинг.
2. MODIS Aqua: LST 1 км за 03.12.2026, день и ночь — что доступно сейчас.

Запуск: .venv\Scripts\python.exe scripts\make_thermal_posters.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform as warp_transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402
from aster_thermal_demo import download, find_granule, to_grid  # noqa: E402

POSTER_SIZE = (10.8, 10.8)
DPI = 100


def crop_window(array: np.ndarray, grid: dict, x0: float, x1: float, y0: float, y1: float):
    """Вырезает область по координатам UTM (км) и возвращает массив и extent (км)."""
    tf = grid["transform"]
    col0 = max(int((x0 * 1000.0 - tf.c) / tf.a), 0)
    col1 = min(int((x1 * 1000.0 - tf.c) / tf.a), grid["width"])
    row0 = max(int((tf.f - y1 * 1000.0) / tf.a), 0)
    row1 = min(int((tf.f - y0 * 1000.0) / tf.a), grid["height"])
    extent = (tf.c / 1000.0 + col0 * tf.a / 1000.0, tf.c / 1000.0 + col1 * tf.a / 1000.0,
              tf.f / 1000.0 - row1 * tf.a / 1000.0, tf.f / 1000.0 - row0 * tf.a / 1000.0)
    return array[row0:row1, col0:col1], extent


SITE_LABELS = {"golovanovo": "Левшино", "chusovoy_lower": "Переволоки",
               "kama_gres_dobryanka": "ГРЭС–Добрянка"}


def annotate_sites(ax, grid, sites):
    if not sites:
        return
    cols, rows = warp_transform("EPSG:4326", grid["crs"],
                                [site["lon"] for site in sites], [site["lat"] for site in sites])
    for index, (site, col, row) in enumerate(zip(sites, cols, rows)):
        ax.scatter([col / 1000.0], [row / 1000.0], s=70, c="black", marker="+", linewidths=1.6)
        label = SITE_LABELS.get(site["id"], site["name"][:18])
        ax.annotate(label, (col / 1000.0, row / 1000.0), fontsize=9,
                    xytext=(7, 9 if index == 0 else -16), textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, lw=0))


def poster_aster(cfg, grid, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    granule = find_granule(kc.aoi_bbox(cfg), "2025-12-08")
    files = download(granule, kc.RAW_DIR / "aster" / granule["title"], kc.load_earthdata_credentials(cfg).token)
    celsius = to_grid(files["skt"], grid)
    chunk, extent = crop_window(celsius, grid, 452, 493, 6428, 6463)

    fig = plt.figure(figsize=POSTER_SIZE, dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.055, 0.185, 0.70, 0.66])
    image = ax.imshow(chunk, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent, origin="upper",
                      interpolation="nearest")
    ax.tick_params(labelsize=9)
    ax.set_xlabel("X, км (UTM 40N)", fontsize=10)
    annotate_sites(ax, grid, [site for site in cfg["key_sites"]
                              if site["id"] in ("golovanovo", "chusovoy_lower")])
    cax = fig.add_axes([0.79, 0.185, 0.025, 0.66])
    fig.colorbar(image, cax=cax)
    cax.set_title("°C", fontsize=11)
    fig.text(0.055, 0.955, "Что мы потеряли: ASTER",
             fontsize=24, weight="bold", va="top")
    fig.text(0.055, 0.905, "90 м, тепловой канал: открытая вода −2…−6 °C, заснеженная суша −18…−20 °C",
             fontsize=12, va="top")
    fig.text(0.055, 0.10, "Сцена 08.12.2025, ночной проход (21:37 по Перми). Спутник Terra остановлен — "
             "новых снимков ASTER 90 м больше не будет.",
             fontsize=11, va="top", wrap=True)
    fig.text(0.055, 0.045, "Камское водохранилище, Пермский край", fontsize=10, style="italic", va="top")
    fig.savefig(path)
    plt.close(fig)
    print(f"Сохранено: {path.relative_to(kc.ROOT)}")


def read_layer(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype("float32")


def poster_aqua(cfg, grid, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    day = read_layer(kc.LAYER_DIR / "modis_lst_day_20261203.tif")
    night = read_layer(kc.LAYER_DIR / "modis_lst_night_20261203.tif")
    tf = grid["transform"]
    extent = (tf.c / 1000.0, (tf.c + tf.a * grid["width"]) / 1000.0,
              (tf.f - tf.a * grid["height"]) / 1000.0, tf.f / 1000.0)

    fig = plt.figure(figsize=POSTER_SIZE, dpi=DPI, facecolor="white")
    axes = [fig.add_axes([0.03, 0.19, 0.40, 0.64]), fig.add_axes([0.565, 0.19, 0.40, 0.64])]
    for ax, array, label in zip(axes, (day, night), ("день — закат, ~16:45", "ночь, ~03:50")):
        image = ax.imshow(array, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent, origin="upper",
                          interpolation="nearest")
        ax.set_title(label, fontsize=13)
        ax.tick_params(labelsize=8)
        annotate_sites(ax, grid, [site for site in cfg["key_sites"]
                                  if site["id"] in ("golovanovo", "chusovoy_lower")])
    axes[0].set_yticklabels([])
    cax = fig.add_axes([0.465, 0.19, 0.018, 0.64])
    fig.colorbar(image, cax=cax)
    cax.set_title("°C", fontsize=11)
    fig.text(0.05, 0.935, "Что осталось: MODIS Aqua", fontsize=24, weight="bold", va="top")
    fig.text(0.05, 0.885, "1 км, каждый день: тёплое русло и шлейф ГРЭС видны, но грубо и только в ясные дни",
             fontsize=12, va="top")
    fig.text(0.05, 0.165, "03.12.2026, день и ночь. В декабре «дневной» пролёт Aqua приходится",
             fontsize=10.5, va="top")
    fig.text(0.05, 0.135, "на закат, поэтому день и ночь по температуре почти не отличаются.",
             fontsize=10.5, va="top")
    fig.text(0.05, 0.095, "Облака вырезаны по маске качества. MODIS на Terra остановился 01.12,",
             fontsize=10.5, va="top")
    fig.text(0.05, 0.065, "Aqua продолжает съёмку.", fontsize=10.5, va="top")
    fig.text(0.05, 0.02, "Камское водохранилище, Пермский край", fontsize=10, style="italic", va="top")
    fig.savefig(path)
    plt.close(fig)
    print(f"Сохранено: {path.relative_to(kc.ROOT)}")


def poster_aster_synth(cfg, grid, path: Path) -> None:
    """Второй вариант плаката ASTER: синтез температуры с тепловой текстурой."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aster_thermal_composite import build_synthesis

    result = build_synthesis(cfg, grid, "2025-12-08")
    celsius, blend = result["lst"], result["blend"]
    x0, x1, y0, y1 = 452, 493, 6428, 6463
    lst_chunk, extent = crop_window(celsius, grid, x0, x1, y0, y1)
    blend_chunk, _ = crop_window(blend, grid, x0, x1, y0, y1)

    fig = plt.figure(figsize=POSTER_SIZE, dpi=DPI, facecolor="white")
    left = fig.add_axes([0.05, 0.25, 0.415, 0.60])
    right = fig.add_axes([0.485, 0.25, 0.415, 0.60])
    image = left.imshow(lst_chunk, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent,
                        origin="upper", interpolation="nearest")
    left.set_title("температура поверхности", fontsize=12)
    right.imshow(np.clip(blend_chunk, 0, 1), extent=extent, origin="upper", interpolation="nearest")
    right.set_title("температура + тепловая текстура", fontsize=12)
    for ax in (left, right):
        ax.tick_params(labelsize=8)
        annotate_sites(ax, grid, [site for site in cfg["key_sites"]
                                  if site["id"] in ("golovanovo", "chusovoy_lower")])
    cax = fig.add_axes([0.915, 0.25, 0.016, 0.60])
    fig.colorbar(image, cax=cax)
    cax.set_title("°C", fontsize=11)

    fig.text(0.055, 0.955, "ASTER: как это выглядело в синтезе", fontsize=24, weight="bold", va="top")
    fig.text(0.055, 0.905, "90 м, ночной проход: температура + тепловая текстура каналов B10, B12, B14",
             fontsize=12, va="top")
    fig.text(0.05, 0.165,
             "Стандартные синтезы ASTER: 3–2–1 — истинный цвет (только днём), 8–6–4 — VNIR/SWIR для геологии,\n"
             "14–12–10 — тепловой RGB. Зимние сцены ночные, поэтому VNIR пуст и работает только тепловой вариант.",
             fontsize=10.5, va="top")
    fig.text(0.055, 0.075, "Сцена 08.12.2025. Terra остановлена — повторить съёмку невозможно.",
             fontsize=10.5, style="italic", va="top")
    fig.savefig(path)
    plt.close(fig)
    print(f"Сохранено: {path.relative_to(kc.ROOT)}")


def main() -> None:
    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    poster_aster(cfg, grid, kc.ROOT / "output" / "vk_poster_aster.png")
    poster_aqua(cfg, grid, kc.ROOT / "output" / "vk_poster_aqua.png")
    poster_aster_synth(cfg, grid, kc.ROOT / "output" / "vk_poster_aster_synth.png")


if __name__ == "__main__":
    main()
