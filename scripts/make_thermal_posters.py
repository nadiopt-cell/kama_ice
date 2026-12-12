"""Плакаты для соцсетей: ASTER (утрачен), MODIS Aqua (работает), синтез ASTER.

Язык: --lang ru|en (по умолчанию ru). Английские версии сохраняются с суффиксом _en.
Запуск: .venv\Scripts\python.exe scripts\make_thermal_posters.py [--lang ru|en]
"""
from __future__ import annotations

import argparse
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

SITE_LABELS = {
    "ru": {"golovanovo": "Левшино", "chusovoy_lower": "Переволоки",
           "kama_gres_dobryanka": "ГРЭС–Добрянка"},
    "en": {"golovanovo": "Levshino", "chusovoy_lower": "Perevoloki",
           "kama_gres_dobryanka": "GRES–Dobryanka"},
}

TEXTS = {
    "ru": {
        "aster_title": "Что мы потеряли: ASTER",
        "aster_subtitle": "90 м, тепловой канал: открытая вода −2…−6 °C, заснеженная суша −18…−20 °C",
        "aster_caption": ["Сцена 08.12.2025, ночной проход (21:37 по Перми). Спутник Terra остановлен —",
                          "новых снимков ASTER 90 м больше не будет."],
        "aqua_title": "Что осталось: MODIS Aqua",
        "aqua_subtitle": "1 км, каждый день: тёплое русло и шлейф ГРЭС видны, но грубо и только в ясные дни",
        "aqua_day": "день — закат, ~16:45",
        "aqua_night": "ночь, ~03:50",
        "aqua_caption": ["03.12.2026, день и ночь. В декабре «дневной» пролёт Aqua приходится",
                         "на закат, поэтому день и ночь по температуре почти не отличаются.",
                         "Облака вырезаны по маске качества. MODIS на Terra остановился 01.12,",
                         "Aqua продолжает съёмку."],
        "synth_title": "ASTER: как это выглядело в синтезе",
        "synth_subtitle": "90 м, ночной проход: температура поверхности и синтез тепловых каналов B10, B12, B14",
        "synth_left": "температура поверхности",
        "synth_right": "синтез каналов B10, B12, B14",
        "synth_caption": ["Стандартные синтезы ASTER: 3–2–1 — истинный цвет (только днём), 8–6–4 — VNIR/SWIR",
                          "для геологии, 14–12–10 — тепловой RGB. Зимние сцены ночные, поэтому VNIR пуст",
                          "и работает только тепловой вариант."],
        "synth_footer": "Сцена 08.12.2025. Terra остановлена — повторить съёмку невозможно.",
        "combined_subtitle": "90 м, ночной проход: температура поверхности и синтез тепловых каналов B10, B12, B14",
        "combined_caption": ["Сцена 08.12.2025, ночной проход: открытая вода −2…−6 °C, заснеженная суша −18…−20 °C.",
                             "Стандартные синтезы ASTER: 3–2–1 — истинный цвет (только днём), 8–6–4 — VNIR/SWIR,",
                             "14–12–10 — тепловой RGB. Terra остановлена — повторить съёмку невозможно."],
        "footer": "Камское водохранилище, Пермский край",
    },
    "en": {
        "aster_title": "What we lost: ASTER",
        "aster_subtitle": "90 m thermal band: open water −2…−6 °C, snow-covered land −18…−20 °C",
        "aster_caption": ["Scene of 8 Dec 2025, night pass (21:37 Perm time). The Terra satellite is retired —",
                          "there will be no more 90 m ASTER imagery."],
        "aqua_title": "What is left: MODIS Aqua",
        "aqua_subtitle": "1 km, every day: the warm channel and the power-plant plume are visible, "
                         "but coarse and only on clear days",
        "aqua_day": "day — sunset, ~16:45",
        "aqua_night": "night, ~03:50",
        "aqua_caption": ["3 Dec 2026, day and night. In December Aqua's 'daytime' pass happens at sunset,",
                         "so day and night temperatures are almost the same.",
                         "Clouds are masked out by the quality flag. MODIS on Terra stopped on 1 Dec;",
                         "Aqua keeps imaging."],
        "synth_title": "ASTER: what it looked like as a composite",
        "synth_subtitle": "90 m, night pass: surface temperature and a composite of thermal bands B10, B12, B14",
        "synth_left": "surface temperature",
        "synth_right": "band composite B10, B12, B14",
        "synth_caption": ["Standard ASTER composites: 3–2–1 true colour (daytime only), 8–6–4 VNIR/SWIR",
                          "for geology, 14–12–10 thermal RGB. Winter scenes are night-time, so VNIR is",
                          "empty and only the thermal option works."],
        "synth_footer": "Scene of 8 Dec 2025. Terra is retired — the acquisition cannot be repeated.",
        "combined_subtitle": "90 m, night pass: surface temperature and a composite of thermal bands B10, B12, B14",
        "combined_caption": ["Scene of 8 Dec 2025, night pass: open water −2…−6 °C, snow-covered land −18…−20 °C.",
                             "Standard ASTER composites: 3–2–1 true colour (daytime only), 8–6–4 VNIR/SWIR,",
                             "14–12–10 thermal RGB. Terra is retired — the acquisition cannot be repeated."],
        "footer": "Kama Reservoir, Perm Region",
    },
}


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


def annotate_sites(ax, grid, sites, labels: dict):
    if not sites:
        return
    cols, rows = warp_transform("EPSG:4326", grid["crs"],
                                [site["lon"] for site in sites], [site["lat"] for site in sites])
    for index, (site, col, row) in enumerate(zip(sites, cols, rows)):
        ax.scatter([col / 1000.0], [row / 1000.0], s=70, c="black", marker="+", linewidths=1.6)
        label = labels.get(site["id"], site["name"][:18])
        ax.annotate(label, (col / 1000.0, row / 1000.0), fontsize=9,
                    xytext=(7, 9 if index == 0 else -16), textcoords="offset points",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, lw=0))


def poster_aster(cfg, grid, path: Path, text: dict, labels: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    granule = find_granule(kc.aoi_bbox(cfg), "2025-12-08")
    files = download(granule, kc.RAW_DIR / "aster" / granule["title"],
                     kc.load_earthdata_credentials(cfg).token)
    celsius = to_grid(files["skt"], grid)
    chunk, extent = crop_window(celsius, grid, 452, 493, 6428, 6463)

    fig = plt.figure(figsize=POSTER_SIZE, dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.055, 0.185, 0.70, 0.66])
    image = ax.imshow(chunk, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent, origin="upper",
                      interpolation="nearest")
    ax.tick_params(labelsize=9)
    ax.set_xlabel("X, km (UTM 40N)", fontsize=10)
    annotate_sites(ax, grid, [site for site in cfg["key_sites"]
                              if site["id"] in ("golovanovo", "chusovoy_lower")], labels)
    cax = fig.add_axes([0.79, 0.185, 0.025, 0.66])
    fig.colorbar(image, cax=cax)
    cax.set_title("°C", fontsize=11)
    fig.text(0.055, 0.955, text["aster_title"], fontsize=24, weight="bold", va="top")
    fig.text(0.055, 0.905, text["aster_subtitle"], fontsize=12, va="top")
    fig.text(0.055, 0.10, "\n".join(text["aster_caption"]), fontsize=11, va="top")
    fig.text(0.055, 0.045, text["footer"], fontsize=10, style="italic", va="top")
    fig.savefig(path)
    plt.close(fig)
    print(f"Сохранено: {path.relative_to(kc.ROOT)}")


def read_layer(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1).astype("float32")


def poster_aqua(cfg, grid, path: Path, text: dict, labels: dict) -> None:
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
    for ax, array, label in zip(axes, (day, night), (text["aqua_day"], text["aqua_night"])):
        image = ax.imshow(array, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent, origin="upper",
                          interpolation="nearest")
        ax.set_title(label, fontsize=13)
        ax.tick_params(labelsize=8)
        annotate_sites(ax, grid, [site for site in cfg["key_sites"]
                                  if site["id"] in ("golovanovo", "chusovoy_lower")], labels)
    axes[0].set_yticklabels([])
    cax = fig.add_axes([0.465, 0.19, 0.018, 0.64])
    fig.colorbar(image, cax=cax)
    cax.set_title("°C", fontsize=11)
    fig.text(0.05, 0.935, text["aqua_title"], fontsize=24, weight="bold", va="top")
    fig.text(0.05, 0.885, text["aqua_subtitle"], fontsize=12, va="top")
    lines = text["aqua_caption"]
    for index, line in enumerate(lines):
        fig.text(0.05, 0.165 - 0.032 * index, line, fontsize=10.5, va="top")
    fig.text(0.05, 0.02, text["footer"], fontsize=10, style="italic", va="top")
    fig.savefig(path)
    plt.close(fig)
    print(f"Сохранено: {path.relative_to(kc.ROOT)}")


def poster_aster_synth(cfg, grid, path: Path, text: dict, labels: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aster_thermal_composite import build_synthesis

    result = build_synthesis(cfg, grid, "2025-12-08")
    celsius, tir_rgb = result["lst"], result["tir_rgb"]
    x0, x1, y0, y1 = 452, 493, 6428, 6463
    lst_chunk, extent = crop_window(celsius, grid, x0, x1, y0, y1)
    blend_chunk, _ = crop_window(tir_rgb, grid, x0, x1, y0, y1)

    fig = plt.figure(figsize=POSTER_SIZE, dpi=DPI, facecolor="white")
    left = fig.add_axes([0.05, 0.25, 0.415, 0.60])
    right = fig.add_axes([0.485, 0.25, 0.415, 0.60])
    image = left.imshow(lst_chunk, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent,
                        origin="upper", interpolation="nearest")
    left.set_title(text["synth_left"], fontsize=12)
    right.imshow(np.clip(blend_chunk, 0, 1), extent=extent, origin="upper", interpolation="nearest")
    right.set_title(text["synth_right"], fontsize=12)
    for ax in (left, right):
        ax.tick_params(labelsize=8)
        annotate_sites(ax, grid, [site for site in cfg["key_sites"]
                                  if site["id"] in ("golovanovo", "chusovoy_lower")], labels)
    cax = fig.add_axes([0.915, 0.25, 0.016, 0.60])
    fig.colorbar(image, cax=cax)
    cax.set_title("°C", fontsize=11)
    fig.text(0.05, 0.955, text["synth_title"], fontsize=24, weight="bold", va="top")
    fig.text(0.05, 0.905, text["synth_subtitle"], fontsize=12, va="top")
    fig.text(0.05, 0.165, "\n".join(text["synth_caption"]), fontsize=10.5, va="top")
    fig.text(0.05, 0.075, text["synth_footer"], fontsize=10.5, style="italic", va="top")
    fig.savefig(path)
    plt.close(fig)
    print(f"Сохранено: {path.relative_to(kc.ROOT)}")


def poster_aster_combined(cfg, grid, path: Path, text: dict, labels: dict) -> None:
    """ASTER одной картинкой: температура поверхности и тепловой синтез рядом."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from aster_thermal_composite import build_synthesis

    result = build_synthesis(cfg, grid, "2025-12-08")
    celsius, tir_rgb = result["lst"], result["tir_rgb"]
    x0, x1, y0, y1 = 452, 493, 6428, 6463
    lst_chunk, extent = crop_window(celsius, grid, x0, x1, y0, y1)
    blend_chunk, _ = crop_window(tir_rgb, grid, x0, x1, y0, y1)

    fig = plt.figure(figsize=POSTER_SIZE, dpi=DPI, facecolor="white")
    left = fig.add_axes([0.05, 0.28, 0.415, 0.57])
    right = fig.add_axes([0.485, 0.28, 0.415, 0.57])
    image = left.imshow(lst_chunk, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent,
                        origin="upper", interpolation="nearest")
    left.set_title(text["synth_left"], fontsize=12)
    right.imshow(np.clip(blend_chunk, 0, 1), extent=extent, origin="upper",
                 interpolation="nearest")
    right.set_title(text["synth_right"], fontsize=12)
    for ax in (left, right):
        ax.tick_params(labelsize=8)
        annotate_sites(ax, grid, [site for site in cfg["key_sites"]
                                  if site["id"] in ("golovanovo", "chusovoy_lower")], labels)
    cax = fig.add_axes([0.915, 0.28, 0.016, 0.57])
    fig.colorbar(image, cax=cax)
    cax.set_title("°C", fontsize=11)
    fig.text(0.05, 0.955, text["aster_title"], fontsize=24, weight="bold", va="top")
    fig.text(0.05, 0.905, text["combined_subtitle"], fontsize=12, va="top")
    fig.text(0.05, 0.165, "\n".join(text["combined_caption"]), fontsize=10.5, va="top")
    fig.text(0.05, 0.06, text["footer"], fontsize=10, style="italic", va="top")
    fig.savefig(path)
    plt.close(fig)
    print(f"Сохранено: {path.relative_to(kc.ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Плакаты ASTER и MODIS Aqua.")
    parser.add_argument("--lang", default="ru", choices=["ru", "en"])
    args = parser.parse_args()
    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    text = TEXTS[args.lang]
    labels = SITE_LABELS[args.lang]
    suffix = "" if args.lang == "ru" else "_en"
    output = kc.ROOT / "output"
    if args.lang == "en":
        poster_aster_combined(cfg, grid, output / f"vk_poster_aster{suffix}.png", text, labels)
    else:
        poster_aster(cfg, grid, output / f"vk_poster_aster{suffix}.png", text, labels)
    poster_aqua(cfg, grid, output / f"vk_poster_aqua{suffix}.png", text, labels)
    poster_aster_synth(cfg, grid, output / f"vk_poster_aster_synth{suffix}.png", text, labels)


if __name__ == "__main__":
    main()
