"""Тепловые синтезы ASTER: RGB из каналов TIR и смесь температуры с тепловой текстурой.

Стандартные композиты ASTER:
  * истинный цвет VNIR: R=B3, G=B2, B=B1 (днём);
  * ложный цвет VNIR/SWIR: R=B8, G=B6, B=B4 (геология);
  * тепловой RGB: R=B14, G=B12, B=B10 (по умолчанию здесь).
Ночью VNIR-каналы пустые, поэтому для зимних сцен работает только тепловой вариант.

Запуск: .venv\Scripts\python.exe scripts\aster_thermal_composite.py --date 2025-12-08
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402
from aster_thermal_demo import download, find_granule, to_grid  # noqa: E402
from make_thermal_posters import SITE_LABELS, crop_window  # noqa: E402


def find_l1t_granule(bbox: tuple, day: str, acquisition: str) -> dict:
    """L1T-гранул той же съёмки, что и продукт AST_08."""
    import requests

    response = requests.get("https://cmr.earthdata.nasa.gov/search/granules.json", params={
        "short_name": "AST_L1T", "bounding_box": ",".join(str(v) for v in bbox),
        "temporal": f"{day}T00:00:00Z,{day}T23:59:59Z", "page_size": 50}, timeout=120)
    entries = response.json().get("feed", {}).get("entry", [])
    for entry in entries:
        if acquisition in str(entry.get("title", "")):
            return entry
    raise SystemExit(f"не найден L1T-гранул для съёмки {acquisition}")


def read_band(path: Path, grid: dict) -> np.ndarray:
    with rasterio.open(path) as src:
        data = np.zeros((grid["height"], grid["width"]), dtype="float32")
        reproject(source=src.read(1).astype("float32"), destination=data,
                  src_transform=src.transform, src_crs=src.crs,
                  dst_transform=grid["transform"], dst_crs=grid["crs"],
                  resampling=Resampling.bilinear, dst_nodata=0)
    return data


def stretch(values: np.ndarray, valid: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    lo, hi = np.percentile(values[valid], [low, high])
    if hi - lo < 1e-6:
        hi = lo + 1.0
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def build_synthesis(cfg: dict, grid: dict, date: str) -> dict:
    """Считает LST, тепловой RGB и смесь; возвращает массивы и маску данных."""
    granule = find_granule(kc.aoi_bbox(cfg), date)
    folder = kc.RAW_DIR / "aster" / granule["title"]
    auth = kc.load_earthdata_credentials(cfg).token
    files = download(granule, folder, auth)
    celsius = to_grid(files["skt"], grid)

    # TIR-каналы берём из L1T-гранула с тем же идентификатором съёмки (сцена разбита на части)
    acquisition = granule["title"].split("_")[2]
    l1t = find_l1t_granule(kc.aoi_bbox(cfg), date, acquisition)
    l1t_folder = kc.RAW_DIR / "aster" / l1t["title"]
    l1t_folder.mkdir(parents=True, exist_ok=True)
    import requests as _requests

    headers = {"Authorization": f"Bearer {auth}"} if auth else {}
    bands = {}
    for name in ("B10", "B12", "B14"):
        target = l1t_folder / f"{l1t['title']}_TIR_{name}.tif"
        if not (target.exists() and target.stat().st_size > 100_000):
            link = next((str(item.get("href")) for item in l1t.get("links", [])
                         if str(item.get("href", "")).endswith(f"_TIR_{name}.tif")), None)
            if link is None:
                raise SystemExit(f"в грануле {l1t['title']} нет канала {name}")
            print(f"  загрузка {name}…")
            with _requests.get(link, headers=headers, stream=True, timeout=600) as response:
                response.raise_for_status()
                with target.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        handle.write(chunk)
        bands[name] = read_band(target, grid)
    valid = np.isfinite(celsius) & (bands["B12"] > 0)
    if not valid.any():
        raise SystemExit("нет валидных пикселей")

    tir_rgb = np.stack([stretch(bands["B14"], valid), stretch(bands["B12"], valid),
                        stretch(bands["B10"], valid)], axis=-1) ** 0.8
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colormaps

    lst_rgb = colormaps["RdYlBu_r"](np.clip((celsius + 25.0) / 30.0, 0.0, 1.0))[..., :3]
    texture = stretch(bands["B12"], valid)
    blend = lst_rgb * (0.6 + 0.4 * texture[..., None])
    blend[~valid] = 0.0
    tir_rgb[~valid] = 0.0
    return {"lst": celsius, "tir_rgb": tir_rgb, "blend": blend, "valid": valid}


def main() -> None:
    parser = argparse.ArgumentParser(description="Тепловые синтезы ASTER.")
    parser.add_argument("--date", default="2025-12-08")
    parser.add_argument("--out", default="output/aster_thermal_composite.png")
    args = parser.parse_args()
    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    result = build_synthesis(cfg, grid, args.date)
    celsius, tir_rgb, blend = result["lst"], result["tir_rgb"], result["blend"]

    x0, x1, y0, y1 = 452, 493, 6428, 6463
    panels = []
    for name, image in (("LST, °C", None), ("TIR RGB: R=B14, G=B12, B=B10", tir_rgb),
                        ("LST + тепловая текстура", blend)):
        if image is None:
            chunk, extent = crop_window(celsius, grid, x0, x1, y0, y1)
            panels.append((name, chunk, extent, "lst"))
        else:
            chunk, extent = crop_window(image, grid, x0, x1, y0, y1)
            panels.append((name, chunk, extent, "rgb"))

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), dpi=110)
    for ax, (name, chunk, extent, kind) in zip(axes, panels):
        if kind == "lst":
            image = ax.imshow(chunk, cmap="RdYlBu_r", vmin=-25, vmax=5, extent=extent,
                              origin="upper", interpolation="nearest")
            fig.colorbar(image, ax=ax, shrink=0.8, label="°C")
        else:
            ax.imshow(np.clip(chunk, 0, 1), extent=extent, origin="upper", interpolation="nearest")
        ax.set_title(name, fontsize=10)
        ax.tick_params(labelsize=7)
        ax.set_xlabel("X, км", fontsize=8)
    fig.suptitle(f"ASTER: тепловые синтезы, {args.date}", fontsize=12)
    fig.tight_layout()
    out = kc.ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Сохранено: {out.relative_to(kc.ROOT)}")


if __name__ == "__main__":
    main()
