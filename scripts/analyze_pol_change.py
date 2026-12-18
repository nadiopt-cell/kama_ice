"""Диагностика: насколько изменения 23.11 -> 05.12 видны в VV и VH Sentinel-1.

Считает по акватории медианы, разброс и долю пикселей с заметным изменением (>3 дБ)
для VV и VH, а также корреляцию изменений. Только чтение слоёв.
Запуск: .venv\\Scripts\\python.exe scripts\analyze_pol_change.py
"""

import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

F = 4


def read(path: Path, shape: tuple) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read(1, out_shape=shape, resampling=Resampling.average)


def main() -> None:
    cfg = kc.load_config()
    grid = kc.master_grid(cfg)
    shape = (grid["height"] // F, grid["width"] // F)
    water = read(kc.LAYER_DIR / "water_mask.tif", shape) > 0.5
    vv23 = read(kc.LAYER_DIR / "s1_vv_db_20261123.tif", shape)
    vv05 = read(kc.LAYER_DIR / "s1_vv_db_20261205.tif", shape)
    vh23 = read(kc.LAYER_DIR / "s1_vh_db_20261123.tif", shape)
    vh05 = read(kc.LAYER_DIR / "s1_vh_db_20261205.tif", shape)

    ok = water & np.isfinite(vv23) & np.isfinite(vv05) & np.isfinite(vh23) & np.isfinite(vh05)
    print(f"Акватория: {ok.sum()} px (прорежено x{F})")
    for name, a, b in (("VV", vv23, vv05), ("VH", vh23, vh05)):
        vals23, vals05 = a[ok], b[ok]
        delta = vals05 - vals23
        print(f"\n{name}:")
        print(f"  23.11: медиана {np.median(vals23):.1f} дБ, p10 {np.percentile(vals23, 10):.1f}, p90 {np.percentile(vals23, 90):.1f}")
        print(f"  05.12: медиана {np.median(vals05):.1f} дБ, p10 {np.percentile(vals05, 10):.1f}, p90 {np.percentile(vals05, 90):.1f}")
        print(f"  изменение: медиана {np.median(delta):+.1f} дБ, разброс (std) {np.std(delta):.1f} дБ")
        print(f"  |изменение| > 3 дБ: {100.0 * (np.abs(delta) > 3).mean():.1f} % пикселей")
    dvv = vv05[ok] - vv23[ok]
    dvh = vh05[ok] - vh23[ok]
    print(f"\nКорреляция изменений VV и VH: {np.corrcoef(dvv, dvh)[0, 1]:.2f}")
    print(f"Отношение разброса изменений VV/VH: {np.std(dvv) / max(np.std(dvh), 1e-6):.1f}")
    print(f"Уровень шума (p5 VH): 23.11 {np.percentile(vh23[ok], 5):.1f} дБ, 05.12 {np.percentile(vh05[ok], 5):.1f} дБ")


if __name__ == "__main__":
    main()
