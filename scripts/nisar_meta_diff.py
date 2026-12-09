"""Сравнение метаданных и статистик двух продуктов NISAR GCOV.

Печатает режим съёмки, калибровочные коэффициенты, rfiLikelihood, параметры сетки
и распределение HHHH/HVHV над акваторией — чтобы понять, чем сцены отличаются.

Запуск: .venv\Scripts\python.exe scripts\nisar_meta_diff.py file1.h5 file2.h5
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402
from process_layers import bilinear_sample  # noqa: E402


def describe(path: Path, water: np.ndarray, tf) -> None:
    h = h5py.File(path, "r")
    ident = h["science/LSAR/identification"]
    print(f"=== {path.name}")
    for key in ("isDithered", "orbitPassDirection", "lookDirection", "absoluteOrbitNumber",
                "trackNumber", "frameNumber", "isMixedMode"):
        try:
            print(f"   {key:20s} {ident[key][()]}")
        except KeyError:
            pass
    cal = h["science/LSAR/GCOV/metadata/calibrationInformation"]
    for freq in ("frequencyA", "frequencyB"):
        if freq not in cal:
            continue
        for pol in ("HH", "HV", "VV", "VH"):
            if pol not in cal[freq]:
                continue
            node = cal[freq][pol]
            if "scaleFactor" not in node:
                continue
            scale = float(node["scaleFactor"][()])
            rfi = float(node["rfiLikelihood"][()]) if "rfiLikelihood" in node else float("nan")
            print(f"   {freq} {pol}: scaleFactor={scale:.0f} rfi={rfi:.0f}")
        neb = cal[freq].get("noiseEquivalentBackscatter")
        if neb is not None:
            for pol in ("HH", "HV"):
                if pol not in neb:
                    continue
                values = np.asarray(neb[pol], dtype="float32")
                values = values[np.isfinite(values) & (values > 0)]
                if values.size:
                    print(f"   {freq} NEB {pol}: медиана {10 * np.log10(np.median(values)):.1f} дБ")
    height, width = water.shape
    gx = tf.c + (np.arange(width) + 0.5) * tf.a
    gy = tf.f - (np.arange(height) + 0.5) * tf.a
    for freq in h["science/LSAR/GCOV/grids"].keys():
        group = h[f"science/LSAR/GCOV/grids/{freq}"]
        x = np.asarray(group["xCoordinates"])
        y = np.asarray(group["yCoordinates"])
        ascending = y[0] < y[-1]
        yy = y if ascending else y[::-1]
        cols = np.interp(gx, x, np.arange(len(x)))
        rows = np.interp(gy, yy, np.arange(len(yy)))
        gxx, gyy = np.meshgrid(cols, rows)
        stats = []
        for pol in ("HHHH", "HVHV"):
            if pol not in group:
                continue
            slab = np.asarray(group[pol], dtype="float32")
            if not ascending:
                slab = slab[::-1]
            sampled = bilinear_sample(slab, gyy, gxx)
            sampled = np.where(np.isfinite(sampled) & (sampled > 0), sampled, np.nan)
            db = 10.0 * np.log10(sampled)
            mask = water & np.isfinite(db)
            if mask.sum() < 100:
                stats.append(f"{pol}: нет данных")
                continue
            q = np.nanpercentile(db[mask], [10, 50, 90])
            stats.append(f"{pol}: {q[0]:.1f}/{q[1]:.1f}/{q[2]:.1f} дБ")
        print(f"   {freq} шаг {float(group['xCoordinateSpacing'][()]):.0f} м, "
              f"subswaths={group['numberOfSubSwaths'][()]}: " + "; ".join(stats))
    h.close()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Укажите пути к файлам .h5")
    with rasterio.open(kc.LAYER_DIR / "water_mask.tif") as src:
        water = src.read(1) > 0
        tf = src.transform
    for arg in sys.argv[1:]:
        describe(Path(arg), water, tf)


if __name__ == "__main__":
    main()
