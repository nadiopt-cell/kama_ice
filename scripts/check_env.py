"""Проверка окружения проекта карты ледостава.

Выводит версии библиотек, драйверы GDAL в rasterio, доступные плагины folium,
сигнатуры asf_search / planetary_computer и состояние файла earthdata.txt
(только факт наличия и срок действия токена; само значение токена не выводится).

Запуск из корня проекта:
    .venv\\Scripts\\python.exe scripts\\check_env.py
"""

import base64
import datetime as dt
import importlib
import inspect
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PACKAGES = [
    "rasterio", "numpy", "scipy", "yaml", "requests", "pystac_client",
    "planetary_computer", "asf_search", "folium", "PIL", "matplotlib",
    "h5py", "shapely", "pyproj",
]


def module_version(name: str) -> str:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - диагностика должна показать любую ошибку
        return f"НЕ УСТАНОВЛЕН ({type(exc).__name__}: {exc})"
    return str(getattr(mod, "__version__", "?"))


def check_rasterio() -> None:
    try:
        import rasterio
    except Exception as exc:  # noqa: BLE001
        print(f"rasterio недоступен: {exc}")
        return
    drivers_mod = rasterio.drivers
    # В rasterio >= 1.5 drivers - модуль, раньше была функция drivers()
    drivers = drivers_mod() if callable(drivers_mod) else drivers_mod.raster_driver_extensions()
    print(f"GDAL {rasterio.__gdal_version__}")
    print("  драйверы с зарегистрированным расширением:", ", ".join(sorted(drivers)))
    for drv in ("GTiff", "COG", "HDF5", "HDF5Image", "netCDF", "JP2OpenJPEG"):
        print(f"  драйвер {drv}: {'есть ' + str(drivers[drv]) if drv in drivers else 'нет'}")


def check_folium() -> None:
    try:
        import folium
        from folium import plugins
    except Exception as exc:  # noqa: BLE001
        print(f"folium недоступен: {exc}")
        return
    names = [n for n in dir(plugins) if not n.startswith("_")]
    print("folium.plugins:", ", ".join(names))


def check_asf() -> None:
    try:
        import asf_search
    except Exception as exc:  # noqa: BLE001
        print(f"asf_search недоступен: {exc}")
        return
    print("asf_search.search", inspect.signature(asf_search.search))
    session = asf_search.ASFSession
    print("ASFSession методы:", [n for n in dir(session) if not n.startswith("_")])
    const = asf_search.constants
    keys = ("NISAR", "PRODUCT_TYPE", "BEAM_MODE", "PLATFORM", "DATASET")
    print("constants:", [n for n in dir(const) if any(k in n for k in keys)])


def check_planetary_computer() -> None:
    try:
        import planetary_computer as pc
    except Exception as exc:  # noqa: BLE001
        print(f"planetary_computer недоступен: {exc}")
        return
    print("planetary_computer.sign", inspect.signature(pc.sign))
    print("planetary_computer члены:", [n for n in dir(pc) if not n.startswith("_")])


def check_credentials() -> None:
    path = ROOT / "earthdata.txt"
    for var in ("EARTHDATA_TOKEN", "EARTHDATA_USERNAME", "EARTHDATA_PASSWORD"):
        if os.environ.get(var):
            print(f"переменная окружения {var}: задана")
    if not path.exists():
        print("earthdata.txt: не найден")
        return
    token = path.read_text(encoding="utf-8-sig").strip()
    print(f"earthdata.txt: найден, {len(token)} символов (значение не выводится)")
    parts = token.split(".")
    if len(parts) == 3 and parts[0].startswith("eyJ"):
        padding = "=" * (-len(parts[1]) % 4)
        try:
            payload = json.loads(base64.urlsafe_b64decode(parts[1] + padding))
        except Exception as exc:  # noqa: BLE001
            print(f"  не удалось разобрать payload токена: {type(exc).__name__}")
            return
        expires = payload.get("exp")
        if not expires:
            print("  у токена нет поля exp (срок действия неизвестен)")
            return
        moment = dt.datetime.fromtimestamp(expires, dt.timezone.utc)
        left = moment - dt.datetime.now(dt.timezone.utc)
        state = "ИСТЁК" if left.total_seconds() < 0 else "действует"
        print(f"  срок действия токена (UTC): {moment:%Y-%m-%d %H:%M} — {state}, дней осталось: {left.days}")
    else:
        print("  это не JWT-токен (возможно, формат логин/пароль)")


def main() -> None:
    print(f"Python {os.sys.version.split()[0]}, проект: {ROOT}")
    print("Пакеты:")
    for name in PACKAGES:
        print(f"  {name}: {module_version(name)}")
    print()
    check_rasterio()
    check_folium()
    check_asf()
    check_planetary_computer()
    check_credentials()


if __name__ == "__main__":
    main()
