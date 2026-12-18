"""Докачиваемый загрузчик NISAR GCOV: ASF периодически отдаёт 502 и рвёт соединение.

Качает файл кусками по Range в <name>.part, повторяет попытки (включая авторизацию),
затем сверяет размер с Content-Length и переименовывает в итоговое имя.

Запуск:
  .venv\Scripts\python.exe scripts\download_nisar_resume.py [--name ...] [--attempts 400] [--delay 8]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

DEFAULT_NAME = ("NISAR_L2_PR_GCOV_038_012_A_031_2005_DHDH_A_20261212T003747_"
                "20261212T003823_P05036_N_F_J_001.h5")
BASE = "https://nisar.asf.earthdatacloud.nasa.gov/NISAR/NISAR_L2_GCOV_V1"
CHUNK = 32 * 1024 * 1024


def get_session(cfg: dict, delay: int):
    """Сессия Earthdata с повторами: авторизация тоже иногда обрывается."""
    for attempt in range(1, 31):
        try:
            return kc.earthdata_session(kc.load_earthdata_credentials(cfg))
        except Exception as exc:  # noqa: BLE001
            print(f"авторизация {attempt}: {type(exc).__name__}: {str(exc)[:80]}", flush=True)
            time.sleep(delay)
    raise SystemExit("не удалось авторизоваться на Earthdata")


def head_size(session, url: str, delay: int) -> int:
    for attempt in range(1, 41):
        try:
            r = session.head(url, allow_redirects=True, timeout=60)
            if r.status_code == 200 and r.headers.get("Content-Length"):
                return int(r.headers["Content-Length"])
        except Exception as exc:  # noqa: BLE001
            print(f"HEAD {attempt}: {type(exc).__name__}", flush=True)
        time.sleep(delay)
    raise SystemExit("не удалось узнать размер файла")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--attempts", type=int, default=400)
    parser.add_argument("--delay", type=int, default=8)
    args = parser.parse_args()

    folder = kc.RAW_DIR / "nisar"
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / args.name
    part = folder / (args.name + ".part")
    stem = args.name[:-3]
    url = f"{BASE}/{stem}/{args.name}"

    cfg = kc.load_config()
    session = get_session(cfg, args.delay)
    total = head_size(session, url, args.delay)
    print(f"размер: {total} байт ({total / 1e9:.2f} ГБ)", flush=True)

    if final.exists() and final.stat().st_size == total:
        print("файл уже скачан полностью", flush=True)
        return
    if final.exists():
        final.unlink()
    if part.exists() and part.stat().st_size > total:
        part.unlink()

    fails = 0
    for attempt in range(1, args.attempts + 1):
        pos = part.stat().st_size if part.exists() else 0
        if pos >= total:
            break
        end = min(pos + CHUNK - 1, total - 1)
        try:
            r = session.get(url, headers={"Range": f"bytes={pos}-{end}"}, stream=True,
                            timeout=(15, 120))
            if r.status_code == 200:
                # Range не поддержан — начинаем с нуля
                r.close()
                part.unlink(missing_ok=True)
                continue
            if r.status_code == 416:
                r.close()
                break
            if r.status_code != 206:
                r.close()
                raise RuntimeError(f"HTTP {r.status_code}")
            with part.open("ab") as fh:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        fh.write(chunk)
            r.close()
        except Exception as exc:  # noqa: BLE001
            fails += 1
            size = part.stat().st_size if part.exists() else 0
            if fails % 10 == 0:
                print(f"попытка {attempt}: {type(exc).__name__}: {str(exc)[:70]} "
                      f"(есть {size / 1e9:.2f} ГБ, сбоев {fails})", flush=True)
                session = get_session(cfg, args.delay)
            time.sleep(args.delay)
            continue
        size = part.stat().st_size if part.exists() else 0
        if attempt % 5 == 0:
            print(f"попытка {attempt}: {size / 1e9:.2f} / {total / 1e9:.2f} ГБ", flush=True)

    size = part.stat().st_size if part.exists() else 0
    if size != total:
        raise SystemExit(f"недокачано: {size} из {total} байт")
    part.replace(final)
    print(f"готово: {final.relative_to(kc.ROOT)} ({size} байт)", flush=True)


if __name__ == "__main__":
    main()
