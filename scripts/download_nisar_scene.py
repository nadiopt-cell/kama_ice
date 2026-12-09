"""Загрузка сцен NISAR GCOV за указанную дату (ASF DAAC).

Поиск по AOI и дате, загрузка в data/raw/nisar/. Ничего в инвентарь не пишет.
Запуск: .venv\\Scripts\\python.exe scripts\\download_nisar_scene.py --start 2026-11-30 [--end 2026-11-30]
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asf_search  # noqa: E402

import kama_common as kc  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка сцен NISAR GCOV за дату.")
    parser.add_argument("--start", required=True, help="начало окна, YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="конец окна (по умолчанию = началу)")
    args = parser.parse_args()
    cfg = kc.load_config()
    creds = kc.load_earthdata_credentials(cfg)
    session = kc.earthdata_session(creds)
    start = dt.datetime.combine(dt.date.fromisoformat(args.start), dt.time.min)
    end = dt.datetime.combine(dt.date.fromisoformat(args.end or args.start), dt.time.max)
    wkt = kc.bbox_polygon_wkt(kc.aoi_bbox(cfg))
    results = list(asf_search.search(dataset="NISAR", processingLevel="GCOV", intersectsWith=wkt,
                                     start=start, end=end, session=session))
    print(f"Найдено сцен: {len(results)}")
    out_dir = kc.RAW_DIR / "nisar"
    out_dir.mkdir(parents=True, exist_ok=True)
    for product in results:
        props = product.properties or {}
        name = props.get("fileName")
        print(f"  {name} | съёмка {props.get('startTime')} | обработка {props.get('processingDate')}")
        target = out_dir / name
        if target.exists() and target.stat().st_size > 1_000_000:
            print("    уже скачан")
            continue
        print("    загружается…")
        product.download(path=str(out_dir), session=session)
        print(f"    готово: {target.name} ({round(target.stat().st_size / 1e9, 2)} ГБ)")


if __name__ == "__main__":
    main()
