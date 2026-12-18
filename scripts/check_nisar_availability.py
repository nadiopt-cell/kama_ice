"""Проверка доступности свежего NISAR GCOV на ASF (статус URL, альтернативные ссылки).

Запуск: .venv\Scripts\python.exe scripts\check_nisar_availability.py [--days 8]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402
import fetch_data as fd  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=8)
    args = parser.parse_args()
    cfg = kc.load_config()
    import asf_search

    creds = kc.load_earthdata_credentials(cfg)
    session = kc.earthdata_session(creds)
    wkt = kc.bbox_polygon_wkt(kc.aoi_bbox(cfg))
    today = dt.date.today()
    results = list(asf_search.search(
        intersectsWith=wkt, start=dt.datetime.combine(today - dt.timedelta(days=args.days), dt.time.min),
        end=dt.datetime.combine(today, dt.time.max), dataset="NISAR", processingLevel="GCOV",
        session=session))
    print("сцен:", len(results))
    for p in results:
        pr = p.properties or {}
        print(f"\n{pr.get('fileName')}")
        print("  start:", pr.get("startTime"), "processed:", pr.get("processingDate"))
        print("  bytes:", pr.get("bytes"), "md5:", pr.get("md5sum"))
        print("  url:", pr.get("url"))
        for key in ("alternate", "extra"):
            if pr.get(key):
                print(f"  {key}:", pr.get(key))
        for url in [pr.get("url")] + list((pr.get("alternate") or {}).values()):
            if not url:
                continue
            try:
                r = session.head(url, allow_redirects=True, timeout=60)
                print(f"  HEAD {r.status_code} {r.headers.get('content-length')} {url[:110]}")
            except Exception as exc:  # noqa: BLE001
                print("  HEAD err", exc)


if __name__ == "__main__":
    main()
