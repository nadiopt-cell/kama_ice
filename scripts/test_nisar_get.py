"""Проба GET/Range для нового NISAR GCOV на ASF (диагностика 502).

Запуск: .venv\Scripts\python.exe scripts\test_nisar_get.py [--days 8]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=8)
    args = parser.parse_args()
    cfg = kc.load_config()
    import asf_search

    session = kc.earthdata_session(kc.load_earthdata_credentials(cfg))
    wkt = kc.bbox_polygon_wkt(kc.aoi_bbox(cfg))
    today = dt.date.today()
    results = list(asf_search.search(
        intersectsWith=wkt, start=dt.datetime.combine(today - dt.timedelta(days=args.days), dt.time.min),
        end=dt.datetime.combine(today, dt.time.max), dataset="NISAR", processingLevel="GCOV",
        session=session))
    results.sort(key=lambda p: p.properties.get("startTime") or "", reverse=True)
    p = results[0]
    url = p.properties["url"]
    print("файл:", p.properties.get("fileName"))
    for label, headers in (("HEAD", {}), ("GET 1KB", {"Range": "bytes=0-1023"}),
                           ("GET stream", {})):
        try:
            if label == "HEAD":
                r = session.head(url, timeout=60, allow_redirects=True)
                print(label, r.status_code, r.headers.get("content-length"), r.headers.get("accept-ranges"))
            elif label == "GET 1KB":
                r = session.get(url, headers=headers, timeout=120, allow_redirects=True)
                body = r.content
                print(label, r.status_code, "bytes:", len(body), body[:200])
            else:
                with session.get(url, stream=True, timeout=120, allow_redirects=True) as r:
                    print(label, r.status_code, r.headers.get("content-length"),
                          "first chunk:", len(r.raw.read(65536)))
        except Exception as exc:  # noqa: BLE001
            print(label, "ERR", type(exc).__name__, str(exc)[:160])


if __name__ == "__main__":
    main()
