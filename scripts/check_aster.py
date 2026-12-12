"""Проверка наличия сцен ASTER (Terra) над AOI через каталог NASA CMR.

ASTER: 15 м (VNIR), 90 м (TIR, температура поверхности). Съёмка по заявке, поэтому
покрытие неравномерное; свежие данные лежат в LP DAAC, а не в Planetary Computer.
Запуск: .venv\Scripts\python.exe scripts\check_aster.py [--days 120] [--short-name AST_L1T]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

CMR_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Сцены ASTER над AOI (NASA CMR).")
    parser.add_argument("--days", type=int, default=120, help="глубина поиска, дней")
    parser.add_argument("--short-name", default="AST_L1T", help="короткое имя продукта (AST_L1T, AST_08, ...)")
    args = parser.parse_args()
    cfg = kc.load_config()
    left, bottom, right, top = kc.aoi_bbox(cfg)
    today = dt.date.today()
    start = today - dt.timedelta(days=args.days)
    params = {
        "short_name": args.short_name,
        "bounding_box": f"{left},{bottom},{right},{top}",
        "temporal": f"{start}T00:00:00Z,{today}T23:59:59Z",
        "page_size": 200,
    }
    response = requests.get(CMR_URL, params=params, timeout=120)
    response.raise_for_status()
    entries = response.json().get("feed", {}).get("entry", [])
    print(f"ASTER {args.short_name} над AOI, {start} .. {today}: сцен {len(entries)}")
    rows = []
    for entry in entries:
        moment = str(entry.get("time_start", ""))[:16].replace("T", " ")
        cloud = entry.get("cloud_cover")
        rows.append((moment, entry.get("title", entry.get("granule_ur", "")), cloud))
    for moment, title, cloud in sorted(rows):
        cloud_text = f"обл. {float(cloud):5.1f}%" if cloud not in (None, "") else "обл. н/д"
        print(f"  {moment}  {cloud_text}  {title[:60]}")


if __name__ == "__main__":
    main()
