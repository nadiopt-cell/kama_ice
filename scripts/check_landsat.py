"""Проверка каталога Landsat (Landsat 8/9 L2) над AOI за последние N дней.

Дополнительный сенсор вне основного пайплайна: показывает, есть ли малооблачные
сцены, которые можно использовать как оптику вместо/вместе с Sentinel-2.

Запуск: .venv\Scripts\python.exe scripts\check_landsat.py --days 14 [--max-cloud 40]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"


def main() -> None:
    parser = argparse.ArgumentParser(description="Проверка Landsat над AOI.")
    parser.add_argument("--days", type=int, default=14, help="окно поиска в днях")
    parser.add_argument("--max-cloud", type=float, default=100.0, help="порог облачности, %%")
    parser.add_argument("--collection", default=COLLECTION, help="коллекция STAC (по умолчанию landsat-c2-l2)")
    parser.add_argument("--wide", action="store_true", help="расширить рамку вокруг AOI на 1.5 градуса")
    args = parser.parse_args()
    cfg = kc.load_config()
    from pystac_client import Client

    today = dt.date.today()
    date_from = today - dt.timedelta(days=args.days)
    print(f"{args.collection}, окно {date_from} .. {today}, облачность < {args.max_cloud:.0f}%")
    bbox = list(kc.aoi_bbox(cfg))
    if args.wide:
        bbox = [bbox[0] - 1.5, bbox[1] - 1.0, bbox[2] + 1.5, bbox[3] + 1.0]

    client = Client.open(STAC_URL, timeout=120)
    search = client.search(
        collections=[args.collection],
        bbox=bbox,
        datetime=f"{date_from}T00:00:00Z/{today}T23:59:59Z",
        max_items=200,
    )
    items = list(search.items())
    print(f"Всего сцен над AOI: {len(items)}")
    if not items:
        return
    rows = []
    for item in items:
        props = item.properties or {}
        cloud = props.get("eo:cloud_cover")
        platform = props.get("platform", "")
        moment = str(props.get("datetime", ""))[:16]
        path = props.get("landsat:wrs_path", "")
        row = props.get("landsat:wrs_row", "")
        tile = props.get("landsat:scene_id", item.id)
        rows.append((moment, platform, path, row, cloud, tile))
    rows.sort()
    for moment, platform, path, row, cloud, tile in rows:
        flag = ""
        if cloud is not None and cloud <= args.max_cloud:
            flag = "   <-- ПРИГОДНА"
        elif cloud is not None and cloud <= 60:
            flag = "   (частично облачная)"
        cloud_text = f"{cloud:5.1f}%" if cloud is not None else "  н/д "
        print(f"  {moment} {platform:12s} path/row {path}/{row}  обл.{cloud_text}  {tile}{flag}")


if __name__ == "__main__":
    main()
