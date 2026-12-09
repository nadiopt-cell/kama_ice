"""Проверка появления новых сцен S2 / S1 / NISAR относительно inventory.json.

Только поиск: ничего не скачивает и не меняет. Помечает сцены, которых ещё нет в инвентаре.
Запуск: .venv\\Scripts\\python.exe scripts\\check_new_scenes.py [--days 12] [--sensor nisar,s1,s2]
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kama_common as kc  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Поиск новых сцен S2/S1/NISAR.")
    parser.add_argument("--days", type=int, default=12, help="глубина поиска, дней")
    parser.add_argument("--sensor", default="nisar,s1,s2,landsat", help="какие сенсоры проверять")
    args = parser.parse_args()
    cfg = kc.load_config()
    inventory = kc.load_inventory()
    today = dt.date.today()
    start = dt.datetime.combine(today - dt.timedelta(days=args.days), dt.time.min)
    end = dt.datetime.combine(today, dt.time.max)
    wanted = {name.strip().lower() for name in args.sensor.split(",")}
    bbox = kc.aoi_bbox(cfg)
    wkt = kc.bbox_polygon_wkt(bbox)
    print(f"Сегодня {today}, окно поиска: {start.date()} .. {end.date()}")

    def known(sensor: str) -> set:
        return {str(item.get("id")) for item in inventory.get(sensor, {}).get("items", [])}

    if wanted & {"nisar", "s1"}:
        import asf_search

        creds = kc.load_earthdata_credentials(cfg)
        session = kc.earthdata_session(creds) if creds.available else None
        if "nisar" in wanted:
            results = asf_search.search(dataset="NISAR", processingLevel="GCOV", intersectsWith=wkt,
                                        start=start, end=end, session=session)
            print(f"\nNISAR GCOV: сцен за окно {len(results)}")
            for product in results:
                props = product.properties or {}
                name = props.get("fileName")
                is_new = props.get("fileID") not in known("nisar") and name not in known("nisar")
                print(f"  {name} | съёмка {props.get('startTime')} | обработка {props.get('processingDate') or props.get('processingDateTime')}{'   <-- НОВАЯ' if is_new else ''}")
        if "s1" in wanted:
            s1cfg = cfg["search"]["sentinel1"]
            results = asf_search.search(platform=list(s1cfg["platform"]), processingLevel=s1cfg["product_type"],
                                        beamMode=s1cfg["beam_mode"], intersectsWith=wkt, start=start, end=end,
                                        session=session)
            print(f"\nSentinel-1 GRD: сцен за окно {len(results)}")
            for product in results:
                props = product.properties or {}
                name = props.get("fileName")
                is_new = props.get("fileID") not in known("sentinel1") and name not in known("sentinel1")
                print(f"  {name} | {props.get('startTime')} | {props.get('polarization')}"
                      f"{'   <-- НОВАЯ' if is_new else ''}")

    if "landsat" in wanted:
        from pystac_client import Client
        import planetary_computer

        lcfg = cfg["search"]["landsat"]
        client = Client.open(lcfg["stac_url"], modifier=lambda obj: planetary_computer.sign_inplace(obj))
        since = start - dt.timedelta(days=45)
        search = client.search(collections=[lcfg["collection"]], bbox=list(bbox),
                               datetime=f"{since:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}", max_items=300)
        scenes = list(search.items())
        window_start = (today - dt.timedelta(days=args.days)).isoformat()
        fresh = [item for item in scenes
                 if str(item.properties.get("created", ""))[:10] >= window_start]
        fresh.sort(key=lambda item: str(item.properties.get("created", "")))
        print(f"\nLandsat L2: новых публикаций за окно {len(fresh)} (сцен за 45 дн.: {len(scenes)})")
        for item in fresh:
            props = item.properties or {}
            cloud = props.get("eo:cloud_cover")
            created = str(props.get("created", ""))[:16].replace("T", " ")
            is_new = item.id not in known("landsat")
            mark = "   <-- НОВАЯ" if is_new else ""
            platform = props.get("platform")
            wrs = f"{props.get('landsat:wrs_path')}/{props.get('landsat:wrs_row')}"
            print(f"  съёмка {item.datetime:%Y-%m-%d %H:%M} {platform} path/row {wrs} "
                  f"обл.{cloud:.0f}% | опубликован {created}{mark}")

    if "s2" in wanted:
        from pystac_client import Client
        import planetary_computer

        def modifier(obj) -> None:
            planetary_computer.sign_inplace(obj)

        client = Client.open(cfg["search"]["sentinel2"]["stac_urls"][0], modifier=modifier)
        search = client.search(collections=["sentinel-2-l2a"], bbox=list(bbox),
                               datetime=f"{start:%Y-%m-%dT%H:%M:%SZ}/{end:%Y-%m-%dT%H:%M:%SZ}", max_items=100)
        items = list(search.items())
        print(f"\nSentinel-2 L2A: сцен за окно {len(items)}")
        for item in items:
            cloud = item.properties.get("eo:cloud_cover")
            print(f"  {item.datetime:%Y-%m-%d %H:%M} {item.properties.get('platform')} "
                  f"{item.properties.get('s2:mgrs_tile')} обл.{cloud:.0f}%"
                  f"{'   <-- НОВАЯ' if item.id not in known('sentinel2') else ''}")


if __name__ == "__main__":
    main()
