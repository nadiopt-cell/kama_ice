"""Отчёт о покрытии AOI сценами NISAR GCOV: сколько сцен, по месяцам, трассы, задержки.

Нужен, чтобы понять, годится ли NISAR для регулярного мониторинга водохранилища.
Запуск: .venv\Scripts\python.exe scripts\nisar_coverage_report.py [--start 2025-01-01]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections import Counter
from pathlib import Path

import shapely.geometry

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asf_search  # noqa: E402

import kama_common as kc  # noqa: E402


def parse_name(name: str) -> tuple[str, str, str]:
    """Из имени файла NISAR: трасса, кадр, направление (A/D)."""
    parts = name.split("_")
    if len(parts) < 8:
        return "?", "?", "?"
    return parts[4], parts[5], parts[6]


def plot_timeline(rows: list[dict], path: Path) -> None:
    """Временная диаграмма: даты съёмки по семействам трасса/кадр, размер точки — покрытие AOI."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    families = sorted({f"{row['frame']}{row['direction']}" for row in rows})
    positions = {name: index for index, name in enumerate(families)}
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=130)
    for name in families:
        points = [row for row in rows if f"{row['frame']}{row['direction']}" == name]
        ax.scatter([row["moment"] for row in points], [positions[name]] * len(points),
                   s=[25 + 120 * row["coverage"] for row in points], alpha=0.75,
                   label=f"кадр {name}")
    ax.set_yticks(list(positions.values()))
    ax.set_yticklabels([f"кадр {name}" for name in families], fontsize=9)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_title("NISAR GCOV над AOI: даты съёмки (размер точки — покрытие AOI)", fontsize=10)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сколько сцен NISAR покрывает AOI.")
    parser.add_argument("--start", default="2025-01-01", help="начало периода")
    parser.add_argument("--plot", default=None, help="сохранить диаграмму дат съёмки в PNG")
    args = parser.parse_args()
    cfg = kc.load_config()
    creds = kc.load_earthdata_credentials(cfg)
    session = kc.earthdata_session(creds) if creds.available else None
    bbox = kc.aoi_bbox(cfg)
    aoi = shapely.geometry.box(*bbox)
    wkt = kc.bbox_polygon_wkt(bbox)
    start = dt.datetime.combine(dt.date.fromisoformat(args.start), dt.time.min)
    end = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)

    products = list(asf_search.search(dataset="NISAR", processingLevel="GCOV", intersectsWith=wkt,
                                      start=start, end=end, session=session))
    print(f"NISAR GCOV над AOI, {start:%d.%m.%Y}..{end:%d.%m.%Y}: сцен {len(products)}")
    if not products:
        return

    rows = []
    for product in products:
        props = product.properties or {}
        moment = kc.parse_utc(props.get("startTime"))
        processed = props.get("processingDate")
        processed_dt = kc.parse_utc(processed) if processed else None
        try:
            geometry = shapely.geometry.shape(product.geometry)
            coverage = float(geometry.intersection(aoi).area / aoi.area) if geometry.is_valid else 0.0
        except Exception:  # noqa: BLE001
            coverage = 0.0
        track, frame, direction = parse_name(str(props.get("fileName", "")))
        latency = (processed_dt - moment).total_seconds() / 86400 if processed_dt else None
        rows.append({"moment": moment, "coverage": coverage, "track": track, "frame": frame,
                     "direction": direction, "latency": latency})
    rows.sort(key=lambda row: row["moment"])

    months = Counter(row["moment"].strftime("%Y-%m") for row in rows)
    days = {row["moment"].date() for row in rows}
    print(f"Уникальных дат съёмки: {len(days)}")
    print("\nПо месяцам:")
    for month in sorted(months):
        month_days = {row["moment"].date() for row in rows if row["moment"].strftime("%Y-%m") == month}
        print(f"  {month}: сцен {months[month]:3d}, дней {len(month_days):2d}")

    pairs = Counter((row["track"], row["frame"], row["direction"]) for row in rows)
    print("\nТрасса/кадр/направление (сколько раз снято):")
    for (track, frame, direction), count in sorted(pairs.items(), key=lambda item: -item[1]):
        covered = [row["coverage"] for row in rows
                   if (row["track"], row["frame"], row["direction"]) == (track, frame, direction)]
        print(f"  {track}/{frame} {direction}: {count:3d} сцен, покрытие AOI "
              f"{min(covered) * 100:.0f}-{max(covered) * 100:.0f} %")

    strong = [row for row in rows if row["coverage"] >= 0.5]
    print(f"\nСцен с покрытием AOI ≥ 50 %: {len(strong)}, уникальных дат: {len({r['moment'].date() for r in strong})}")
    latencies = [row["latency"] for row in rows if row["latency"] is not None]
    if latencies:
        latencies.sort()
        median = latencies[len(latencies) // 2]
        print(f"Задержка публикации: медиана {median:.1f} сут, "
              f"мин {latencies[0]:.1f}, макс {latencies[-1]:.1f}")
    ordered = sorted(days)
    gaps = [(later - earlier).days for earlier, later in zip(ordered, ordered[1:])]
    if gaps:
        gaps.sort()
        print(f"Интервал между съёмками: медиана {gaps[len(gaps) // 2]} дн, "
              f"мин {gaps[0]}, макс {gaps[-1]}; первый снимок {ordered[0]:%d.%m.%Y}, последний {ordered[-1]:%d.%m.%Y}")
    print("\nДаты съёмки:")
    line = []
    for day in ordered:
        line.append(day.strftime("%d.%m"))
        if len(line) == 10:
            print("  " + "  ".join(line))
            line = []
    if line:
        print("  " + "  ".join(line))

    if args.plot:
        plot_timeline(rows, kc.ROOT / args.plot)
        print(f"\nДиаграмма: {args.plot}")

    print("\nПоследние 10 сцен:")
    for row in rows[-10:]:
        latency = f"{row['latency']:.1f} сут" if row["latency"] is not None else "н/д"
        print(f"  {row['moment']:%d.%m.%Y %H:%M}  {row['track']}/{row['frame']} {row['direction']}  "
              f"покрытие {row['coverage'] * 100:5.1f} %  задержка {latency}")


if __name__ == "__main__":
    main()
