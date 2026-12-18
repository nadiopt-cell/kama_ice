"""Проверка собранной карты: строки слоёв в HTML и доступность тайлов локально.

Запуск: .venv\Scripts\python.exe scripts\check_map_html.py
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
html = (ROOT / "kama_ice_map.html").read_text(encoding="utf-8")

print(f"HTML: {len(html) / 1024:.1f} КБ")
for key in ("17.12", "12.12", "07.12", "05.12", "Fusion"):
    print(f"  {key}: {html.count(key)}")

ids = sorted(set(re.findall(r"((?:nisar|s1|modis|landsat|s2|fusion)_[a-z0-9_]*)", html)))
print("идентификаторы слоёв:")
for item in ids:
    print("  ", item)

for folder in ("nisar_hh_db_20261212", "nisar_dualpol_rgb_20261212",
               "s1_vv_db_20261217", "fusion_optics_sar"):
    path = ROOT / "data" / "tiles" / folder
    count = len(list(path.rglob("*.webp"))) if path.exists() else 0
    print(f"тайлы {folder}: {count}")
