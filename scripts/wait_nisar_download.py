"""Повторяет загрузку NISAR GCOV (2026-12-12), пока ASF не отдаст файл.

ASF на GET отдаёт 502 (временная авария хранилища). Скрипт раз в 3 минуты
запускает fetch_data.py --only nisar; выходит, когда .h5 скачан полностью.

Запуск: .venv\Scripts\python.exe scripts\wait_nisar_download.py [--pattern 20261212] [--attempts 20] [--delay 180]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "nisar"
MIN_BYTES = 2_000_000_000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pattern", default="20261212")
    parser.add_argument("--attempts", type=int, default=20)
    parser.add_argument("--delay", type=int, default=180)
    args = parser.parse_args()

    for attempt in range(1, args.attempts + 1):
        files = list(RAW.glob(f"*{args.pattern}*.h5"))
        done = [f for f in files if f.stat().st_size >= MIN_BYTES]
        if done:
            print(f"файл уже скачан: {done[0].name}", flush=True)
            return
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "fetch_data.py"), "--only", "nisar"],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        tail = [line for line in (proc.stdout + proc.stderr).splitlines()
                if "NISAR" in line or "ERROR" in line][-3:]
        print(f"попытка {attempt}/{args.attempts}: rc={proc.returncode} | {' / '.join(t.strip() for t in tail)}",
              flush=True)
        if proc.returncode == 0:
            files = list(RAW.glob(f"*{args.pattern}*.h5"))
            if any(f.stat().st_size >= MIN_BYTES for f in files):
                print("OK: скачано", flush=True)
                return
        if attempt < args.attempts:
            time.sleep(args.delay)
    print("не удалось: ASF всё ещё отдаёт ошибку", flush=True)


if __name__ == "__main__":
    main()
