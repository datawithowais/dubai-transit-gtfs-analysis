"""Download the Dubai RTA static GTFS feed into data/raw/.

Source: the Mobility Database archive of the RTA feed (feed id mdb-3359), which
stores the copy of the GTFS that RTA publishes on Dubai's open data platform.
Usage:
    py -3 src/download.py
"""
from __future__ import annotations

import hashlib
import urllib.request
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://files.mobilitydatabase.org/mdb-3359/latest.zip"
TARGET = RAW / "dubai_rta_gtfs.zip"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "gtfs-analysis/1.0"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(TARGET, "wb") as fh:
        while True:
            block = resp.read(1 << 20)
            if not block:
                break
            fh.write(block)
    sha = hashlib.sha256(TARGET.read_bytes()).hexdigest()
    (RAW / "download_log.txt").write_text(
        f"url={URL}\ndownloaded={date.today().isoformat()}\nbytes={TARGET.stat().st_size}\nsha256={sha}\n",
        encoding="utf-8")
    print(f"Saved {TARGET} ({TARGET.stat().st_size:,} bytes), sha256 {sha[:12]}...")


if __name__ == "__main__":
    main()
