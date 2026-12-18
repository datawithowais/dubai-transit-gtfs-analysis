"""Small helpers for reading a static GTFS feed with pandas.

Adapted from the author's earlier BRT study. Everything is read as text first,
then converted where needed, so that IDs such as "0005" keep their leading zeros.
"""
from __future__ import annotations

import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

DAY_NAMES = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def read_table(z: zipfile.ZipFile, name: str, **kw) -> pd.DataFrame | None:
    match = [n for n in z.namelist() if n.lower().endswith(name)]
    if not match:
        return None
    with z.open(match[0]) as fh:
        return pd.read_csv(fh, dtype=str, keep_default_na=False, encoding="utf-8-sig", **kw)


def load(feed: Path) -> dict[str, pd.DataFrame]:
    """Load the tables this study needs. translations.txt (Arabic names) is not read."""
    with zipfile.ZipFile(feed) as z:
        names = ["agency", "routes", "trips", "stops", "calendar", "calendar_dates",
                 "feed_info", "shapes", "transfers"]
        t = {n: read_table(z, f"{n}.txt") for n in names}
        t["stop_times"] = read_table(
            z, "stop_times.txt",
            usecols=lambda c: c in {"trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence"})
        t["_files"] = pd.DataFrame({"file": z.namelist(),
                                    "bytes": [z.getinfo(n).file_size for n in z.namelist()]})
    return {k: v for k, v in t.items() if v is not None}


def to_seconds(s: pd.Series) -> pd.Series:
    """GTFS times can pass 24:00:00; convert HH:MM:SS to seconds after midnight."""
    parts = s.str.strip().str.split(":", expand=True)
    return (pd.to_numeric(parts[0], errors="coerce") * 3600 + pd.to_numeric(parts[1], errors="coerce") * 60
            + pd.to_numeric(parts[2], errors="coerce"))


def active_services(t: dict, day: date) -> set[str]:
    ds = day.strftime("%Y%m%d")
    wd = DAY_NAMES[day.weekday()]
    active: set[str] = set()
    cal = t.get("calendar")
    if cal is not None and len(cal):
        m = (cal["start_date"] <= ds) & (cal["end_date"] >= ds) & (cal[wd] == "1")
        active |= set(cal.loc[m, "service_id"])
    cd = t.get("calendar_dates")
    if cd is not None and len(cd):
        today = cd[cd["date"] == ds]
        active |= set(today.loc[today["exception_type"] == "1", "service_id"])
        active -= set(today.loc[today["exception_type"] == "2", "service_id"])
    return active


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def shape_lengths(shapes: pd.DataFrame) -> pd.Series:
    sh = shapes.assign(lat=pd.to_numeric(shapes["shape_pt_lat"]), lon=pd.to_numeric(shapes["shape_pt_lon"]),
                       seq=pd.to_numeric(shapes["shape_pt_sequence"])).sort_values(["shape_id", "seq"])
    prev = sh.groupby("shape_id")[["lat", "lon"]].shift()
    seg = haversine_km(prev["lat"], prev["lon"], sh["lat"], sh["lon"])
    return pd.Series(np.nan_to_num(seg.values), index=sh["shape_id"].values).groupby(level=0).sum()


def hhmm(sec: float) -> str:
    if pd.isna(sec):
        return ""
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}"
