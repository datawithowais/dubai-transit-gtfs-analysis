"""Scheduled-service analysis of Dubai's public transport network from the RTA open GTFS feed.

Usage:
    py -3 src/analysis.py [data/raw/dubai_rta_gtfs.zip]

Reads only the published timetable. Writes tables to output/, charts to
output/charts/ and the headline numbers to output/key_numbers.csv, which
src/report.py turns into output/report.html.
"""
from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from gtfs_tools import load, to_seconds, active_services, haversine_km, shape_lengths, hhmm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
CHARTS = OUT / "charts"
FEED = ROOT / "data" / "raw" / "dubai_rta_gtfs.zip"

MODES = {"1": "Metro", "0": "Tram", "3": "Bus", "4": "Marine"}
AM_PEAK = (7 * 3600, 9 * 3600)       # 07:00 to 09:00, used for headways and stop frequency
CATCHMENT_M = (400, 800)            # straight-line walking distances to rail stations
BUS_LANE_THRESHOLD = 30             # buses an hour in one direction on one stop-to-stop link
PLAUSIBLE_BUS_KMH = 75              # an average above this, stops included, suggests the shape and timetable disagree
PLAUSIBLE_INTERCITY_KMH = 100       # same check for intercity (E) routes, which use motorways

INK, ACCENT, MUTED, GRID, LIGHT = "#1f2933", "#c2410c", "#7b8794", "#e4e7eb", "#cbd2d9"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 130, "axes.axisbelow": True,
})

KEY: dict[str, object] = {}


def key(name: str, value, note: str = ""):
    KEY[name] = (value, note)
    return value


# ---------------------------------------------------------------- preparation
def study_week(t: dict) -> list[date]:
    """First full Monday-to-Sunday week starting at least seven days after the feed starts."""
    start = datetime.strptime(t["calendar"]["start_date"].min(), "%Y%m%d").date() + timedelta(days=7)
    monday = start + timedelta(days=(7 - start.weekday()) % 7)
    return [monday + timedelta(days=i) for i in range(7)]


def prepare(t: dict):
    routes = t["routes"].copy()
    routes["mode"] = routes["route_type"].map(MODES).fillna("Other")
    routes["line"] = routes["route_short_name"]
    routes.loc[routes["route_short_name"].str.startswith("MRed"), "line"] = "Red Line"
    routes.loc[routes["route_short_name"] == "MGrn", "line"] = "Green Line"
    routes.loc[routes["route_short_name"] == "T1", "line"] = "Tram"

    trips = t["trips"].merge(routes[["route_id", "mode", "line", "route_short_name"]], on="route_id", how="left")
    st = t["stop_times"]
    st = st.assign(dep=to_seconds(st["departure_time"]), arr=to_seconds(st["arrival_time"]),
                   seq=pd.to_numeric(st["stop_sequence"])).sort_values(["trip_id", "seq"])
    st = st.merge(trips[["trip_id", "service_id", "mode", "line", "route_id", "direction_id"]], on="trip_id")

    g = st.groupby("trip_id")
    tt = pd.DataFrame({"start": g["dep"].first(), "end": g["arr"].last(), "n_stops": g.size(),
                       "first_stop": g["stop_id"].first()})
    tt = tt.join(trips.set_index("trip_id")[["route_id", "service_id", "shape_id", "direction_id", "mode", "line",
                                             "route_short_name"]])
    lengths = shape_lengths(t["shapes"])
    tt["km"] = tt["shape_id"].map(lengths)
    tt["minutes"] = (tt["end"] - tt["start"]) / 60
    tt["speed_kmh"] = tt["km"] / (tt["minutes"] / 60)
    tt = tt.reset_index()

    stops = t["stops"].copy()
    stops["lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops["lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")
    modes_at_stop = st.groupby("stop_id")["mode"].agg(lambda s: set(s))
    stops["modes"] = stops["stop_id"].map(modes_at_stop)
    stops["is_rail"] = stops["modes"].map(lambda m: isinstance(m, set) and bool(m & {"Metro", "Tram"}))
    stops["is_bus"] = stops["modes"].map(lambda m: isinstance(m, set) and "Bus" in m)
    # Metro and tram platforms are listed one per direction ("... Metro Station 1", "... 2"); join them by name.
    # Names are not fully consistent ("Union  (Green Line ) Metro Station", "Metro station1"), so normalise
    # them into a key and keep the first spelling for display.
    name = stops["stop_name"].str.replace(r"\s*\d+$", "", regex=True)
    norm = (name.str.replace(r"\(.*?\)", "", regex=True).str.replace(r"\s+", " ", regex=True)
            .str.strip().str.lower())
    first = name[stops["modes"].notna()].groupby(norm).first().str.replace(r"\s+", " ", regex=True).str.strip()
    stops["station"] = norm.map(first).fillna(name.str.strip())
    return routes, trips, st, tt, stops


# ---------------------------------------------------------------- network by day
def network_by_day(tt: pd.DataFrame, t: dict, week: list[date]) -> pd.DataFrame:
    rows = []
    for d in week:
        svc = active_services(t, d)
        day = tt[tt["service_id"].isin(svc)]
        for mode, g in day.groupby("mode"):
            rows.append({"date": d.isoformat(), "day": d.strftime("%A"), "mode": mode,
                         "routes": g["route_id"].nunique(), "trips": len(g),
                         "vehicle_km": round(g["km"].sum()), "vehicle_hours": round(g["minutes"].sum() / 60),
                         "first_departure": hhmm(g["start"].min()), "last_arrival": hhmm(g["end"].max())})
    return pd.DataFrame(rows)


def in_service(tt: pd.DataFrame, step: int = 300) -> pd.Series:
    grid = np.arange(0, 28 * 3600, step)
    s = np.sort(tt["start"].dropna().values)
    e = np.sort(tt["end"].dropna().values)
    return pd.Series(np.searchsorted(s, grid, side="right") - np.searchsorted(e, grid, side="right"),
                     index=grid / 3600)


# ---------------------------------------------------------------- metro frequency
def rail_departures_by_hour(st: pd.DataFrame, stops: pd.DataFrame, t: dict, week: list[date]) -> pd.DataFrame:
    """Departures per hour, per line and direction, at one station on the line's core section.

    The station is fixed for the whole week: on the first day, the station whose quieter direction
    still has the most departures, so it is served by every service pattern in both directions."""
    rail = st[st["mode"].isin(["Metro", "Tram"])].merge(stops[["stop_id", "station"]], on="stop_id")
    first = rail[rail["service_id"].isin(active_services(t, week[0]))]
    core = (first.drop_duplicates(["trip_id", "station"]).groupby(["line", "station", "direction_id"]).size().groupby(["line", "station"]).min()
            .groupby("line").idxmax().map(lambda x: x[1]))
    rows = []
    for d in week:
        svc = active_services(t, d)
        day = rail[rail["service_id"].isin(svc)]
        for (line, direction), g in day.groupby(["line", "direction_id"]):
            busiest = core[line]
            # One count per trip, so a loop that calls twice at the same station is not counted twice.
            dep = g[g["station"] == busiest].drop_duplicates("trip_id")["dep"]
            hours = (dep // 3600).astype(int).value_counts().sort_index()
            for h, n in hours.items():
                rows.append({"date": d.isoformat(), "day": d.strftime("%A"), "line": line,
                             "direction_id": direction, "station": busiest, "hour": h, "departures": n,
                             "headway_min": round(60 / n, 1)})
    return pd.DataFrame(rows)


def rail_span(st: pd.DataFrame, t: dict, week: list[date]) -> pd.DataFrame:
    rail = st[st["mode"].isin(["Metro", "Tram"])]
    rows = []
    for d in week:
        day = rail[rail["service_id"].isin(active_services(t, d))]
        for line, g in day.groupby("line"):
            first = g.groupby("trip_id")["dep"].first()
            last = g.groupby("trip_id")["arr"].last()
            rows.append({"date": d.isoformat(), "day": d.strftime("%A"), "line": line,
                         "trips": g["trip_id"].nunique(), "first_departure": hhmm(first.min()),
                         "last_arrival": hhmm(last.max()), "span_hours": round((last.max() - first.min()) / 3600, 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- bus routes
def route_group(name: str) -> str:
    if name.startswith("F"):
        return "Metro feeder (F)"
    if name.startswith("E"):
        return "Intercity (E)"
    if name.startswith("X"):
        return "Express (X)"
    if name.startswith("N"):
        return "Night (N)"
    return "City and other"


def bus_route_kpis(tt: pd.DataFrame, day_services: set[str]) -> pd.DataFrame:
    bus = tt[(tt["mode"] == "Bus") & tt["service_id"].isin(day_services)].copy()
    am = bus[(bus["start"] >= AM_PEAK[0]) & (bus["start"] < AM_PEAK[1])]

    def headway(df):
        # Median gap between departures from the first stop, in the direction with more trips.
        best = df.groupby("direction_id").size().idxmax()
        gaps = df[df["direction_id"] == best].sort_values("start").groupby("first_stop")["start"].diff().dropna() / 60
        return gaps.median() if len(gaps) else np.nan

    hw = am.groupby("route_short_name").apply(headway, include_groups=False)
    k = bus.groupby("route_short_name").agg(
        trips=("trip_id", "size"), first_dep=("start", "min"), last_arr=("end", "max"),
        median_km=("km", "median"), median_minutes=("minutes", "median"), median_kmh=("speed_kmh", "median"),
        vehicle_km=("km", "sum"))
    k["am_trips"] = am.groupby("route_short_name").size()
    k["am_peak_headway_min"] = hw
    k["span_hours"] = (k["last_arr"] - k["first_dep"]) / 3600
    k["first_dep"] = k["first_dep"].map(hhmm)
    k["last_arr"] = k["last_arr"].map(hhmm)
    k["group"] = [route_group(n) for n in k.index]
    k["am_trips"] = k["am_trips"].fillna(0).astype(int)

    def band(h, n):
        if n == 0 or pd.isna(h):
            return "No departures 07-09" if n == 0 else "One departure 07-09"
        if h <= 10:
            return "10 min or better"
        if h <= 15:
            return "11 to 15 min"
        if h <= 20:
            return "16 to 20 min"
        if h <= 30:
            return "21 to 30 min"
        return "Over 30 min"

    k["frequency_band"] = [band(h, n) for h, n in zip(k["am_peak_headway_min"], k["am_trips"])]
    return k.round(1).sort_values("trips", ascending=False)


# ---------------------------------------------------------------- bus stops and corridors
def stop_frequency(st: pd.DataFrame, stops: pd.DataFrame, day_services: set[str]) -> pd.DataFrame:
    bus = st[(st["mode"] == "Bus") & st["service_id"].isin(day_services)]
    am = bus[(bus["dep"] >= AM_PEAK[0]) & (bus["dep"] < AM_PEAK[1])]
    hours = (AM_PEAK[1] - AM_PEAK[0]) / 3600
    f = pd.DataFrame({"day_departures": bus.groupby("stop_id").size(),
                      "am_departures_per_hour": am.groupby("stop_id").size() / hours,
                      "routes": bus.groupby("stop_id")["route_id"].nunique()}).fillna(0)
    f = f.join(stops.set_index("stop_id")[["stop_name", "lat", "lon"]])
    return f.sort_values("day_departures", ascending=False)


def corridor_links(st: pd.DataFrame, stops: pd.DataFrame, day_services: set[str]) -> pd.DataFrame:
    """Buses per hour on each directed stop-to-stop link, combining all bus routes, in the link's busiest hour."""
    bus = st[(st["mode"] == "Bus") & st["service_id"].isin(day_services)][["trip_id", "stop_id", "dep", "route_id"]]
    nxt = bus.groupby("trip_id")["stop_id"].shift(-1)
    links = bus.assign(to_stop=nxt).dropna(subset=["to_stop"])
    links = links.assign(hour=(links["dep"] // 3600).astype(int))
    per_hour = links.groupby(["stop_id", "to_stop", "hour"]).size().rename("buses").reset_index()
    peak = per_hour.sort_values("buses", ascending=False).drop_duplicates(["stop_id", "to_stop"])
    routes = links.groupby(["stop_id", "to_stop"])["route_id"].nunique().rename("routes")
    day = links.groupby(["stop_id", "to_stop"]).size().rename("buses_per_day")
    out = peak.set_index(["stop_id", "to_stop"]).join(routes).join(day).reset_index()
    s = stops.set_index("stop_id")
    out["from_name"] = out["stop_id"].map(s["stop_name"])
    out["to_name"] = out["to_stop"].map(s["stop_name"])
    for end, col in (("from", "stop_id"), ("to", "to_stop")):
        out[f"{end}_lat"] = out[col].map(s["lat"])
        out[f"{end}_lon"] = out[col].map(s["lon"])
    out["length_m"] = (haversine_km(out["from_lat"], out["from_lon"], out["to_lat"], out["to_lon"]) * 1000).round()
    out = out.rename(columns={"stop_id": "from_stop", "hour": "busiest_hour", "buses": "buses_busiest_hour"})
    # Movements inside a bus station (for example arrival bay to parking) are not street corridors.
    base = lambda n: n.split("Bus Station")[0].strip() if "Bus Station" in n else None
    out["inside_bus_station"] = [base(a) is not None and base(a) == base(b)
                                 for a, b in zip(out["from_name"].fillna(""), out["to_name"].fillna(""))]
    return out.sort_values(["buses_busiest_hour", "buses_per_day"], ascending=False)


def nearest_distance_m(lat, lon, tlat, tlon) -> np.ndarray:
    """Distance from each point to the nearest target point (straight line, metres)."""
    out = np.empty(len(lat))
    for i in range(0, len(lat), 500):
        d = haversine_km(lat[i:i + 500, None], lon[i:i + 500, None], tlat[None, :], tlon[None, :])
        out[i:i + 500] = d.min(axis=1) * 1000
    return out


def rail_station_access(stops: pd.DataFrame, freq: pd.DataFrame, bus_routes_at_stop: pd.Series) -> pd.DataFrame:
    """For each metro or tram station: bus stops, bus routes and peak bus departures within 400 m."""
    rail = stops[stops["is_rail"]].groupby("station").agg(lat=("lat", "mean"), lon=("lon", "mean"),
                                                           modes=("modes", lambda s: "/".join(sorted(set().union(*s)
                                                                                                    & {"Metro", "Tram"}))))
    bus = stops[stops["is_bus"]].copy()
    bus = bus.join(freq[["am_departures_per_hour"]], on="stop_id")
    rows = []
    for name, r in rail.iterrows():
        d = haversine_km(r["lat"], r["lon"], bus["lat"].values, bus["lon"].values) * 1000
        near = bus[d <= CATCHMENT_M[0]]
        routes = set().union(*near["stop_id"].map(bus_routes_at_stop).dropna()) if len(near) else set()
        feeders = sorted(x for x in routes if x.startswith("F"))
        rows.append({"station": name, "mode": r["modes"], "bus_stops_400m": len(near),
                     "bus_routes_400m": len(routes), "feeder_routes_400m": len(feeders),
                     "am_bus_departures_per_hour_400m": round(near["am_departures_per_hour"].fillna(0).sum(), 1),
                     "nearest_bus_stop_m": round(d.min()), "lat": round(r["lat"], 6), "lon": round(r["lon"], 6)})
    return pd.DataFrame(rows).sort_values("am_bus_departures_per_hour_400m")


# ---------------------------------------------------------------- data quality
def quality(t: dict, tt: pd.DataFrame, stops: pd.DataFrame, week: list[date]) -> tuple[pd.DataFrame, pd.DataFrame]:
    issues = []
    used = set(t["stop_times"]["stop_id"])
    unused = stops[~stops["stop_id"].isin(used)]
    for _, s in unused.iterrows():
        issues.append({"check": "Stop not used by any trip", "id": s["stop_id"], "detail": s["stop_name"]})
    dup = stops[stops.duplicated(["stop_lat", "stop_lon"], keep=False) & stops["stop_id"].isin(used)]
    for _, s in dup.iterrows():
        issues.append({"check": "Two or more stops share exact coordinates", "id": s["stop_id"],
                       "detail": f"{s['stop_name']} ({s['stop_lat']}, {s['stop_lon']})"})
    intercity = tt["route_short_name"].fillna("").str.startswith("E")
    fast = tt[(tt["mode"] == "Bus") & (((tt["speed_kmh"] > PLAUSIBLE_BUS_KMH) & ~intercity)
                                       | ((tt["speed_kmh"] > PLAUSIBLE_INTERCITY_KMH) & intercity))]
    for _, r in fast.iterrows():
        issues.append({"check": "Bus trip faster than is plausible (shape and timetable disagree)", "id": r["trip_id"],
                       "detail": f"route {r['route_short_name']}, {r['km']:.1f} km in {r['minutes']:.0f} min"})
    zero = tt[tt["minutes"] <= 0]
    for _, r in zero.iterrows():
        issues.append({"check": "Trip with zero or negative running time", "id": r["trip_id"],
                       "detail": f"route {r['route_short_name']}"})
    cal = t["calendar"]
    used_svc = set(t["trips"]["service_id"])
    for s in sorted(set(cal["service_id"]) - used_svc):
        issues.append({"check": "Calendar entry not used by any trip", "id": s, "detail": ""})
    fi = t.get("feed_info")
    missing = [c for c in ["feed_start_date", "feed_end_date", "feed_version", "feed_contact_email"]
               if fi is None or c not in fi.columns or (fi[c] == "").all()]
    for c in missing:
        issues.append({"check": "Recommended feed_info field missing", "id": c, "detail": "feed_info.txt"})
    rail = stops[stops["is_rail"]]
    raw = rail["stop_name"].str.replace(r"\s*\d+$", "", regex=True).str.strip()
    spellings = raw.groupby(rail["station"]).unique()
    for station, names in spellings.items():
        if len(names) > 1:
            issues.append({"check": "Same rail station under different spellings", "id": station,
                           "detail": " | ".join(names)})
    issues = pd.DataFrame(issues)

    end = cal["end_date"].max()
    summary = pd.DataFrame([
        {"check": "Service dates covered by the calendar", "result": f"{cal['start_date'].min()} to {end}"},
        {"check": "Holiday or special-day exceptions (calendar_dates.txt rows)",
         "result": str(len(t.get('calendar_dates', [])))},
    ] + [{"check": c, "result": f"{n:,}"} for c, n in issues["check"].value_counts().items()])
    return summary, issues


# ---------------------------------------------------------------- charts
def chart_in_service(tt: pd.DataFrame, t: dict, week: list[date], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    days = [(week[0], "Monday", INK), (week[4], "Friday", ACCENT), (week[6], "Sunday", MUTED)]
    for ax, mode, title in ((axes[0], "Bus", "Buses in service"), (axes[1], "Metro", "Metro trains in service")):
        for d, label, colour in days:
            sub = tt[(tt["mode"] == mode) & tt["service_id"].isin(active_services(t, d))]
            s = in_service(sub)
            ax.plot(s.index, s.values, color=colour, lw=1.8 if label != "Sunday" else 1.4,
                    ls="-" if label != "Sunday" else "--", label=label)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlim(4, 27)
        ax.set_xticks(range(4, 28, 4))
        ax.set_xticklabels([f"{h % 24:02d}:00" for h in range(4, 28, 4)])
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper left", fontsize=9)
    fig.text(0.01, 0.01, "Scheduled trips running at each moment, 5-minute steps. Hours after midnight run past 24:00 on the right.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def chart_metro_headways(dep: pd.DataFrame, week: list[date], path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    days = [(week[0], "Monday to Thursday", INK, "-"), (week[5], "Saturday", ACCENT, "-"), (week[6], "Sunday", MUTED, "--")]
    for ax, line in zip(axes, ["Red Line", "Green Line"]):
        for d, label, colour, ls in days:
            sub = dep[(dep["line"] == line) & (dep["date"] == d.isoformat())]
            sub = sub[sub["direction_id"] == sub["direction_id"].min()]
            s = sub.set_index("hour")["departures"].reindex(range(4, 27), fill_value=0)
            ax.step(s.index + 0.5, s.values, where="mid", color=colour, ls=ls, lw=1.8, label=label)
        stn = dep[dep["line"] == line]["station"].iloc[0]
        ax.set_title(f"{line}: trains an hour at {stn.replace(' Metro Station', '')}", loc="left", fontsize=10.5, color=INK)
        ax.set_xticks(range(4, 28, 4))
        ax.set_xticklabels([f"{h % 24:02d}:00" for h in range(4, 28, 4)])
    axes[0].set_ylabel("Trains per hour, one direction")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(0.01, 0.01, "Monday to Thursday timetables are identical; Friday matches them by day and runs about an hour later at night.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def chart_headway_bands(k: pd.DataFrame, path: Path):
    order = ["10 min or better", "11 to 15 min", "16 to 20 min", "21 to 30 min", "Over 30 min",
             "One departure 07-09", "No departures 07-09"]
    counts = k["frequency_band"].value_counts().reindex(order, fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    colours = [ACCENT if i < 2 else (INK if i < 5 else LIGHT) for i in range(len(order))]
    ax.barh(order[::-1], counts.values[::-1], color=colours[::-1])
    for y, v in enumerate(counts.values[::-1]):
        ax.text(v + 0.5, y, str(v), va="center", fontsize=9, color=INK)
    ax.set_xlabel("Bus routes (typical Monday)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Morning peak frequency of bus routes, 07:00 to 09:00", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_map(links: pd.DataFrame, st: pd.DataFrame, stops: pd.DataFrame, rail_access: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 8.2))
    ax.grid(False)
    lk = links[(links["length_m"] < 3000)].copy()
    lat0 = np.radians(25.15)
    def seg(df):
        return np.stack([np.c_[df["from_lon"] * np.cos(lat0), df["from_lat"]],
                         np.c_[df["to_lon"] * np.cos(lat0), df["to_lat"]]], axis=1)
    low = lk[lk["buses_busiest_hour"] < 15]
    mid = lk[(lk["buses_busiest_hour"] >= 15) & (lk["buses_busiest_hour"] < BUS_LANE_THRESHOLD)]
    high = lk[lk["buses_busiest_hour"] >= BUS_LANE_THRESHOLD]
    ax.add_collection(LineCollection(seg(low), colors=LIGHT, linewidths=0.6, label="Under 15 buses an hour"))
    ax.add_collection(LineCollection(seg(mid), colors=MUTED, linewidths=1.3, label="15 to 29"))
    ax.add_collection(LineCollection(seg(high), colors=ACCENT, linewidths=2.6,
                                     label=f"{BUS_LANE_THRESHOLD} or more"))
    rail = rail_access
    ax.scatter(rail["lon"] * np.cos(lat0), rail["lat"], s=10, color=INK, zorder=3, label="Metro and tram stations")
    ax.set_aspect("equal")
    # Frame on the area served by metro and tram, plus a margin, so outlying and intercity links do not shrink the map.
    xs, ys = rail["lon"] * np.cos(lat0), rail["lat"]
    ax.set_xlim(xs.min() - 0.03, xs.max() + 0.06)
    ax.set_ylim(ys.min() - 0.02, ys.max() + 0.03)
    # Label the busiest links with the area name (text before the first comma or digit).
    labelled = []
    for _, r in high.sort_values("buses_busiest_hour", ascending=False).iterrows():
        x, y = r["from_lon"] * np.cos(lat0), r["from_lat"]
        if any(abs(x - a) < 0.012 and abs(y - b) < 0.012 for a, b in labelled):
            continue
        labelled.append((x, y))
        area = r["from_name"].split(",")[0].strip()
        area = "".join(ch for ch in area if not ch.isdigit()).replace(" -", "").strip()
        ax.annotate(f"{area} ({int(r['buses_busiest_hour'])})", (x, y), xytext=(8, -3), textcoords="offset points",
                    fontsize=8, color=ACCENT)
    # 5 km scale bar in the lower right corner.
    x1, y0 = ax.get_xlim()[1] - 0.02, ax.get_ylim()[0] + 0.015
    km5 = 5 / (111.32 * np.cos(lat0)) * np.cos(lat0)
    ax.plot([x1 - km5, x1], [y0, y0], color=INK, lw=2)
    ax.text(x1 - km5 / 2, y0 + 0.006, "5 km", ha="center", fontsize=8, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9, title="Buses in the busiest hour, one direction",
              title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_station_access(acc: pd.DataFrame, path: Path, n: int = 15):
    metro = acc[acc["mode"].str.contains("Metro")]
    sub = metro.sort_values("am_bus_departures_per_hour_400m").head(n)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    names = sub["station"].str.replace(r"\s*Metro [Ss]tation", "", regex=True)
    ax.barh(names, sub["am_bus_departures_per_hour_400m"], color=ACCENT)
    for y, (v, r) in enumerate(zip(sub["am_bus_departures_per_hour_400m"], sub["bus_routes_400m"])):
        ax.text(v + 0.3, y, f"{v:g} buses an hour, {r} route{'s' if r != 1 else ''}", va="center", fontsize=8.5,
                color=INK)
    ax.invert_yaxis()
    ax.set_xlabel("Bus departures an hour within 400 m of the station, 07:00 to 09:00")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Metro stations with the fewest bus connections ({n} of {len(metro)})", loc="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main(feed: Path = FEED):
    OUT.mkdir(exist_ok=True)
    CHARTS.mkdir(exist_ok=True)
    t = load(feed)
    routes, trips, st, tt, stops = prepare(t)
    week = study_week(t)
    monday, friday, saturday, sunday = week[0], week[4], week[5], week[6]
    mon_svc = active_services(t, monday)

    key("feed_start", t["calendar"]["start_date"].min())
    key("feed_end", t["calendar"]["end_date"].max())
    key("week_start", monday.isoformat())
    key("week_end", sunday.isoformat())
    key("routes_total", len(routes))
    key("stops_total", len(stops))
    key("trips_total", len(t["trips"]))
    key("stop_times_total", len(t["stop_times"]))
    for m in MODES.values():
        key(f"routes_{m.lower()}", int((routes["mode"] == m).sum()))

    # 1. Network by day
    net = network_by_day(tt, t, week)
    net.to_csv(OUT / "network_by_day.csv", index=False)
    piv = net.pivot_table(index="day", columns="mode", values="trips", aggfunc="sum")
    for m in ["Bus", "Metro", "Tram", "Marine"]:
        for d in week:
            key(f"trips_{m.lower()}_{d.strftime('%a').lower()}", int(piv.loc[d.strftime('%A'), m])
                if m in piv and pd.notna(piv.loc[d.strftime('%A'), m]) else 0)
    vk = net.pivot_table(index="day", columns="mode", values="vehicle_km", aggfunc="sum")
    vh = net.pivot_table(index="day", columns="mode", values="vehicle_hours", aggfunc="sum")
    for d in week:
        key(f"bus_vkm_{d.strftime('%a').lower()}", int(vk.loc[d.strftime('%A'), "Bus"]))
        key(f"bus_vh_{d.strftime('%a').lower()}", int(vh.loc[d.strftime('%A'), "Bus"]))
    bus_peak = {}
    for d in (monday, friday, saturday, sunday):
        s = in_service(tt[(tt["mode"] == "Bus") & tt["service_id"].isin(active_services(t, d))])
        bus_peak[d] = s
        key(f"bus_peak_in_service_{d.strftime('%a').lower()}", int(s.max()))
        key(f"bus_peak_time_{d.strftime('%a').lower()}", hhmm(s.idxmax() * 3600))
    key("bus_in_service_mon_0800", int(bus_peak[monday].loc[8.0]))
    key("bus_in_service_fri_0800", int(bus_peak[friday].loc[8.0]))
    key("bus_in_service_mon_1100", int(bus_peak[monday].loc[11.0]))
    key("bus_midday_min_mon", int(bus_peak[monday].loc[10:15].min()))
    chart_in_service(tt, t, week, CHARTS / "vehicles_in_service.png")

    # 2. Rail frequency and span
    dep = rail_departures_by_hour(st, stops, t, week)
    dep.to_csv(OUT / "rail_departures_by_hour.csv", index=False)
    span = rail_span(st, t, week)
    span.to_csv(OUT / "rail_service_span.csv", index=False)
    chart_metro_headways(dep, week, CHARTS / "metro_trains_per_hour.png")
    for line in ["Red Line", "Green Line", "Tram"]:
        for d in (monday, friday, saturday, sunday):
            sub = dep[(dep["line"] == line) & (dep["date"] == d.isoformat())]
            sub = sub[sub["direction_id"] == sub["direction_id"].min()]
            a = line.split()[0].lower()
            dd = d.strftime('%a').lower()
            key(f"{a}_max_tph_{dd}", int(sub["departures"].max()))
            key(f"{a}_max_tph_hour_{dd}", f"{int(sub.loc[sub['departures'].idxmax(), 'hour']):02d}:00")
            key(f"{a}_station", sub["station"].iloc[0])
            row = span[(span["line"] == line) & (span["date"] == d.isoformat())].iloc[0]
            key(f"{a}_first_{dd}", row["first_departure"])
            key(f"{a}_last_{dd}", row["last_arrival"])
            key(f"{a}_span_{dd}", row["span_hours"])
            key(f"{a}_trips_{dd}", int(row["trips"]))
            for h in (8, 13):
                v = sub[sub["hour"] == h]["departures"]
                key(f"{a}_tph_{h:02d}_{dd}", int(v.iloc[0]) if len(v) else 0)

    # 3. Bus routes on a typical Monday
    k = bus_route_kpis(tt, mon_svc)
    k.to_csv(OUT / "bus_routes_monday.csv")
    chart_headway_bands(k, CHARTS / "bus_peak_frequency.png")
    key("bus_routes_monday", len(k))
    bands = k["frequency_band"].value_counts()
    for b, n in bands.items():
        key("band_" + b.lower().replace(" ", "_").replace("-", "_"), int(n))
    with_peak = k[k["am_peak_headway_min"].notna()]
    key("bus_routes_with_peak_headway", len(with_peak))
    key("bus_routes_15min_or_better", int((with_peak["am_peak_headway_min"] <= 15).sum()))
    key("bus_routes_over_20min", int((with_peak["am_peak_headway_min"] > 20).sum()))
    key("bus_median_peak_headway", round(float(with_peak["am_peak_headway_min"].median()), 1))
    grp = k.groupby("group").agg(routes=("trips", "size"), trips=("trips", "sum"),
                                 median_headway=("am_peak_headway_min", "median"),
                                 median_kmh=("median_kmh", "median"), vehicle_km=("vehicle_km", "sum")).round(1)
    grp.to_csv(OUT / "bus_route_groups_monday.csv")
    for g_, r in grp.iterrows():
        a = g_.split()[0].lower()
        key(f"group_{a}_routes", int(r["routes"]))
        key(f"group_{a}_headway", r["median_headway"])
    feeders = k[k["group"] == "Metro feeder (F)"]
    key("feeder_routes", len(feeders))
    key("feeder_over_20", int((feeders["am_peak_headway_min"] > 20).sum()))
    key("feeder_median_headway", round(float(feeders["am_peak_headway_min"].median()), 1))
    slow_f = feeders[feeders["am_peak_headway_min"] > 20]
    key("feeder_over_20_median_headway", round(float(slow_f["am_peak_headway_min"].median()), 1))
    key("feeder_over_20_trips", int(slow_f["trips"].sum()))
    top12 = k[k["frequency_band"] == "10 min or better"]
    key("frequent_routes_that_are_feeders", int((top12["group"] == "Metro feeder (F)").sum()))
    key("bus_median_speed", round(float(k["median_kmh"].median()), 1))

    # 4. Stops and corridors (Monday)
    freq = stop_frequency(st, stops, mon_svc)
    freq.round(1).to_csv(OUT / "bus_stop_frequency_monday.csv")
    active = freq[freq["day_departures"] > 0]
    key("bus_stops_active_monday", len(active))
    for thr in (4, 6, 12):
        key(f"bus_stops_ge{thr}_per_hour", int((active["am_departures_per_hour"] >= thr).sum()))
    key("bus_stops_lt2_per_hour", int((active["am_departures_per_hour"] < 2).sum()))
    links = corridor_links(st, stops, mon_svc)
    links.round(6).to_csv(OUT / "bus_links_monday.csv", index=False)
    key("links_inside_bus_stations_dropped", int(links["inside_bus_station"].sum()))
    links = links[~links["inside_bus_station"]]
    busy = links[links["buses_busiest_hour"] >= BUS_LANE_THRESHOLD]
    key("links_total", len(links))
    key("links_ge_threshold", len(busy))
    key("links_ge_threshold_km", round(busy["length_m"].sum() / 1000, 1))
    key("links_ge_20", int((links["buses_busiest_hour"] >= 20).sum()))
    top = links.head(15)[["from_name", "to_name", "busiest_hour", "buses_busiest_hour", "routes", "buses_per_day",
                          "length_m"]]
    top.to_csv(OUT / "busiest_bus_links_monday.csv", index=False)
    key("top_link", f"{top.iloc[0]['from_name']} to {top.iloc[0]['to_name']}")
    key("top_link_buses", int(top.iloc[0]["buses_busiest_hour"]))
    key("top_link_routes", int(top.iloc[0]["routes"]))
    key("top_link_hour", f"{int(top.iloc[0]['busiest_hour']):02d}:00")

    # 5. Rail station access
    bus_routes_at_stop = st[(st["mode"] == "Bus") & st["service_id"].isin(mon_svc)].merge(
        routes[["route_id", "route_short_name"]], on="route_id").groupby("stop_id")["route_short_name"].agg(set)
    acc = rail_station_access(stops, freq, bus_routes_at_stop)
    acc.to_csv(OUT / "rail_station_bus_access.csv", index=False)
    chart_station_access(acc, CHARTS / "station_bus_access.png")
    metro = acc[acc["mode"].str.contains("Metro")]
    key("metro_stations", len(metro))
    key("tram_stations", int(acc["mode"].str.contains("Tram").sum()))
    key("metro_stations_lt6_bph", int((metro["am_bus_departures_per_hour_400m"] < 6).sum()))
    key("metro_stations_no_bus_400m", int((metro["bus_stops_400m"] == 0).sum()))
    key("metro_stations_no_feeder", int((metro["feeder_routes_400m"] == 0).sum()))
    key("metro_station_median_bph", round(float(metro["am_bus_departures_per_hour_400m"].median()), 1))
    rail_pts = acc
    bus_stops = stops[stops["is_bus"]]
    dist = nearest_distance_m(bus_stops["lat"].values, bus_stops["lon"].values,
                              rail_pts["lat"].values, rail_pts["lon"].values)
    key("bus_stops_with_service", len(bus_stops))
    for m in CATCHMENT_M:
        key(f"bus_stops_within_{m}m_of_rail", int((dist <= m).sum()))
        key(f"bus_stops_within_{m}m_of_rail_pct", round(100 * (dist <= m).mean(), 1))

    # 6. Map of bus corridors
    chart_map(links, st, stops, acc, CHARTS / "bus_corridors_map.png")

    # 7. Data quality
    qsum, issues = quality(t, tt, stops, week)
    qsum.to_csv(OUT / "data_quality.csv", index=False)
    issues.to_csv(OUT / "feed_issues_to_fix.csv", index=False)
    key("feed_issues", len(issues))
    for c, n in issues["check"].value_counts().items():
        key("issue_" + "".join(ch if ch.isalnum() else "_" for ch in c.lower())[:40], int(n))

    pd.DataFrame([{"key": a, "value": v, "note": n} for a, (v, n) in KEY.items()]).to_csv(
        OUT / "key_numbers.csv", index=False)
    print(f"Wrote {len(KEY)} key numbers, tables and charts to {OUT}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else FEED)
