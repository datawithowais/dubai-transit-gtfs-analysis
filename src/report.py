"""Build output/report.html from the tables and key numbers written by src/analysis.py.

Usage:
    py -3 src/report.py

Every number in the findings is read from output/key_numbers.csv or the output tables,
so the text changes if the feed or the method changes.
"""
from __future__ import annotations

from datetime import date
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
SRC = ROOT / "src"
REPO = "dubai-transit-gtfs-analysis"


def load_keys() -> dict:
    k = pd.read_csv(OUT / "key_numbers.csv", dtype=str, keep_default_na=False)
    out = {}
    for name, v in zip(k["key"], k["value"]):
        try:
            f = float(v)
            out[name] = int(f) if f.is_integer() and "." not in v else f
        except ValueError:
            out[name] = v
    return out


def table(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, float):
                v = f"{v:,.1f}" if not v.is_integer() else f"{int(v):,}"
            elif isinstance(v, int):
                v = f"{v:,}"
            cells.append(f"<td>{escape(str(v))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="t"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def pct(a, b) -> str:
    return f"{100 * a / b:.0f}%"


def long_date(s: str) -> str:
    d = date.fromisoformat(s) if "-" in s else date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    return f"{d.day} {d.strftime('%B %Y')}"


def findings(k: dict) -> str:
    idle = k["bus_peak_in_service_mon"] - k["bus_midday_min_mon"]
    red_hw_peak = 60 / k["red_tph_08_mon"]
    sat_red_hw = 60 / k["red_max_tph_sat"]
    satwa_gap = round(3600 / k["top_link_buses"])
    net = pd.read_csv(OUT / "network_by_day.csv")
    bus_first_sun = net[(net["day"] == "Sunday") & (net["mode"] == "Bus")]["first_departure"].iloc[0]
    acc = pd.read_csv(OUT / "rail_station_bus_access.csv")
    metro = acc[acc["mode"].str.contains("Metro")].sort_values("am_bus_departures_per_hour_400m")
    thin = metro[metro["am_bus_departures_per_hour_400m"] < 6]
    thin_names = ", ".join(n.replace(" Metro Station", "") for n in thin["station"])
    links = pd.read_csv(OUT / "busiest_bus_links_monday.csv")
    hi = links[links["buses_busiest_hour"] >= 30]
    feeders_fast = k["frequent_routes_that_are_feeders"]
    q = pd.read_csv(OUT / "feed_issues_to_fix.csv")
    fast = q[q["check"].str.contains("plausible")]
    fast_routes = sorted(set(fast["detail"].str.extract(r"route (\S+),")[0].dropna()))
    same_xy = q[q["check"].str.contains("coordinates")]
    n_platform = int(same_xy["detail"].str.contains("Metro", case=False).sum())
    sp = q[q["check"].str.contains("spellings")]
    names = [n.replace(" Metro Station", "") for n in sp["id"]]
    spelling = (f"the {names[0]} interchange is listed under two different names" if len(names) == 1
                else f"{len(names)} rail stations are listed under more than one name")

    items = [
        ("The evening peak, not the morning, sets the size of the bus fleet.",
         f"On a weekday up to {k['bus_peak_in_service_mon']:,} buses are in service at once, at "
         f"{k['bus_peak_time_mon']}, against {k['bus_in_service_mon_0800']:,} at 08:00. Between 10:00 and 15:00 the "
         f"number falls to {k['bus_midday_min_mon']:,}, so about {idle:,} buses stand idle in the middle of the day. "
         f"The metro shows the same shape: the evening peak is higher than the morning one.",
         "plan maintenance, cleaning and driver breaks into the midday window. As the bus fleet moves to electric "
         "power, that window is also the natural time for daytime charging, so depot chargers can be sized for it. "
         "Measures that spread the evening peak would reduce the number of buses that have to be bought."),
        ("The metro is frequent; many of the buses that feed it are not.",
         f"In the weekday morning peak the Red Line runs {k['red_tph_08_mon']} trains an hour at {k['red_station'].replace(' Metro Station', '')}, "
         f"one about every {red_hw_peak:.1f} minutes. The {k['feeder_routes']} metro feeder bus routes have a median "
         f"peak headway of {k['feeder_median_headway']:g} minutes, and {k['feeder_over_20']} of them run less often than "
         f"every 20 minutes (median {k['feeder_over_20_median_headway']:g} minutes). A rider who arrives at random waits "
         f"on average half the headway, so about {k['feeder_over_20_median_headway'] / 2:g} minutes on those routes, "
         f"often in the heat. The best feeders show what is possible: {feeders_fast} of the {k['band_10_min_or_better']} "
         f"bus routes that run every 10 minutes or better are feeders.",
         f"review the {k['feeder_over_20']} low-frequency feeders against station tap-in and tap-out data. Where two "
         "feeders overlap, merging them gives one more frequent route for the same buses. Where a long headway must "
         "stay, run it at fixed, easy-to-remember times and give the stop at the station shade and cooling."),
        ("Weekend service is cut mainly on the metro and on Sunday mornings.",
         f"Friday keeps almost the full weekday timetable ({k['trips_bus_fri']:,} bus trips against "
         f"{k['trips_bus_mon']:,} on Monday) and the metro runs about an hour later at night. On Saturday the Red Line "
         f"drops to at most {k['red_max_tph_sat']} trains an hour (one every {sat_red_hw:.0f} minutes) all day, and "
         f"metro trips fall to {pct(k['trips_metro_sat'], k['trips_metro_mon'])} of Monday. On Sunday the metro opens at "
         f"{k['red_first_sun']} instead of {k['red_first_mon']} and the tram at {k['tram_first_sun']}, while the first "
         f"Sunday bus leaves at {bus_first_sun}. Sunday has {pct(k['trips_bus_sun'], k['trips_bus_mon'])} of Monday's bus trips "
         f"and {pct(k['trips_metro_sun'], k['trips_metro_mon'])} of its metro trips.",
         "check early Sunday demand in smart card data, especially on buses that run parallel to the metro before "
         "08:00 and at stations near airports, hospitals and large workplaces. If the early buses are busy, an "
         "earlier Sunday metro opening may be worth its cost."),
        ("Bus traffic is concentrated on a few streets.",
         f"Adding all routes together, {k['links_ge_threshold']} stop-to-stop links carry 30 or more buses in their "
         f"busiest hour in one direction, {k['links_ge_threshold_km']:g} km in total. The busiest, in Satwa, has "
         f"{k['top_link_buses']} buses from {k['top_link_routes']} routes at {k['top_link_hour']}, one about every "
         f"{satwa_gap} seconds. Most of the others are in Bur Dubai and Deira (Al Raffa, Rolla, Sharaf DG "
         f"and Naif) and in Al Nahda and Al Qusais. On these links a single slow junction or full stop delays "
         f"{hi['routes'].max()} routes at once.",
         "check bus lanes, signal priority and stop capacity on these links first. Where a stop is shared by more "
         "than ten routes, more boarding space or splitting routes between two stops will keep buses from queuing."),
        ("A few metro stations have very thin bus connections.",
         f"The median metro station has {k['metro_station_median_bph']:g} bus departures an hour within 400 m in the "
         f"morning peak. {k['metro_stations_lt6_bph']} stations have fewer than six: {thin_names}. Each is served by a "
         f"single bus route within that distance.",
         "compare these stations with their tap-in data and with planned development nearby. Extending or adding a "
         "feeder, and providing a short shaded walking route to the nearest stop, would make the metro reachable "
         "without a car or taxi."),
        ("The open feed needs a current, versioned release.",
         f"The most recent copy found that can be downloaded without registration is valid only until {long_date(str(k['feed_end']))}. "
         f"Its feed_info file has no start date, end date, version or contact. A few details need correcting: "
         f"{len(fast)} bus trips on routes {' and '.join(fast_routes)} are scheduled faster than is plausible (the route shape and "
         f"the timetable disagree), {k['issue_two_or_more_stops_share_exact_coordinate']} stops share exact coordinates "
         f"with another stop ({n_platform} of them are paired platforms at metro stations), {k['issue_calendar_entry_not_used_by_any_trip']} calendar entries are unused, and "
         f"{spelling}.",
         "publish the feed at a stable address with version and validity dates, and add these checks to the "
         "routine before each release. Journey-planner apps, researchers and consultants all depend on it."),
    ]
    html = ["<h2>Six things the timetable shows, and what to do about each</h2>"]
    for i, (head, body, action) in enumerate(items, 1):
        html.append(f"<p><strong>{i}. {head}</strong> {body}<br>\n<em>Action:</em> {action}</p>")
    html.append('<p class="note">All figures come from the published timetable for the week of '
                f"{long_date(k['week_start'])} to {long_date(k['week_end'])}, not from ridership or actual operations.</p>")
    return "\n\n".join(html)


def main():
    k = load_keys()
    net = pd.read_csv(OUT / "network_by_day.csv")
    net = net[net["day"].isin(["Monday", "Friday", "Saturday", "Sunday"])]
    net = net.assign(day=pd.Categorical(net["day"], ["Monday", "Friday", "Saturday", "Sunday"]),
                     mode=pd.Categorical(net["mode"], ["Metro", "Tram", "Bus", "Marine"])).sort_values(["mode", "day"])
    net_t = net[["mode", "day", "routes", "trips", "vehicle_hours", "vehicle_km", "first_departure", "last_arrival"]]
    net_t.columns = ["Mode", "Day", "Routes", "Trips", "Vehicle-hours", "Vehicle-km", "First departure", "Last arrival"]

    span = pd.read_csv(OUT / "rail_service_span.csv")
    span = span[span["day"].isin(["Monday", "Friday", "Saturday", "Sunday"])].copy()
    dep = pd.read_csv(OUT / "rail_departures_by_hour.csv")
    dep = dep[dep["direction_id"] == dep.groupby("line")["direction_id"].transform("min")]
    peak = dep.groupby(["line", "day"])["departures"].max().rename("Most trains an hour")
    span = span.join(peak, on=["line", "day"])
    span = span.assign(line=pd.Categorical(span["line"], ["Red Line", "Green Line", "Tram"]),
                       day=pd.Categorical(span["day"], ["Monday", "Friday", "Saturday", "Sunday"])).sort_values(
        ["line", "day"])
    span_t = span[["line", "day", "trips", "first_departure", "last_arrival", "Most trains an hour"]]
    span_t.columns = ["Line", "Day", "Trips", "First departure", "Last arrival", "Most trains an hour"]

    g = pd.read_csv(OUT / "bus_route_groups_monday.csv")
    g.columns = ["Route group", "Routes", "Trips (Monday)", "Median peak headway (min)", "Median speed (km/h)",
                 "Vehicle-km"]
    g["Vehicle-km"] = g["Vehicle-km"].round().astype(int)
    g = g.astype(object).where(g.notna(), "")

    links = pd.read_csv(OUT / "busiest_bus_links_monday.csv")
    links["busiest_hour"] = links["busiest_hour"].map(lambda h: f"{int(h):02d}:00")
    links = links[["from_name", "to_name", "buses_busiest_hour", "busiest_hour", "routes", "buses_per_day"]]
    links.columns = ["From stop", "To stop", "Buses in busiest hour", "Hour", "Routes", "Buses a day"]

    acc = pd.read_csv(OUT / "rail_station_bus_access.csv")
    acc = acc[acc["mode"].str.contains("Metro")].sort_values("am_bus_departures_per_hour_400m").head(10)
    acc = acc[["station", "bus_stops_400m", "bus_routes_400m", "feeder_routes_400m",
               "am_bus_departures_per_hour_400m", "nearest_bus_stop_m"]]
    acc.columns = ["Metro station", "Bus stops within 400 m", "Bus routes", "Of which feeders",
                   "Bus departures an hour, 07-09", "Nearest bus stop (m)"]

    q = pd.read_csv(OUT / "data_quality.csv")
    q.columns = ["Check", "Result"]

    log = {}
    lp = ROOT / "data" / "raw" / "download_log.txt"
    if lp.exists():
        log = dict(line.split("=", 1) for line in lp.read_text(encoding="utf-8").splitlines() if "=" in line)

    desc = (f"Dubai's open GTFS timetable, read for one week: the evening peak sets the bus fleet, "
            f"{k['feeder_over_20']} of {k['feeder_routes']} metro feeder routes run less often than every 20 minutes, "
            f"{k['links_ge_threshold']} street links carry 30 or more buses an hour, and four metro stations have thin "
            f"bus links. Analysis by Muhammad Owais.")

    tpl = (SRC / "report_template.html").read_text(encoding="utf-8")
    html = tpl.format(
        repo=REPO, description=escape(desc), feed_start=long_date(str(k["feed_start"])),
        feed_end=long_date(str(k["feed_end"])), week_start=long_date(k["week_start"]),
        week_end=long_date(k["week_end"]), routes_total=k["routes_total"], routes_metro=k["routes_metro"],
        routes_bus=k["routes_bus"], routes_marine=k["routes_marine"], trips_total=k["trips_total"],
        stops_total=k["stops_total"], network=table(net_t), rail_span=table(span_t), groups=table(g),
        links=table(links), access=table(acc), quality=table(q), links_total=k["links_total"],
        metro_stations=k["metro_stations"], tram_stations=k["tram_stations"],
        red_station=k["red_station"], green_station=k["green_station"], tram_station=k["tram_station"],
        downloaded=long_date(log.get("downloaded", date.today().isoformat())), generated=long_date(date.today().isoformat()),
    )
    html = html.replace("<!--FINDINGS-->", findings(k))
    (OUT / "report.html").write_text(html, encoding="utf-8")
    print(f"Wrote {OUT / 'report.html'}")


if __name__ == "__main__":
    main()
