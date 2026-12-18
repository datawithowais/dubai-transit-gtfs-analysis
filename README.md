# Dubai public transport: scheduled service analysis from open GTFS data

What Dubai's published timetable says about its metro, tram, bus and marine services: when the fleet is busiest, how frequent the service is, how the weekend differs, where buses crowd onto the same streets, and how well buses connect to metro stations. It uses only the open static GTFS feed of the Roads and Transport Authority (RTA), with no operator or ridership data.

**Read the report online:** https://datawithowais.github.io/dubai-transit-gtfs-analysis/output/report.html

The tables behind every figure are CSV files in [`output/`](output/). The list of feed details to correct is [`output/feed_issues_to_fix.csv`](output/feed_issues_to_fix.csv).

![Scheduled buses and metro trains running through the day](output/charts/vehicles_in_service.png)

## Findings and actions (feed valid 29 August to 31 December 2025, week of 8 to 14 September 2025)

- **The evening peak, not the morning, sets the size of the bus fleet.** Up to 944 buses are in service at once on a weekday, at 18:00, against 824 at 08:00. Between 10:00 and 15:00 the number falls to 595, so about 349 buses stand idle at midday. *Action:* plan maintenance and driver breaks into that window. As the fleet moves to electric buses, it is also the natural window for daytime charging.
- **The metro is frequent; many of the buses that feed it are not.** The Red Line runs 26 trains an hour in the morning peak, one about every 2.3 minutes. Of the 65 metro feeder bus routes, 28 run less often than every 20 minutes (median 30 minutes), so a rider who arrives at random waits about 15 minutes, often in the heat. *Action:* review those 28 routes against station tap data. Where feeders overlap, merging them gives fewer, more frequent routes; give shade and cooling to stops where long waits remain.
- **Weekend service is cut mainly on the metro and on Sunday mornings.** Friday keeps almost the full weekday timetable. On Saturday the Red Line runs at most 15 trains an hour and metro trips fall to 80% of Monday. On Sunday the metro opens at 08:00 instead of 05:00, while the first bus leaves at 04:00. *Action:* check early Sunday demand in smart card data; if early buses are busy, an earlier Sunday metro opening may be worth its cost.
- **Bus traffic is concentrated on a few streets.** 15 stop-to-stop links carry 30 or more buses in their busiest hour in one direction, 5.5 km in total. The busiest, in Satwa, has 53 buses from 15 routes at 07:00, one about every 68 seconds. Most of the others are in Bur Dubai, Deira, Al Nahda and Al Qusais. *Action:* check bus lanes, signal priority and stop capacity on these links first.
- **A few metro stations have very thin bus connections.** The median metro station has 31 bus departures an hour within 400 m in the morning peak. Dubai Healthcare City, Energy, National Paints and Jumeirah Golf Estates have fewer than six, each from a single route. *Action:* compare with station tap data and planned development; extend or add a feeder and a short shaded walking route.
- **The open feed needs a current, versioned release.** The most recent copy found that can be downloaded without registration ends on 31 December 2025 and its `feed_info.txt` has no dates, version or contact. Six bus trips on routes F06 and F37 are scheduled faster than is plausible, and the Union interchange appears under two names. *Action:* publish at a stable address with version and validity dates, and run these checks before each release.

![Bus links by buses per hour in the busiest hour](output/charts/bus_corridors_map.png)

## What the code measures

| Measure | How |
|---|---|
| Study week | The first full Monday-to-Sunday week starting at least seven days after the feed begins (8 to 14 September 2025). Monday to Thursday share one timetable in this feed |
| Vehicles in service | Trip start and end times at 5-minute steps; this is the minimum fleet on the road before spares |
| Metro and tram frequency | Trips calling at one station on each line's central section, counted per hour in one direction, once per trip |
| Bus peak headway | Median gap between departures from the first stop, 07:00 to 09:00, in the direction with more trips |
| Route groups | From the route number prefix: F feeder, X express, E intercity, N night, others city |
| Busy street links | Buses on each directed stop-to-stop link, all routes added together, in the link's busiest hour; movements inside bus stations left out |
| Bus access to stations | Bus stops, routes and peak departures within 400 m (straight line) of each metro and tram station |
| Data quality | Feed dates and `feed_info` fields, implausible trip speeds, stops sharing coordinates, unused calendar entries, inconsistent station names; every item listed by ID |

## Run it

```
pip install -r requirements.txt
python src/download.py
python src/analysis.py
python src/report.py
```

`download.py` saves the feed to `data/raw/dubai_rta_gtfs.zip` and writes a log with the download date and SHA-256 checksum. `analysis.py` writes the tables, charts and `output/key_numbers.csv`; `report.py` builds `output/report.html` from them, so every number in the text comes from the outputs. The full run takes about a minute on a laptop. On Windows, use `py -3` in place of `python`.

The feed is not stored in this repository.

## Data and licence

Data: Roads and Transport Authority (RTA), Dubai, static GTFS feed published on Dubai's open data platform ([Dubai Pulse](https://www.dubaipulse.gov.ae/)) under the [Dubai Open Data Licence](https://data.dubai/documents/20117/0/Open+Data+License+-+English+%284%29.pdf/b4116590-0abb-ee75-5d74-ca33eca79b64). The copy used here is the one archived by the [Mobility Database](https://mobilitydatabase.org/feeds/gtfs/mdb-3359) (feed mdb-3359, file `https://files.mobilitydatabase.org/mdb-3359/latest.zip`), which repackages the RTA file without changes. Downloaded 18 December 2026; service dates 29 August to 31 December 2025.

Code: MIT.

This is an independent analysis of the published timetable. It does not describe actual operations or ridership, and it is not endorsed by the RTA.

## Author

Muhammad Owais: data scientist for public transport and mobility, with eleven years in BRT and electric bus operations.
