#!/usr/bin/env python3
"""Cuts a GTFS feed into timetable tiles.

    python build/timetable.py feed.zip work/ [--from YYYYMMDD]

Trips of a route with the same stops form a pattern, in which no trip overtakes another (overtaking
trips go to a pattern of their own); trips with the same times are one, running on the days of all.
Each tile holds the piece of every pattern that lies in it: the calls at its own stops. Whoever loads
several tiles joins the pieces of a pattern again by its number.

Output: work/cell/<i>_<j>.t and work/rail/<i>_<j>.t (tilefile.py), in each:
  sid (number of the stop, the same in all tiles of a build), slat, slon (1e-6 degrees), sname (into
  names), sgid (id in the feed), sparent (number of its station, -1 = none)
  names; lshort, llong, lagency, ltype: lines
  pid (number of the pattern), ppos (position of the piece's first stop in it), plen (stops of the
  piece), ptot (stops of the pattern), ptrips (trips), pline
  pcn, pci, pcj: the other tiles in which the pattern has pieces (count; tile minus this tile)
  pst (stops, into sid), pfl (1 = no boarding, 2 = no alighting)
  per trip of a piece: tsv (into the services), thead (into names)
  tfirst (departure at the piece's first stop), and per piece as [trip][stop]: thop (time from
  departure to departure, without the first stop) and tdwell (departure - arrival), both as the
  difference to the trip before. Times count in meta "unit" seconds from the start of the service day.
  svc: bits of the days on which a service runs, svc_bytes each, day 0 first
and work/net.npz with stops, patterns and pieces for the other steps, work/meta.json.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid  # noqa: E402
import tilefile  # noqa: E402

MAX_DAYS = 63
RAIL_TYPES = {2, *range(100, 118)}
T0 = time.time()


def log(*x):
    print(*x, f" ({time.time() - T0:.0f}s)", flush=True)


def mix(x):
    """splitmix64 of an array of unsigned integers."""
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def seconds(col):
    """HH:MM:SS -> seconds, -1 where empty."""
    codes, uniq = pd.factorize(col)
    vals = np.array([int(h) * 3600 + int(m) * 60 + int(s) for h, m, s in (u.split(":") for u in uniq)] + [-1], dtype=np.int32)
    return vals[codes]


def read(zip_path, first_day):
    z = zipfile.ZipFile(zip_path)
    csv = lambda name, **k: pd.read_csv(z.open(name), dtype=str, keep_default_na=False, **k)  # noqa: E731
    stops = csv("stops.txt")
    stops["lat"], stops["lon"] = (pd.to_numeric(stops[c], errors="coerce").fillna(0.0) for c in ("stop_lat", "stop_lon"))
    trips = csv("trips.txt", usecols=["route_id", "service_id", "trip_id"]).drop_duplicates("trip_id")
    routes = csv("routes.txt").drop_duplicates("route_id").reset_index(drop=True)
    agency = csv("agency.txt").drop_duplicates("agency_id").set_index("agency_id").agency_name
    routes["agency"] = routes.agency_id.map(agency).fillna("") if "agency_id" in routes else ""

    # ---- days on which each service runs
    cal, exc = csv("calendar.txt"), csv("calendar_dates.txt")
    day = lambda s: dt.datetime.strptime(s, "%Y%m%d").date()  # noqa: E731
    day0 = day(first_day) if first_day else max(day(min([*cal.start_date, *exc.date])), dt.date.today() - dt.timedelta(2))
    last = day(max([*cal.end_date, *exc.date[exc.exception_type == "1"]]))
    ndays = min((last - day0).days + 1, MAX_DAYS)
    if ndays < 1:
        raise SystemExit(f"the feed ends on {last}")
    services = pd.Index(sorted(set(trips.service_id)))
    runs = np.zeros((len(services), ndays), dtype=bool)
    at = services.get_indexer(cal.service_id)
    a = np.array([(day(d) - day0).days for d in cal.start_date], dtype=int)
    b = np.array([(day(d) - day0).days for d in cal.end_date], dtype=int)
    week = cal[["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]].to_numpy() == "1"
    for d in range(ndays):
        on = (a <= d) & (d <= b) & week[:, (day0 + dt.timedelta(d)).weekday()] & (at >= 0)
        runs[at[on], d] = True
    at, d = services.get_indexer(exc.service_id), pd.to_datetime(exc.date, format="%Y%m%d")
    d = (d - pd.Timestamp(day0)).dt.days.to_numpy()
    ok = (at >= 0) & (d >= 0) & (d < ndays)
    runs[at[ok], d[ok]] = (exc.exception_type == "1").to_numpy()[ok]
    bits = (runs.astype(np.uint64) << np.arange(ndays, dtype=np.uint64)).sum(axis=1, dtype=np.uint64)
    log(f"{len(stops)} stops, {len(trips)} trips, {len(routes)} routes, days {day0} + {ndays}")

    # ---- calls
    ti, si = pd.Index(trips.trip_id), pd.Index(stops.stop_id)
    parts = []
    head = pd.read_csv(z.open("stop_times.txt"), nrows=0).columns
    use = [c for c in ("trip_id", "arrival_time", "departure_time", "stop_id", "stop_sequence", "pickup_type", "drop_off_type") if c in head]
    for ch in pd.read_csv(z.open("stop_times.txt"), usecols=use, dtype=str, keep_default_na=False, chunksize=4_000_000):
        arr, dep = seconds(ch.arrival_time.where(ch.arrival_time != "", None)), seconds(ch.departure_time.where(ch.departure_time != "", None))
        arr, dep = np.where(arr < 0, dep, arr), np.where(dep < 0, arr, dep)
        no = [(ch[c] == "1").to_numpy().astype(np.uint8) if c in ch else np.zeros(len(ch), np.uint8) for c in ("pickup_type", "drop_off_type")]
        c = (ti.get_indexer(ch.trip_id).astype(np.int32), si.get_indexer(ch.stop_id).astype(np.int32), arr, dep,
             pd.to_numeric(ch.stop_sequence).to_numpy().astype(np.int32), no[0] | no[1] << 1)
        ok = (c[0] >= 0) & (c[1] >= 0) & (arr >= 0)
        parts.append([x[ok] for x in c])
    trip, stop, arr, dep, seq, flag = (np.concatenate(x) for x in zip(*parts))
    del parts
    log(f"{len(trip)} calls")
    if not ((np.diff(trip) == 0) <= (np.diff(seq) > 0)).all() or len(np.flatnonzero(np.diff(trip))) + 1 != len(np.unique(trip)):
        o = np.lexsort((seq, trip))
        trip, stop, arr, dep, flag = (x[o] for x in (trip, stop, arr, dep, flag))
    return dict(stops=stops, routes=routes, day0=day0, ndays=ndays, stop=stop, arr=arr, dep=dep, flag=flag, trip=trip,
                route=pd.Index(routes.route_id).get_indexer(trips.route_id), bits=bits[services.get_indexer(trips.service_id)])


def patterns(f):
    """[(route, first call of a trip with the stops, number of stops, [first call of each trip], [day bits])]"""
    start = np.flatnonzero(np.diff(f["trip"], prepend=-1))
    n = np.diff(np.append(start, len(f["trip"])))
    route, bits = f["route"][f["trip"][start]], f["bits"][f["trip"][start]]
    pos = (np.arange(len(f["trip"])) - np.repeat(start, n)).astype(np.uint64)
    where = mix(f["stop"].astype(np.uint64) << np.uint64(20) | pos << np.uint64(2) | f["flag"].astype(np.uint64))
    same = np.add.reduceat(where, start) + mix(route.astype(np.uint64) + np.uint64(7) << np.uint64(32))
    when = mix((f["arr"].astype(np.uint64) << np.uint64(32) | f["dep"].astype(np.uint64)) ^ mix(pos))
    when = np.add.reduceat(when, start)
    ok = np.flatnonzero((n > 1) & (bits > 0) & (route >= 0))
    o = ok[np.lexsort((when[ok], same[ok]))]
    new = np.flatnonzero((np.diff(same[o], prepend=same[o][:1] + np.uint64(1)) != 0) | (np.diff(when[o], prepend=np.uint64(0)) != 0))
    if not len(new) or new[0] != 0:
        new = np.concatenate([[0], new])
    bits = np.bitwise_or.reduceat(bits[o], new)  # trips with the same times: one, on all their days
    o = o[new]
    log(f"{len(ok)} trips, {len(o)} with times of their own")
    dep0 = f["dep"][start[o]]
    q = np.lexsort((dep0, same[o]))
    o, bits = o[q], bits[q]
    cut = np.append(np.flatnonzero(np.diff(same[o], prepend=same[o][:1] + np.uint64(1))), len(o))
    out = []
    for x, y in zip(cut, cut[1:]):
        k = int(n[o[x]])
        first = start[o[x:y]]
        lanes = [np.arange(y - x)]
        if y - x > 1:
            rows = first[:, None] + np.arange(k)
            a, d = f["arr"][rows], f["dep"][rows]
            if not ((np.diff(a, axis=0) >= 0).all() and (np.diff(d, axis=0) >= 0).all()):
                lanes = []
                for t in range(y - x):
                    for lane in lanes:
                        if (a[lane[-1]] <= a[t]).all() and (d[lane[-1]] <= d[t]).all():
                            lane.append(t)
                            break
                    else:
                        lanes.append([t])
        out += [(int(route[o[x]]), int(first[0]), k, first[ln], bits[x:y][ln]) for ln in lanes]
    log(f"{len(out)} patterns")
    return out


class Table:
    """Numbers for values, in order of appearance."""

    def __init__(self):
        self.ix = {}

    def __call__(self, v):
        return self.ix.setdefault(v, len(self.ix))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("out")
    ap.add_argument("--from", dest="first_day", help="first day, YYYYMMDD (default: two days ago)")
    a = ap.parse_args()
    f = read(a.zip, a.first_day)
    stops, routes = f["stops"], f["routes"]
    rtype = pd.to_numeric(routes.route_type).to_numpy()
    is_rail = np.isin(rtype, list(RAIL_TYPES))
    pats = patterns(f)

    # ---- stops, numbered by cell so that neighbours have close numbers
    used = np.unique(np.concatenate([f["stop"][p[1]:p[1] + p[2]] for p in pats]))
    lat, lon = stops.lat.to_numpy()[used], stops.lon.to_numpy()[used]
    ci, cj = grid.tiles(lat, lon, grid.CELL)
    o = np.lexsort((lon, lat, cj, ci))
    used, lat, lon, ci, cj = used[o], lat[o], lon[o], ci[o], cj[o]
    number = np.full(len(stops), -1)
    number[used] = np.arange(len(used))
    ri, rj = grid.tiles(lat, lon, grid.RAIL)
    parent = pd.Index(stops.stop_id).get_indexer(stops.parent_station) if "parent_station" in stops else np.full(len(stops), -1)
    parent = np.unique(parent, return_inverse=True)[1] - (parent.min() < 0)
    gid, name = stops.stop_id.to_numpy(), stops.stop_name.to_numpy()

    # ---- pieces
    line_name = routes.route_short_name.where(routes.route_short_name != "", routes.route_long_name)
    pats.sort(key=lambda p: (not is_rail[p[0]], routes.agency[p[0]], line_name[p[0]], number[f["stop"][p[1]]], p[2], int(p[3][0])))
    tile_pieces = {"rail": defaultdict(list), "cell": defaultdict(list)}
    pat_tiles = []
    for pid, (r, c0, k, *_r) in enumerate(pats):
        st = number[f["stop"][c0:c0 + k]]
        layer, ti, tj = ("rail", ri[st], rj[st]) if is_rail[r] else ("cell", ci[st], cj[st])
        cuts = [0, *(np.flatnonzero((np.diff(ti) != 0) | (np.diff(tj) != 0)) + 1).tolist(), k]
        pat_tiles.append(sorted({(int(ti[x]), int(tj[x])) for x in cuts[:-1]}))
        for x, y in zip(cuts, cuts[1:]):
            tile_pieces[layer][int(ti[x]), int(tj[x])].append((pid, x, y))
    log(f"{len(used)} stops, {sum(len(v) for v in tile_pieces.values())} tiles")

    svc_bytes = (f["ndays"] + 7) // 8
    net = {k: [] for k in ("layer", "ti", "tj", "pid", "pos", "len")}
    total = defaultdict(int)
    digest = hashlib.sha256()
    for layer, tiles in tile_pieces.items():
        os.makedirs(os.path.join(a.out, layer), exist_ok=True)
        for (i, j), pieces in sorted(tiles.items()):
            names, svc, lines = Table(), Table(), Table()
            mine = np.unique(np.concatenate([number[f["stop"][pats[p][1] + x:pats[p][1] + y]] for p, x, y in pieces]))
            here = {int(s): n for n, s in enumerate(mine)}
            cols = defaultdict(list)
            sname = [names(name[used[s]]) for s in mine]
            for p, x, y in pieces:
                r, c0, k, first, bits = pats[p]
                st = number[f["stop"][c0 + x:c0 + y]].tolist()
                others = [t for t in pat_tiles[p] if t != (i, j)]
                rows = first[:, None] + np.arange(x, y)
                d, ar = f["dep"][rows].astype(np.int64), f["arr"][rows].astype(np.int64)
                hop, dwell = np.diff(d, axis=1), d - ar
                cols["pid"].append([p]), cols["ppos"].append([x]), cols["plen"].append([y - x]), cols["ptot"].append([k])
                cols["ptrips"].append([len(first)]), cols["pline"].append([lines(r)]), cols["pcn"].append([len(others)])
                cols["pci"].append([t[0] - i for t in others]), cols["pcj"].append([t[1] - j for t in others])
                cols["pst"].append([here[s] for s in st]), cols["pfl"].append(f["flag"][c0 + x:c0 + y])
                cols["tsv"].append([svc(int(b)) for b in bits])
                cols["thead"].append([names(name[s]) for s in f["stop"][first + k - 1]])
                cols["tfirst"].append(d[:, 0])
                cols["thop"].append(np.diff(hop, axis=0, prepend=0).ravel()), cols["tdwell"].append(np.diff(dwell, axis=0, prepend=0).ravel())
                for key, v in (("layer", layer == "rail"), ("ti", i), ("tj", j), ("pid", p), ("pos", x), ("len", y - x)):
                    net[key].append(int(v))
            c = {k: np.concatenate([np.asarray(q, dtype=np.int64) for q in v]) for k, v in cols.items()}
            unit = int(np.gcd.reduce(np.concatenate([c["tfirst"], c["thop"], c["tdwell"]]))) or 1
            days = np.array(list(svc.ix), dtype="<u8").view(np.uint8).reshape(-1, 8)[:, :svc_bytes]
            rs = list(lines.ix)
            kinds = dict(pid="d", pst="d", tsv="d", thead="d", tfirst="d", pline="d")
            blob = tilefile.pack({
                "sid": ("d", mine), "slat": ("d", np.round(lat[mine] * 1e6)), "slon": ("d", np.round(lon[mine] * 1e6)),
                "sname": ("d", sname), "sgid": ("s", gid[used[mine]]), "sparent": ("d", parent[used[mine]]), "names": ("s", list(names.ix)),
                "lshort": ("s", routes.route_short_name[rs]), "llong": ("s", routes.route_long_name[rs]),
                "lagency": ("s", routes.agency[rs]), "ltype": ("v", rtype[rs]),
                **{k: (kinds.get(k, "v"), v // unit if k in ("tfirst", "thop", "tdwell") else v) for k, v in c.items()},
                "svc": ("b", days.reshape(-1))}, unit=unit)
            total[layer] += len(blob)
            digest.update(blob)
            with open(os.path.join(a.out, layer, f"{i}_{j}.t"), "wb") as out:
                out.write(blob)
        log(f"{layer}: {len(tiles)} tiles, {total[layer] / 1e6:.1f} MB, largest "
            f"{max(os.path.getsize(os.path.join(a.out, layer, x)) for x in os.listdir(os.path.join(a.out, layer))) / 1e3:.0f} kB")

    pst = [number[f["stop"][p[1]:p[1] + p[2]]] for p in pats]
    rs = np.array([p[0] for p in pats])
    np.savez_compressed(os.path.join(a.out, "net.npz"), lat=lat, lon=lon, parent=parent[used], pat_off=np.cumsum([0, *map(len, pst)]),
                        pat_stops=np.concatenate(pst), pat_short=line_name.to_numpy(dtype=str)[rs], pat_type=rtype[rs],
                        pat_rail=is_rail[rs], **{"piece_" + k: np.array(v) for k, v in net.items()})
    json.dump({"version": digest.hexdigest()[:12], "day0": f["day0"].strftime("%Y%m%d"), "ndays": f["ndays"], "svc_bytes": svc_bytes},
              open(os.path.join(a.out, "meta.json"), "w"))
    log("done")


if __name__ == "__main__":
    main()
