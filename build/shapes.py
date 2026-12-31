#!/usr/bin/env python3
"""The way every vehicle takes between two stops, routed on OpenStreetMap (ODbL).

    python build/shapes.py block.osm.pbf work/ I J      buses, trams, metros of a block
    python build/shapes.py rail.osm.pbf work/ rail      all trains

The feed has no shapes, so without this a ride would be drawn as straight lines from stop to stop. In
the spirit of pfaedle (github.com/ad-freiburg/pfaedle), much simplified: trains, trams and metros go on
railway tracks; buses on the roads they may drive (one-way streets respected unless open to buses),
main roads slightly preferred. What runs on rails is routed as a whole trip, as switches allow it
(tracks.py). Where OpenStreetMap has the line itself (a type=route relation per
direction), the hop keeps to its streets: any other one costs OFF_LINE times as much. Otherwise each
bus stop may start or end its hop on any track or road within SNAP m; the shortest such way is kept unless
it is a detour (longer than DETOUR x the straight distance + SLACK m), and then the hop stays straight.

Output: work/cell/<i>_<j>.l and work/rail/<i>_<j>.l, in the order of the pieces and stops of the .t file:
  hop (per stop: number of the shape to the pattern's next stop + 1, 0 = none)
  hn, hlat, hlon: points of each shape (count; 1e-5 degrees)
  hlat6, hlon6: what to add to them for the exact place (1e-6 degrees, -5 to 4)
  hs, he: how many metres before and after its first and its last point a train surely reaches when it
  stands there, 0 = unknown. Known where the track has boards that say where trains stop (Ne 5)
  pk (stops, by position in `pst`, whose place is another one in this line's relation: where one gets
  on this bus), pla, plo (1e-5 degrees), pbay (number of the bay, 0 = none)
  klat, klon (1e-5 degrees): bus platforms in the tile
  col (names), pcol (per piece: colour of the line, "" = unknown)
"""
import heapq
import math
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid  # noqa: E402
import tilefile  # noqa: E402
import tracks  # noqa: E402
from streets import simplify  # noqa: E402

MARGIN = (0.12, 0.18)  # degrees of roads read around the block
R = 6371008.8
SIMPLIFY = 0.3  # m: as exact as the maps the lines are drawn on, also from close by
DETOUR, SLACK = 2.5, 800.0
SNAP = {"rail": 120.0, "road": 70.0}
SNAP_COST = 10.0  # each metre between stop and way counts this much: a bus stops on the street next to
                  # the stop even if the street behind the houses is the shorter way
MAX_CAND = 8
OFF_LINE = 6.0  # a street outside the line's own relation counts as this many times longer
STOP_NEAR = 200.0  # m between a timetable stop and the same stop in the relation (a big bus station has one point)
BAYS, AROUND = 4, 100.0  # more platforms than that within so many m: a bus station, where the bay of the
                         # relation is often not the one used (two roads crossing make four)
SAME = 12.0  # m: the timetable's place of a stop is that of a platform in OpenStreetMap
PAIR = 120.0  # m between a stop on the road and its platform in the relation
ON_LINE = {"rail": 120.0, "road": 25.0}  # m between a stop and the line's own streets
REACH = 260.0  # m along the track from a stop within which its boards are
UNIT = 70  # m: a "Kurzzug" is one unit, a "Vollzug" two, a "Langzug" three
SHORTEST = 40  # m: a train of which nothing is known, but for the lines of these names:
LENGTHS = [(re.compile(r"S\d"), UNIT), (re.compile(r"(ICE|IC|EC|ECE|EN|NJ|RJX?|TGV|THA|EST|FLX)\d*$"), 150)]
BESIDE = 25.0  # m from the middle of a track to its platform
STRAIGHT_ON = 0.9  # cosine: how a track goes on behind a switch
ROUTES = {"bus": "road", "trolleybus": "road", "train": "rail", "light_rail": "rail", "subway": "rail",
          "tram": "rail", "monorail": "rail", "funicular": "rail"}
CELL = 150.0

RAIL = {"rail", "light_rail", "subway", "tram", "narrow_gauge", "funicular", "monorail"}
# GTFS route types (basic and extended) that run on rails; buses get roads, others stay straight
RAIL_TYPES = {0, 1, 2, 5, 7, 12} | set(range(100, 118)) | set(range(400, 406)) | {900, 901, 902, 903, 906, 1400}
FAR = (34.0, -12.0, 72.0, 42.0)  # where trains from Germany may go, if the map has it
AIR_TYPES = {6, *range(1300, 1308)}  # cable cars: what is not a hanging railway goes straight indeed
RAIL_TYPES |= AIR_TYPES
WATER_TYPES = {4, *range(1000, 1022), 1200}
ROAD_TYPES = {3, 11} | set(range(200, 210)) | set(range(700, 717)) | {800}
SERVICE = {"yard": 3.0, "siding": 1.6, "spur": 2.5, "crossover": 1.05}  # what tracks aside count for
DRIVE = {
    "motorway": 1.0, "motorway_link": 1.0, "trunk": 1.0, "trunk_link": 1.0, "primary": 1.0,
    "primary_link": 1.0, "secondary": 1.0, "secondary_link": 1.0, "tertiary": 1.05, "tertiary_link": 1.05,
    "unclassified": 1.15, "residential": 1.2, "living_street": 1.5, "road": 1.2, "service": 1.6,
    "busway": 0.9, "bus_guideway": 0.9,
}
NO = {"no", "private", "agricultural", "forestry", "delivery", "destination"}
BUS_YES = {"yes", "designated", "permissive"}
LANDUSE_SERVICE_NO = {"parking_aisle", "driveway", "drive-through", "emergency_access"}


def net_of(kind):
    """Where to look for a way that was not found: a tram or train that has no track is a bus."""
    return "water" if kind in WATER_TYPES else "" if kind in AIR_TYPES else "road" if kind in ROAD_TYPES | RAIL_TYPES else ""


def classify(tags):
    """(network, cost factor, oneway) of a way; oneway: 0 both, 1 forward only, -1 backward only."""
    rw = tags.get("railway")
    if rw in RAIL:
        return "rail", 1.0, 0  # more in read_tracks()
    hw = tags.get("highway")
    bus = tags.get("bus") in BUS_YES or tags.get("psv") in BUS_YES
    if hw in DRIVE:
        if tags.get("service") in LANDUSE_SERVICE_NO and not bus:
            return None
        if (tags.get("access") in NO or tags.get("motor_vehicle") in NO or tags.get("vehicle") in NO) and not bus:
            return None
        f = DRIVE[hw]
    elif hw == "pedestrian" and bus:
        f = 1.3
    else:
        return None
    ow = tags.get("oneway")
    oneway = 0
    if ow in ("yes", "1", "true") or tags.get("junction") in ("roundabout", "circular") or (
            hw in ("motorway", "motorway_link") and ow != "no"):
        oneway = 1
    elif ow == "-1":
        oneway = -1
    if tags.get("oneway:bus") == "no" or tags.get("oneway:psv") == "no":
        oneway = 0
    return "road", f, oneway


def norm(ref):
    return "".join((ref or "").split()).upper()


def platform_no(tags):
    """The number of a bus bay ("Bstg. 4"), 0 if it has none."""
    for t in (tags.get("local_ref"), tags.get("ref"), tags.get("name")):
        m = re.fullmatch(r"(?:.*(?:Bstg|Bussteig|Steig|Bstg\.)\.?\s*)?(\d{1,3})", (t or "").strip())
        if m:
            return int(m.group(1))
    return 0


def train_length(caption):
    """Metres of the shortest train that stops at a board with this caption, 0 = it does not say."""
    c = (caption or "").lower()
    n = [int(x) for x in re.findall(r"(\d+)\s*m\b", c)]
    if n:
        return min(n)
    n = re.search(r"(\d+)[\d\s-]*rs\b", c)  # railcars of 25 m
    if n:
        return 25 * int(n[1])
    return next((k * UNIT for k, x in enumerate(("kurzzug", "vollzug", "langzug"), 1) if x in c), 0)


def shortest(line):
    """Metres that a train of this line has at least."""
    return next((m for name, m in LENGTHS if name.match(line)), SHORTEST)


def read_rail_platforms(pbf, kx, ky):
    """Points along the edges of all platforms, some metres apart."""
    import osmium
    import rings
    lines = [ring for _, parts in rings.read(pbf, {"railway": {"platform"}})[0] for ring in parts[:1]]
    for o in osmium.FileProcessor(pbf).with_locations().with_filter(osmium.filter.KeyFilter("railway")):
        if o.is_way() and o.tags.get("railway") in ("platform", "platform_edge"):
            lines.append([(n.ref, n.location.lat, n.location.lon) for n in o.nodes if n.location.valid()])
    out = []
    for line in lines:
        q = [(x * kx, y * ky) for _, y, x in line]
        for a, b in zip(q, q[1:]):
            n = max(1, int(math.dist(a, b) // 5))
            out += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
    return out


def read_tracks(pbf):
    """(way -> (kind, what it counts for, 1/-1: the direction it is meant for or 0, whether it may be one of a pair),
    node -> "switch", "slip" or "cross")."""
    import osmium
    info, marks = {}, {}
    fp = osmium.FileProcessor(pbf, osmium.osm.NODE | osmium.osm.WAY).with_filter(osmium.filter.KeyFilter("railway"))
    for o in fp:
        t, kind = o.tags, o.tags.get("railway")
        if o.is_node():
            if kind == "switch":
                marks[o.id] = "slip" if "slip" in t.get("railway:switch", "") else "switch"
            elif kind in ("railway_crossing", "tram_crossing"):
                marks[o.id] = "slip" if "slip" in t.get("railway:switch", "") else "cross"
        elif kind in RAIL:
            service, usage = t.get("service"), t.get("usage")
            f = SERVICE.get(service, 1.0) * (2.5 if usage in ("industrial", "military", "freight") else 1.0)
            way = {"forward": 1, "backward": -1}.get(t.get("railway:preferred_direction"), 0)
            if t.get("oneway") == "yes" and kind in ("tram", "light_rail"):
                way = 1
            info[o.id] = kind, f, way, not service and usage != "industrial"
    return info, marks


def read_boards(pbf):
    """node -> [(whether it is for trains along the way, metres of the train)]: boards that say where the
    front of a train stops."""
    import osmium
    out = defaultdict(list)
    for o in osmium.FileProcessor(pbf, osmium.osm.NODE).with_filter(osmium.filter.KeyFilter("railway:signal:stop")):
        t = o.tags
        way = t.get("railway:signal:direction")
        if t.get("railway:signal:stop:deactivated") != "yes" and way in ("forward", "backward"):
            out[o.id].append((way == "forward", train_length(t.get("railway:signal:stop:caption"))))
    return out


def colour(c):
    c = (c or "").lstrip("#").upper()
    return c if re.fullmatch("[0-9A-F]{6}", c) else "".join(x * 2 for x in c) if re.fullmatch("[0-9A-F]{3}", c) else ""


def read_lines(pbf, kx, ky):
    """(net, line) -> [(set of way ids, its stops in order, colour, box of the stops)] from the route relations.
    A stop: (points (x, y) to know it by, where one gets on: (x, y, bay number) or None)."""
    import osmium
    rels, need = [], {"n": set(), "w": set()}
    for o in osmium.FileProcessor(pbf, osmium.osm.RELATION):
        net = ROUTES.get(o.tags.get("route"))
        if o.tags.get("type") != "route" or not net or not o.tags.get("ref"):
            continue
        ways = {m.ref for m in o.members if m.type == "w" and not m.role.startswith("platform")}
        # a stop may be there as a point on the road, as a platform or (usually) as both, one after the other
        halts = [(m.type, m.ref, m.role.startswith("platform")) for m in o.members
                 if (m.type == "n" and m.role.startswith("stop")) or (m.type in "nw" and m.role.startswith("platform"))]
        if ways and len(halts) > 1:
            for t, ref, _ in halts:
                need[t].add(ref)
            rels += [(net, norm(ref), ways, halts, colour(o.tags.get("colour"))) for ref in o.tags.get("ref").split(";")]
    at = {}
    for o in osmium.FileProcessor(pbf, osmium.osm.NODE).with_filter(osmium.filter.IdFilter(need["n"])):
        at["n", o.id] = (o.location.lon * kx, o.location.lat * ky, platform_no(o.tags))
    fp = osmium.FileProcessor(pbf).with_locations().with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
    for o in fp.with_filter(osmium.filter.IdFilter(need["w"])):
        pts = [(n.location.lon * kx, n.location.lat * ky) for n in o.nodes if n.location.valid()]
        if pts:
            at["w", o.id] = (*(sum(p[k] for p in pts) / len(pts) for k in (0, 1)), platform_no(o.tags))
    lines = defaultdict(list)
    for net, ref, ways, halts, col in rels:
        stops = []
        for t, i, platform in halts:
            p = at.get((t, i))
            if not p:
                continue
            last = stops[-1] if stops else None
            if platform and last and not last[1] and math.dist(p[:2], last[0][0]) <= PAIR:
                stops[-1] = (last[0] + [p[:2]], p)
            else:
                stops.append(([p[:2]], p if platform else None))
        if stops:
            xy = [p for pts, _ in stops for p in pts]
            box = tuple(f(p[k] for p in xy) for f in (min, max) for k in (0, 1))
            lines[net, ref].append((ways, stops, col, box))
    return lines


def read_platforms(pbf, bbox):
    """(lat, lon) of all bus platforms, whether a line's relation has them or not."""
    import osmium
    s, w, n, e = bbox
    out = []
    fp = osmium.FileProcessor(pbf).with_locations().with_filter(osmium.filter.KeyFilter("public_transport", "highway"))
    for o in fp:
        t = o.tags
        if not (t.get("highway") == "bus_stop" or (t.get("bus") == "yes" or t.get("highway") == "platform")
                and "platform" in (t.get("public_transport"), t.get("highway"))):
            continue
        if t.get("public_transport") == "stop_position" or o.is_relation():
            continue
        pts = [(o.location.lat, o.location.lon)] if o.is_node() else [
            (p.location.lat, p.location.lon) for p in o.nodes if p.location.valid()]
        if pts and s <= pts[0][0] <= n and w <= pts[0][1] <= e:
            out.append(tuple(sum(p[k] for p in pts) / len(pts) for k in (0, 1)))
    return out


def on_line(rels, a, b):
    """The relation of a line that calls at a and then at b: (ways, its stop near a, its stop near b, colour)."""
    best = (math.inf, None)
    for ways, stops, col, (x1, y1, x2, y2) in rels:
        if not all(x1 - STOP_NEAR <= p[0] <= x2 + STOP_NEAR and y1 - STOP_NEAR <= p[1] <= y2 + STOP_NEAR for p in (a, b)):
            continue
        da, db = ([min(math.dist(q, p) for q in pts) for pts, _ in stops] for p in (a, b))
        for i, d in enumerate(da):
            if d > STOP_NEAR:
                continue
            for j in range(i + 1, len(stops)):
                c = d + db[j] + 60 * (j - i - 1)
                if db[j] <= STOP_NEAR and c < best[0]:
                    best = (c, (ways, stops[i], stops[j], col))
    return best[1]


def read_ways(pbf, bbox):
    import osmium
    s, w, n, e = bbox
    out = {"rail": [], "road": []}
    fp = osmium.FileProcessor(pbf).with_locations().with_filter(osmium.filter.KeyFilter("highway", "railway"))
    for o in fp:
        if not o.is_way():
            continue
        c = classify({t.k: t.v for t in o.tags})
        if not c:
            continue
        pts = [(nd.ref, nd.location.lat, nd.location.lon) for nd in o.nodes if nd.location.valid()]
        if len(pts) < 2 or not any(s <= p[1] <= n and w <= p[2] <= e for p in pts):
            continue
        out[c[0]].append((c[1], c[2], pts, o.id))
    return out


class _LineCost:
    """Cost factors of the edges for one line: its own streets are all alike."""

    def __init__(self, net, line):
        self.net, self.line = net, line

    def __getitem__(self, ei):
        return 1.0 if self.net.way[ei] in self.line else OFF_LINE * self.net.ecost[ei]


def drawn(pts):
    """The points (lat, lon) of a way as they are written: 1e-6 degrees."""
    return tuple((round(a * 1e6), round(b * 1e6)) for a, b in simplify(pts, SIMPLIFY))


def points(ways):
    """The arrays with the points of some ways."""
    out = {}
    for k, name in enumerate(("hlat", "hlon")):
        out[name] = [(q[k] + 5) // 10 for way in ways for q in way]
        out[name + "6"] = [(q[k] + 5) % 10 - 5 for way in ways for q in way]
    return out


class Net:
    """Junction graph of one network; edges keep their full shape in local metres."""

    def __init__(self, ways, kx, ky, boards=None):
        self.kx, self.ky = kx, ky
        self.boards = defaultdict(list)  # edge -> [(arc position, along the edge, metres of the train)]
        self.platforms = None  # tree of points
        use = defaultdict(int)
        for _, _, pts, _ in ways:
            for i, (ref, _, _) in enumerate(pts):
                use[ref] += 2 if i in (0, len(pts) - 1) else 1
        node_of = {}
        self.nx, self.ny, self.ref = [], [], []

        def node(ref, lat, lon):
            if ref not in node_of:
                node_of[ref] = len(self.nx)
                self.nx.append(lon * kx)
                self.ny.append(lat * ky)
                self.ref.append(ref)
            return node_of[ref]

        self.ea, self.eb, self.elen, self.ecost, self.edir = [], [], [], [], []
        self.way = []
        self.gx, self.gy = [], []  # per edge: lists of x, y (a -> b)
        for f, ow, pts, way in ways:
            start = 0
            for i in range(1, len(pts)):
                if use[pts[i][0]] >= 2 or i == len(pts) - 1:
                    seg = pts[start:i + 1]
                    xs = [p[2] * kx for p in seg]
                    ys = [p[1] * ky for p in seg]
                    L = sum(math.hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k]) for k in range(len(seg) - 1))
                    if L > 0:
                        if boards:
                            acc = 0.0
                            for k, q in enumerate(seg):
                                if k:
                                    acc += math.hypot(xs[k] - xs[k - 1], ys[k] - ys[k - 1])
                                for fwd, m in boards.get(q[0], ()):
                                    self.boards[len(self.ea)].append((acc, fwd, m))
                        self.ea.append(node(*seg[0]))
                        self.eb.append(node(*seg[-1]))
                        self.elen.append(L)
                        self.ecost.append(f)
                        self.edir.append(ow)
                        self.way.append(way)
                        self.gx.append(xs)
                        self.gy.append(ys)
                    start = i
        self.adj = [[] for _ in self.nx]  # (edge, forward)
        self.at = [[] for _ in self.nx]  # edges, whatever their direction
        for ei, (a, b, d) in enumerate(zip(self.ea, self.eb, self.edir)):
            self.at[a].append(ei)
            if b != a:
                self.at[b].append(ei)
            if d >= 0:
                self.adj[a].append((ei, True))
            if d <= 0:
                self.adj[b].append((ei, False))
        self.grid = None

    def index(self, points, radius):
        """Grid of the segments near the given points only (keeps memory small)."""
        want = set()
        r = int(math.ceil(radius / CELL))
        for x, y in points:
            cx, cy = int(x // CELL), int(y // CELL)
            for i in range(cx - r, cx + r + 1):
                for j in range(cy - r, cy + r + 1):
                    want.add((i, j))
        grid = defaultdict(list)
        for ei, (xs, ys) in enumerate(zip(self.gx, self.gy)):
            for k in range(len(xs) - 1):
                c1, c2 = int(min(xs[k], xs[k + 1]) // CELL), int(max(xs[k], xs[k + 1]) // CELL)
                r1, r2 = int(min(ys[k], ys[k + 1]) // CELL), int(max(ys[k], ys[k + 1]) // CELL)
                for i in range(c1, c2 + 1):
                    for j in range(r1, r2 + 1):
                        if (i, j) in want:
                            grid[(i, j)].append((ei, k))
        self.grid = grid

    def snap(self, x, y, radius, line=None, most=MAX_CAND):
        """Up to `most` (edge, arc position, distance), nearest first, one per edge (of the line)."""
        best = {}
        r = int(math.ceil(radius / CELL))
        cx, cy = int(x // CELL), int(y // CELL)
        for i in range(cx - r, cx + r + 1):
            for j in range(cy - r, cy + r + 1):
                for ei, k in self.grid.get((i, j), ()):
                    if line is not None and self.way[ei] not in line:
                        continue
                    xs, ys = self.gx[ei], self.gy[ei]
                    ax, ay, bx, by = xs[k], ys[k], xs[k + 1], ys[k + 1]
                    dx, dy = bx - ax, by - ay
                    L2 = dx * dx + dy * dy
                    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
                    d = math.hypot(x - ax - t * dx, y - ay - t * dy)
                    if d <= radius and (ei not in best or d < best[ei][1]):
                        s = sum(math.hypot(xs[q + 1] - xs[q], ys[q + 1] - ys[q]) for q in range(k)) + t * math.sqrt(L2)
                        best[ei] = (s, d)
        c = sorted(((ei, s, d) for ei, (s, d) in best.items()), key=lambda v: v[2])
        return c[:most]

    def sub(self, ei, s1, s2):
        """Shape of edge ei between arc positions s1 and s2 (reversed if s2 < s1)."""
        xs, ys = self.gx[ei], self.gy[ei]
        lo, hi = min(s1, s2), max(s1, s2)

        def at(s):
            acc = 0.0
            for k in range(len(xs) - 1):
                L = math.hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k])
                if acc + L >= s or k == len(xs) - 2:
                    t = 0.0 if L == 0 else max(0.0, min(1.0, (s - acc) / L))
                    return (xs[k] + t * (xs[k + 1] - xs[k]), ys[k] + t * (ys[k + 1] - ys[k])), k
                acc += L
            return (xs[-1], ys[-1]), len(xs) - 2

        (p1, k1), (p2, k2) = at(lo), at(hi)
        pts = [p1] + [(xs[k], ys[k]) for k in range(k1 + 1, k2 + 1)] + [p2]
        return pts if s2 >= s1 else pts[::-1]

    def track(self, ei, s, fwd, reach):
        """The track on from arc position s of an edge, for so many metres, straight on at switches:
        [(edge, along it, metres to where it is entered, arc position there)]."""
        out, gone = [(ei, fwd, 0.0, s)], (self.elen[ei] - s if fwd else s)
        while gone < reach and len(out) < 50:
            v = self.eb[ei] if fwd else self.ea[ei]
            xs, ys = self.gx[ei], self.gy[ei]
            a, b = ((-2, -1) if fwd else (1, 0))
            hx, hy = xs[b] - xs[a], ys[b] - ys[a]
            best = (STRAIGHT_ON, None)
            for ej in self.at[v]:
                for on in (True, False):
                    if ej == ei or (self.ea[ej] if on else self.eb[ej]) != v:
                        continue
                    a, b = (0, 1) if on else (-1, -2)
                    dx, dy = self.gx[ej][b] - self.gx[ej][a], self.gy[ej][b] - self.gy[ej][a]
                    n = math.hypot(hx, hy) * math.hypot(dx, dy)
                    c = (hx * dx + hy * dy) / n if n else 0
                    if c > best[0]:
                        best = (c, (ej, on))
            if not best[1]:
                break
            ei, fwd = best[1]
            out.append((ei, fwd, gone, 0.0 if fwd else self.elen[ei]))
            gone += self.elen[ei]
        return out

    def stands(self, ei, s, fwd, least):
        """Where trains stand that stop at arc position s of an edge and go along it (or against): metres
        ahead (back: < 0) to the rear and the front of what every one of them covers. None if unknown.
        least: metres of the shortest one."""
        trains = []
        for ahead in (True, False):
            for ej, on, gone, at in self.track(ei, s, fwd == ahead, REACH):
                for pos, along, m in self.boards.get(ej, ()):
                    d = gone + ((pos - at) if on else (at - pos))
                    if 0 <= d <= REACH and along == (on == ahead):
                        trains.append((m, d if ahead else -d))
        if not trains:
            return None
        # a board that does not say for which trains it is, is for all that have none of their own
        rest = max(least, *(m for m, _ in trains))
        trains = [(m or rest, d - (m or rest), d) for m, d in trains]
        rear, front = max(t[1] for t in trains), min(t[2] for t in trains)
        # boards for trains that share no part of the platform: the shortest gets on nowhere else
        return (rear, front) if front - rear >= SHORTEST / 2 else min(trains)[1:]

    def halt(self, pts, ei, s, fwd, start, least):
        """Moves one end of a way (points, its edge and arc position there, along the edge) to the middle of
        the trains that stop there: (points, half their length)."""
        t = self.stands(ei, s, fwd, least)
        if not t:
            return pts, 0
        moved, half = self.move(pts, ei, s, fwd, start, t)
        # without a platform it is of no use to know, or these are boards of something else
        if not self.platforms or self.platforms.query(moved[0 if start else -1])[0] > BESIDE:
            return pts, 0
        return moved, half

    def move(self, pts, ei, s, fwd, start, t):
        half, d = (t[1] - t[0]) / 2, (t[0] + t[1]) / 2
        out = pts if start else pts[::-1]
        more = -d if start else d  # metres to add at this end
        if more > 0:
            left, add = more, []
            for ej, on, _, at in self.track(ei, s, fwd != start, more):
                n = min(left, self.elen[ej] - at if on else at)
                add += self.sub(ej, at, at + n if on else at - n)
                left -= n
                if left <= 0:
                    break
            return ((add[::-1] + pts) if start else pts + add), round(half)
        left = -more
        if left > sum(map(math.dist, out, out[1:])) / 2:
            return pts, 0  # as near as that, the stops are not what they seem
        k = 0
        while (n := math.dist(out[k], out[k + 1])) < left:
            left -= n
            k += 1
        f = left / n if n else 0
        cut = [tuple(out[k][x] + f * (out[k + 1][x] - out[k][x]) for x in (0, 1)), *out[k + 1:]]
        return (cut if start else cut[::-1]), round(half)

    def route(self, a, b, line=None, least=SHORTEST):
        """Shortest way from near point a to near point b, as (cost, [(x, y)], half the length of the train
        at its start, at its end; 0 if unknown), or None.
        `line`: ids of the ways the line runs on; others are used only to bridge gaps. least: metres of
        the shortest train of the line."""
        cost = self.ecost if line is None else _LineCost(self, line)
        ra = self.snap(a[0], a[1], self.radius, line)
        rb = self.snap(b[0], b[1], self.radius, line)
        if not ra or not rb:
            return None
        crow = math.hypot(b[0] - a[0], b[1] - a[1])
        limit = DETOUR * crow + SLACK
        best = (math.inf, None)
        # both ends on one edge, in a direction it may be driven
        for ei, s1, d1 in ra:
            for ej, s2, d2 in rb:
                if ei == ej and (self.edir[ei] == 0 or (s2 >= s1) == (self.edir[ei] > 0)):
                    c = abs(s2 - s1) * cost[ei] + SNAP_COST * (d1 + d2)
                    if c < best[0]:
                        best = (c, ("same", ei, s1, s2))
        # targets: reaching node v ends the trip with extra cost
        goal = defaultdict(list)
        for ej, s2, d2 in rb:
            L, f, d = self.elen[ej], cost[ej], self.edir[ej]
            if d >= 0:
                goal[self.ea[ej]].append((s2 * f + SNAP_COST * d2, ej, s2, True))
            if d <= 0:
                goal[self.eb[ej]].append(((L - s2) * f + SNAP_COST * d2, ej, s2, False))
        nx, ny = self.nx, self.ny
        h = lambda v: max(0.0, math.hypot(nx[v] - b[0], ny[v] - b[1]) - self.radius)  # noqa: E731
        g, prev, heap = {}, {}, []
        for ei, s1, d1 in ra:
            L, f, d = self.elen[ei], cost[ei], self.edir[ei]
            for v, c, fwd in ((self.eb[ei], (L - s1) * f, True), (self.ea[ei], s1 * f, False)):
                if (d >= 0 if fwd else d <= 0):
                    c += SNAP_COST * d1
                    if c < g.get(v, math.inf):
                        g[v] = c
                        prev[v] = ("start", ei, s1, fwd)
                        heapq.heappush(heap, (c + h(v), c, v))
        done = set()
        while heap:
            fsc, c, v = heapq.heappop(heap)
            if fsc >= best[0] or fsc > limit * (1.7 if line is None else OFF_LINE):
                break
            if v in done:
                continue
            done.add(v)
            for extra, ej, s2, fwd in goal.get(v, ()):
                if c + extra < best[0]:
                    best = (c + extra, ("end", v, ej, s2, fwd))
            for ei, fwd in self.adj[v]:
                w = self.eb[ei] if fwd else self.ea[ei]
                c2 = c + self.elen[ei] * cost[ei]
                if c2 < g.get(w, math.inf):
                    g[w] = c2
                    prev[w] = ("edge", ei, fwd, v)
                    heapq.heappush(heap, (c2 + h(w), c2, w))
        if best[1] is None:
            return None
        how = best[1]
        if how[0] == "same":
            _, ei, s1, s2 = how
            pts = self.sub(ei, s1, s2)
            ends = (ei, s1, s2 >= s1), (ei, s2, s2 >= s1)
        else:
            _, v, ej, s2, fwd_end = how
            tail = self.sub(ej, 0.0 if fwd_end else self.elen[ej], s2)
            body = []
            while True:
                p = prev[v]
                if p[0] == "start":
                    _, ei, s1, fwd = p
                    body = self.sub(ei, s1, self.elen[ei] if fwd else 0.0) + body
                    ends = (ei, s1, fwd), (ej, s2, fwd_end)
                    break
                _, ei, fwd, u = p
                xs, ys = self.gx[ei], self.gy[ei]
                seg = list(zip(xs, ys)) if fwd else list(zip(xs[::-1], ys[::-1]))
                body = seg[1:] + body
                v = u
            pts = body + tail[1:]
        L = sum(math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1))
        if L > limit:
            return None
        if not self.boards:
            return best[0], pts, 0, 0
        pts, before = self.halt(pts, *ends[0], True, least)
        pts, after = self.halt(pts, *ends[1], False, least)
        return best[0], pts, before, after


def route_rails(g, info, marks, lines, found, net, patterns, at, inside, short, ptype, shortest, kx, ky, log):
    """pattern -> per hop (points (1e-6 degrees), half the train at its start, at its end) or None."""
    from multiprocessing import get_context
    if not patterns:
        return {}
    way = tracks.Tracks(g, info, marks)
    log(f"{len(g.ea)} pieces of track, side known by the map for {way.sided[1]}, by the track next to it for {way.sided[0]}")
    off, pst, parent = net["pat_off"].tolist(), net["pat_stops"].tolist(), net["parent"].tolist()
    # where the stops of a station have places of their own, they are those of the platforms
    spots = defaultdict(set)
    for s in {s for p in patterns for s in pst[off[p]:off[p + 1]]}:
        spots[parent[s]].add(at(s))
    sure = lambda s: parent[s] >= 0 and len(spots[parent[s]]) > 1  # noqa: E731
    alike = defaultdict(list)  # the same stops by the same line
    for p in patterns:
        alike[short[p], tracks.class_of(ptype[p]), tuple(pst[off[p]:off[p + 1]])].append(p)
    groups = defaultdict(list)  # of the same line in one process: they share most hops
    for key in alike:
        groups[key[:2]].append(key)
    parts = [ks[i:i + 60] for ks in groups.values() for i in range(0, len(ks), 60)]
    parts.sort(key=len, reverse=True)
    _job.update(g=g, way=way, lines=lines, found=found, alike=alike, at=at, inside=inside, sure=sure, shortest=shortest, kx=kx, ky=ky)
    out = {}
    with get_context("fork").Pool(os.cpu_count()) as pool:
        for n, part in enumerate(pool.imap_unordered(_rail_part, parts)):
            for key, hops in part:
                for p in alike[key]:
                    out[p] = hops
            if n % 200 == 199:
                log(f"  {n + 1} of {len(parts)} parts of the trips on rails")
    return out


_job = {}


def _rail_part(keys):
    g, way, at, kx, ky = (_job[x] for x in ("g", "way", "at", "kx", "ky"))
    flags, done, out = {}, {}, []
    none = np.zeros(len(g.ea) + 1, np.uint8)

    def flag(name, ways):
        if name not in flags:
            f = none.copy()
            es = [e for w in ways for e in way.no.get(w, ())]
            f[es] = 1
            f[-1] = len(es) > 0
            flags[name] = f
        return name, flags[name]

    for key in keys:
        line, cls, stops = key
        p = _job["alike"][key][0]
        rels = _job["lines"].get(("rail", line), [])
        hop = [_job["found"](p, k) for k in range(len(stops) - 1)] if rels else [None] * (len(stops) - 1)
        named = defaultdict(int)  # the relation most hops are along
        for r in hop:
            if r:
                named[id(r[0])] += 1
        most = max(named, key=named.get) if named else None
        use = []
        for k, r in enumerate(hop):
            if r and id(r[0]) != most:
                r = on_line([x for x in rels if id(x[0]) == most], at(stops[k]), at(stops[k + 1])) or r
            if r:
                use.append(flag(id(r[0]), r[0]))
            elif rels:  # none calls at both, but the tracks of the line may lead there
                every = flag("all", set().union(*(x[0] for x in rels)))
                near = all(any(every[1][e] for e, _, _ in way.around(s, *at(s), cls, _job["sure"](s))) for s in stops[k:k + 2])
                use.append(every if near else ("", none))
            else:
                use.append(("", none))
        hops, k = [None] * (len(stops) - 1), 0
        while k < len(stops):
            end = k
            while end < len(stops) and _job["inside"](stops[end]):
                end += 1
            if end - k > 1:
                part = [(s, *at(s), _job["sure"](s)) for s in stops[k:end]]
                hops[k:end - 1] = tracks.chain(way, part, [((line, n), f) for n, f in use[k:end - 1]], cls)
            k = max(end, k + 1)
        least = _job["shortest"](line)
        shapes = []
        for x in hops:
            if x is None:
                shapes.append(None)
                continue
            if id(x) not in done:
                pts, start, stop = x
                half = [0, 0]
                if g.boards:
                    pts, half[0] = g.halt(pts, *start, True, least)
                    pts, half[1] = g.halt(pts, *stop, False, least)
                q = drawn([(y / ky, x / kx) for x, y in pts])
                done[id(x)] = (q, *half) if len(q) > 1 else None
            shapes.append(done[id(x)])
        out.append((key, shapes))
    way.costs.clear()  # of this line only
    way.ways.clear()
    return out


def main():
    import rest
    from scipy.spatial import cKDTree
    pbf, work = sys.argv[1:3]
    t0 = time.time()
    log = lambda *x: print(*x, f" ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731
    net = dict(np.load(os.path.join(work, "net.npz")))
    slat, slon, off, pst = net["lat"].tolist(), net["lon"].tolist(), net["pat_off"].tolist(), net["pat_stops"].tolist()
    short, ptype = [norm(x) for x in net["pat_short"].tolist()], net["pat_type"].tolist()
    trains = sys.argv[3] == "rail"
    if trains:
        box = FAR if len(sys.argv) > 4 else grid.AREA
        mine = np.flatnonzero(net["piece_layer"] == 1)
    else:
        bi, bj = int(sys.argv[3]), int(sys.argv[4])
        s, w = bi * grid.BLOCK[0], bj * grid.BLOCK[1]
        box = (s - MARGIN[0], w - MARGIN[1], s + grid.BLOCK[0] + MARGIN[0], w + grid.BLOCK[1] + MARGIN[1])
        n = round(grid.BLOCK[0] / grid.CELL[0])
        mine = np.flatnonzero((net["piece_layer"] == 0) & (net["piece_ti"] // n == bi) & (net["piece_tj"] // n == bj))
    folder = "rail" if trains else "cell"
    inside = lambda s: box[0] <= slat[s] < box[2] and box[1] <= slon[s] < box[3]  # noqa: E731
    ky = math.radians(1) * R
    kx = ky * math.cos(math.radians((grid.AREA[0] + grid.AREA[2]) / 2 if trains else (box[0] + box[2]) / 2))
    at = lambda s: (slon[s] * kx, slat[s] * ky)  # noqa: E731
    rails = lambda p: ptype[p] in RAIL_TYPES  # noqa: E731
    buses = set()  # patterns that the timetable has on rails where there are none
    kind = lambda p: "rail" if rails(p) and p not in buses else "road" if p in buses or ptype[p] in ROAD_TYPES else None  # noqa: E731
    pieces = [(int(net["piece_ti"][k]), int(net["piece_tj"][k]), int(net["piece_pid"][k]), int(net["piece_pos"][k]), int(net["piece_len"][k])) for k in mine]
    if not pieces:
        return log("nothing here")

    lines = read_lines(pbf, kx, ky)
    platforms = [] if trains else read_platforms(pbf, box)
    ways = read_ways(pbf, box)
    log(f"{len(pieces)} pieces; {sum(map(len, lines.values()))} line relations, {len(platforms)} platforms, "
        f"{len(ways['rail'])} tracks, {len(ways['road'])} roads")
    nets = {}
    for k in ("rail", "road"):
        nets[k] = Net(ways.pop(k), kx, ky, read_boards(pbf) if k == "rail" else None)
        nets[k].radius = SNAP[k]
    beside = read_rail_platforms(pbf, kx, ky)
    nets["rail"].platforms = cKDTree(beside) if beside else None
    mine_of = sorted({p for _, _, p, _, _ in pieces if rails(p)})
    nets["rail"].index({at(s) for p in mine_of for s in pst[off[p]:off[p + 1]] if inside(s)}, tracks.NEAR[1])
    if not trains:
        fits = {}

        def track_at(s, cls):
            if (s, cls) not in fits:
                fits[s, cls] = any(info[nets["rail"].way[e]][0] in tracks.CLASSES[cls] for e, _, _ in nets["rail"].snap(*at(s), tracks.NEAR[0], most=40))
            return fits[s, cls]

        info, marks = read_tracks(pbf)
        for p in mine_of:
            has = [track_at(s, tracks.class_of(ptype[p])) for s in pst[off[p]:off[p + 1]] if inside(s)]
            if has and sum(has) < len(has) / 2:
                buses.add(p)
        log(f"{len(buses)} of {len(mine_of)} patterns on rails are buses")
    else:
        info, marks = read_tracks(pbf)
    rel = {}  # (net, line, a, b) -> on_line()

    def found(p, k):
        """The relation for the hop from stop k of pattern p."""
        o, nt = off[p], kind(p)
        key = (nt, short[p], pst[o + k], pst[o + k + 1])
        if key not in rel:
            rs = lines.get(key[:2])
            rel[key] = on_line(rs, at(key[2]), at(key[3])) if rs else None
        return rel[key]

    near = {"rail": set(), "road": set()}
    for _, _, p, pos, n in pieces:
        if not kind(p):
            continue
        last = off[p + 1] - off[p] - 1
        for k in range(max(0, pos - 1), min(pos + n + 1, last)):
            r = found(p, k)
            near[kind(p)].update((at(pst[off[p] + k]), at(pst[off[p] + k + 1])))
            for stop in r[1:3] if r else ():
                near[kind(p)].update(q[:2] for q in (*stop[0], stop[1]) if q)
    nets["road"].index(near["road"], SNAP["road"])
    on_rails = route_rails(nets["rail"], info, marks, lines, found, net, [p for p in mine_of if p not in buses], at, inside, short, ptype, shortest, kx, ky, log)
    log("ready to route")

    plats = cKDTree([(p[1] * kx, p[0] * ky) for p in platforms]) if platforms else None
    bays, right = {}, {}

    def place(stop, ways, s):
        """Where one gets on at stop s of a bus relation, if that is next to the line's streets. None if
        the timetable is right already: OpenStreetMap has a platform at its place, and at a big stop the
        timetable knows better than the relation which one is used."""
        if s not in right:
            right[s] = plats is not None and plats.query(at(s))[0] <= SAME
        if right[s]:
            return None
        p = stop[1]
        if p and p not in bays:
            bays[p] = len(plats.query_ball_point(p[:2], AROUND)) if plats is not None else 0
        return p if p and bays[p] <= BAYS and nets["road"].snap(p[0], p[1], ON_LINE["road"], ways) else None

    spots = {}

    def spot(p, k):
        """By the hop that leaves here, at the end of the line by the one that came."""
        if kind(p) != "road":
            return None
        o, last = off[p], off[p + 1] - off[p] - 1
        key = (short[p], pst[o + k], pst[o + k + 1] if k < last else None, pst[o + k - 1] if k else None)
        if key not in spots:
            leave, come = k < last and found(p, k), k and found(p, k - 1)
            r = leave or come
            spots[key] = place(r[1] if leave else r[2], r[0], pst[o + k]) if r else None
        return spots[key]

    shapes, count = {}, defaultdict(int)

    def shape(p, k):
        """The hop from stop k of pattern p: (points (1e-6 degrees), half the train at its start, at its
        end), None if it stays straight."""
        nt = kind(p)
        if not nt:
            return None
        if nt == "rail":
            pts = on_rails[p][k]
            count[nt, "hops"] += 1
            count[nt, "routed"] += pts is not None
            count[nt, "boards"] += pts is not None and (pts[1] > 0) + (pts[2] > 0)
            return pts
        a, b = pst[off[p] + k], pst[off[p] + k + 1]
        ref = short[p] if (nt, short[p]) in lines else ""
        least = shortest(short[p])
        key = (nt, a, b, ref, spot(p, k), spot(p, k + 1), least)
        if key in shapes:
            return shapes[key]
        g, r = nets[nt], found(p, k)
        ends = [q[:2] if q else at(s) for q, s in ((key[4], a), (key[5], b))]
        way = None
        if r:  # the stop, or the relation's where that is off the line (bus stations)
            on = [q if g.snap(*q, ON_LINE[nt], r[0]) else min(z[0], key=lambda v: math.dist(v, q)) for q, z in zip(ends, r[1:3])]
            way = g.route(*on, r[0], least)
        elif ref:  # the relation lacks one of the stops, but its streets may pass both
            way = min((w for ways, *_ in lines[nt, ref] if all(g.snap(*q, ON_LINE[nt], ways) for q in ends)
                       if (w := g.route(*ends, ways, least))), default=None)
        count[nt, "line"] += way is not None
        way = way or g.route(*ends, None, least)
        pts = None
        if way and len(way[1]) >= 2:
            pts = drawn([(y / ky, x / kx) for x, y in way[1]]), *way[2:]
            count[nt, "boards"] += (way[2] > 0) + (way[3] > 0)
        count[nt, "hops"] += 1
        count[nt, "routed"] += pts is not None
        shapes[key] = pts
        return pts

    # once more with all that can be, where nothing was found and the map has both ends
    again = set()
    for _, _, p, pos, n in pieces:
        for k in range(pos, min(pos + n, off[p + 1] - off[p] - 1)):
            a, b = pst[off[p] + k:off[p] + k + 2]
            if not trains and shape(p, k) is None and inside(a) and inside(b) and (nt := net_of(ptype[p])) in ("road", "water"):
                again.add((nt, a, b))
    second = rest.ways(pbf, sorted(again), slat, slon, log)
    tiles = defaultdict(list)
    for i, j, p, pos, n in pieces:
        tiles[i, j].append((p, pos, n))
    known = defaultdict(list)
    for la, lo in platforms:
        known[grid.tile(la, lo, grid.CELL)].append((round(la * 1e5), round(lo * 1e5)))
    xy = lambda s: (round(slat[s] * 1e6), round(slon[s] * 1e6))  # noqa: E731
    up = lambda p, k: ((xy(pst[off[p] + k]), xy(pst[off[p] + k + 1])), 0, 0) if ptype[p] in AIR_TYPES else None  # noqa: E731
    total = 0
    os.makedirs(os.path.join(work, folder), exist_ok=True)
    for done, ((i, j), ps) in enumerate(sorted(tiles.items())):
        no, hop, cols, pcol, moved, n_stop = {}, [], {"": 0}, [], [], 0
        for p, pos, n in ps:
            last = off[p + 1] - off[p] - 1
            col = ""
            for k in range(pos, pos + n):
                pts = (shape(p, k) or second.get((net_of(ptype[p]), pst[off[p] + k], pst[off[p] + k + 1])) or up(p, k)) if k < last else None
                hop.append(no.setdefault(pts, len(no)) + 1 if pts else 0)
                q = spot(p, k)
                if q:
                    moved.append((n_stop, round(q[1] / ky * 1e5), round(q[0] / kx * 1e5), q[2]))
                n_stop += 1
                r = not col and k < last and kind(p) and found(p, k)
                col = col or (r[3] if r else "")
            pcol.append(cols.setdefault(col, len(cols)))
        kn = sorted(known.get((i, j), ()))
        blob = tilefile.pack({
            "hop": ("v", hop), "hn": ("v", [len(x[0]) for x in no]),
            **{k: ("v" if k.endswith("6") else "d", v) for k, v in points([x[0] for x in no]).items()},
            "hs": ("v", [x[1] for x in no]), "he": ("v", [x[2] for x in no]),
            "pk": ("d", [m[0] for m in moved]), "pla": ("d", [m[1] for m in moved]), "plo": ("d", [m[2] for m in moved]),
            "pbay": ("v", [m[3] for m in moved]), "klat": ("d", [q[0] for q in kn]), "klon": ("d", [q[1] for q in kn]),
            "col": ("s", list(cols)), "pcol": ("v", pcol)})
        total += len(blob)
        with open(os.path.join(work, folder, f"{i}_{j}.l"), "wb") as f:
            f.write(blob)
        if done % 20 == 19:
            log(f"  {done + 1} of {len(tiles)} tiles, {len(shapes)} hops")
    for nt in ("rail", "road"):
        log(f"{nt}: {count[nt, 'routed']} of {count[nt, 'hops']} hops routed, {count[nt, 'line']} along the line's relation, "
            f"{count[nt, 'boards']} of their ends at boards")
    log(f"{len(tiles)} tiles, {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
