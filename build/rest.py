"""Ways for the hops of buses and ships that have none yet, with everything allowed that can be: stops far from
any road, roads that are closed to others or run the other way, any detour. All of that costs extra, so it is
only used where there is nothing else.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import far  # noqa: E402
import shapes  # noqa: E402
import tracks  # noqa: E402
from streets import simplify  # noqa: E402

MAIN = {x + y for x in ("motorway", "trunk", "primary") for y in ("", "_link")}
LONG = 0.2  # degrees: on shorter hops all roads are read, on longer ones only main roads between the ends
WIDE = 0.03  # degrees around a hop
CLOSED, AGAINST, FERRY = 4.0, 6.0, 3.0  # times as long
OTHER = {"track": 5.0, "pedestrian": 3.0, "service": 1.6, "footway": 12.0, "path": 12.0, "cycleway": 12.0}
PLACES = 12, (300.0, 2500.0)  # roads tried at a stop, within m; the second if there are none
AWAY = 6.0  # a metre from the stop to the road counts as many


def _squares(hops, lat, lon):
    """Small squares where all roads are of use, coarse ones where main roads are."""
    near, wide = set(), []
    h, w = far.FINE
    for a, b in hops:
        long = math.hypot(lat[a] - lat[b], (lon[a] - lon[b]) * 0.63) > LONG
        if long:
            wide.append((a, b))
        for ends in ((a,), (b,)) if long else ((a, b),):
            y, x = [lat[s] for s in ends], [lon[s] for s in ends]
            for i in range(math.floor((min(y) - WIDE) / h), math.floor((max(y) + WIDE) / h) + 1):
                for j in range(math.floor((min(x) - WIDE * 1.6) / w), math.floor((max(x) + WIDE * 1.6) / w) + 1):
                    near.add((i, j))
    return near, far.along(wide, lat, lon)


def read(maps, hops, lat, lon):
    """{"road": [(factor, oneway, points, way)], "water": …} around the hops, from one map or several."""
    import osmium
    near, wide = _squares(hops, lat, lon)
    (h, w), (ch, cw) = far.FINE, far.COARSE
    out, had = {"road": [], "water": []}, set()
    ways_of = lambda pbf: osmium.FileProcessor(pbf).with_locations().with_filter(  # noqa: E731
        osmium.filter.EntityFilter(osmium.osm.WAY)).with_filter(osmium.filter.KeyFilter("highway", "route"))
    for o in (o for pbf in ([maps] if isinstance(maps, str) else maps) for o in ways_of(pbf)):
        if o.id in had:
            continue
        t = o.tags
        hw, ferry = t.get("highway"), t.get("route") == "ferry"
        if not ferry and hw not in shapes.DRIVE and hw not in OTHER:
            continue
        ends = [n.location for n in (o.nodes[0], o.nodes[-1]) if n.location.valid()]
        if not ends or not (ferry or any((math.floor(p.lat / h), math.floor(p.lon / w)) in near for p in ends)
                            or hw in MAIN and any((math.floor(p.lat / ch), math.floor(p.lon / cw)) in wide for p in ends)):
            continue
        pts = [(n.ref, n.location.lat, n.location.lon) for n in o.nodes if n.location.valid()]
        if len(pts) < 2:
            continue
        had.add(o.id)
        if ferry:
            out["water"].append((1.0, 0, pts, o.id))
            if t.get("motor_vehicle") != "no" and t.get("foot") != "only":
                out["road"].append((FERRY, 0, pts, o.id))
            continue
        c = shapes.classify({x.k: x.v for x in t})
        if c and c[0] == "road":
            f, oneway = c[1], c[2]
        else:
            f, oneway = OTHER.get(hw) or shapes.DRIVE[hw] * CLOSED, 0
        out["road"].append((f, oneway, pts, o.id))
    return out


class Roads(tracks.Tracks):
    """The same search on roads: at every junction to all sides."""
    turn = 300.0

    def __init__(self, net):
        self.net = net
        m = len(net.ea)
        self.length = np.array(net.elen)
        ends = [(net.gx[e][k], net.gy[e][k]) for e in range(m) for k in (-1, 0)]
        self.ex, self.ey = (np.array([p[k] for p in ends]) for k in (0, 1))
        leave = [[] for _ in net.nx]
        for e, (a, b) in enumerate(zip(net.ea, net.eb)):
            leave[a].append(2 * e)
            leave[b].append(2 * e + 1)
        first, follow = np.zeros(2 * m + 1, np.int64), []
        for d in range(2 * m):
            follow += [x for x in leave[net.ea[d >> 1] if d & 1 else net.eb[d >> 1]] if x != d ^ 1]
            first[d + 1] = len(follow)
        self.first, self.follow = first, np.array(follow or [0], np.int64)
        self.toll = np.zeros(len(self.follow))
        cost, way = np.maximum(1.0, net.ecost), np.array(net.edir)
        self.base = np.repeat(cost, 2)
        self.base[0::2] *= np.where(way < 0, AGAINST, 1.0)
        self.base[1::2] *= np.where(way > 0, AGAINST, 1.0)
        self.line = np.zeros(m + 1, np.uint8)
        self.goal, self.along = np.full(2 * m, -1, np.int64), np.zeros(2 * m)
        self.g, self.before, self.seen, self.run = np.zeros(2 * m), np.zeros(2 * m, np.int64), np.zeros(2 * m, np.int64), 0

    def places(self, p):
        for radius in PLACES[1]:
            c = self.net.snap(*p, radius, most=PLACES[0])
            if c:
                return [(e, s, AWAY * d) for e, s, d in c]
        return []

    def between(self, a, b):
        """The points of the best way, or None."""
        src, dst = self.places(a), self.places(b)
        if not src or not dst:
            return None
        # not all the way back to where it began, as if nothing had happened
        self._aim(dst, self.line)
        reach = max(math.dist(b, self.net.sub(e, s, s)[0]) for e, s, _ in dst) + 1
        best, back = np.full(2 * len(dst), np.inf), np.full(2 * len(dst), -9, np.int64)
        starts, costs, on = [], [], {}
        for e, s, c in src:
            for way in (0, 1):
                d = 2 * e + way
                left = s if way else self.length[e] - s
                starts.append(d)
                costs.append(c + left * self.base[d])
                i = self.goal[d]
                if i >= 0 and (far_on := self.along[d] - (self.length[e] - left)) >= 0 and c + far_on * self.base[d] < best[i]:
                    best[i], back[i], on[int(i)] = c + far_on * self.base[d], -1, (e, s)
        self.run += 1
        tracks._search(self.first, self.follow, self.toll, self.length, self.base, self.line, self.ex, self.ey, np.array(starts), np.array(costs),
                       self.goal, self.along, (b[0], b[1], reach), self.turn, best.min() + 4 * tracks.SLACK, best, back, self.g, self.before, self.seen, self.run)
        self._clear(dst)
        i = int((best + np.repeat([c for _, _, c in dst], 2)).argmin())
        if not np.isfinite(best[i]):
            return None
        f, t, _ = dst[i >> 1]
        d = int(back[i])
        if d == -1:
            return self.net.sub(*on[i], t)
        chain = []
        while d != -1:
            chain.append(d)
            d = int(self.before[d])
        chain.reverse()
        d = chain[0]
        s = next(s for e, s, _ in src if e == d >> 1)
        pts = self.net.sub(d >> 1, s, 0.0 if d & 1 else self.net.elen[d >> 1])
        for d in chain[1:]:
            q = list(zip(self.net.gx[d >> 1], self.net.gy[d >> 1]))
            pts += (q[::-1] if d & 1 else q)[1:]
        return pts + self.net.sub(f, self.net.elen[f] if i & 1 else 0.0, t)[1:]


def ways(pbf, hops, lat, lon, log):
    """{(net, a, b): (points (1e-5 degrees), 0, 0)} for those of [(net, a, b)] that have a way."""
    out = {}
    if not hops:
        return out
    roads = read(pbf, [x[1:] for x in hops], lat, lon)
    log(f"{len(hops)} hops without a way: {len(roads['road'])} roads, {len(roads['water'])} ferries around them")
    ky = math.radians(1) * shapes.R
    kx = ky * math.cos(math.radians(sum(lat[a] for _, a, _ in hops) / len(hops)))
    at = lambda s: (lon[s] * kx, lat[s] * ky)  # noqa: E731
    for name, w in roads.items():
        mine = [x for x in hops if x[0] == name]
        if not mine or not w:
            continue
        net = shapes.Net(w, kx, ky)
        net.index({at(s) for _, *ends in mine for s in ends}, PLACES[1][1])
        g = Roads(net)
        for x in mine:
            pts = g.between(at(x[1]), at(x[2]))
            if pts:
                q = tuple((round(a * 1e5), round(b * 1e5)) for a, b in simplify([(y / ky, z / kx) for z, y in pts], shapes.SIMPLIFY))
                if len(q) > 1:
                    out[x] = q, 0, 0
    log(f"{len(out)} of them found")
    return out
