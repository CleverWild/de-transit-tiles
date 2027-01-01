#!/usr/bin/env python3
"""Walkable streets of one block as tiles, and the walks between its stops, from OpenStreetMap (ODbL).

    python build/streets.py block.osm.pbf work/ I J

1. Ways people can walk on become a graph whose nodes are junctions and ends; each edge keeps its shape
   (simplified to ~0.5 m). Platforms and squares are drawn as outlines; nobody walks around them, so
   ways across are added (cross_areas). Sidewalks that are ways of their own are joined to the corners of
   the street next to them (step_over). Pieces with fewer than MIN_COMPONENT junctions are dropped.
2. Every street tile with a stop in it or next to it is written to work/street/<i>_<j>.bin
   (tilefile.py). A tile only depends on the streets in it: it stays the same over builds until they
   change. An edge is in the tiles of both of its ends. Coordinates count in `unit` 1e-6 degrees, and
   a node is known by its place, so tiles join where nodes have the same place.
     nlat, nlon; ea, eb (eb - ea) into the nodes; kind, side, ca, cb: kind of way, side of its sidewalk
     and crossings at its ends (walking.py)
     nh: height of a node, over: how much more than the difference between its ends an edge climbs, the
     same both ways, 0.1 m (heights.py)
     where: underground, on a bridge or in a building (where.py); missing in tiles where nothing is
     gn, glat, glon: points between the two ends (count; each as the difference to the one before,
     the first to node ea)
3. Walks along the streets between stops at most FOOT_MAX m apart, by the way people prefer
   (walking.py). Stops of one station that no street
   connects count as DETOUR times the straight distance.
   work/cell/<i>_<j>.f: walks from the stops of buses and trams there to later stops and to trains;
   work/rail/<i>_<j>.f: walks from train to train.
     fa (stop number), fb (other stop - this stop), fl (m), fu, fd (m up and down on the way)
"""
import heapq
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid  # noqa: E402
import heights  # noqa: E402
import tilefile  # noqa: E402
import rings  # noqa: E402
import walking  # noqa: E402
import where  # noqa: E402

MIN_COMPONENT = 50
SNAP_MAX = 250.0
FOOT_MAX = 1000.0
DETOUR = 1.3
SIMPLIFY = 0.5  # m: as exact as UNIT, so that a walk bends where the street on the map does
MARGIN = (0.03, 0.045)  # degrees of streets read around the block
UNIT = 5  # 1e-6 degrees: about half a metre
STEP = {1: 11.0, 2: 13.0, 3: 16.0}  # m from the middle of a road to its sidewalk, by level; none on larger ones
ALONG = 0.8  # cosine: a sidewalk runs along its road
BARRIERS = {"fence", "wall", "hedge", "guard_rail", "retaining_wall", "city_wall", "jersey_barrier", "handrail"}
MAX_DOORS = 40  # an area with more entrances only gets the ways straight across
R = 6371008.8

WALK_HIGHWAYS = {
    "footway", "path", "pedestrian", "living_street", "residential", "service", "unclassified", "track",
    "steps", "cycleway", "bridleway", "road", "corridor", "platform", "tertiary", "tertiary_link",
    "secondary", "secondary_link", "primary", "primary_link", "elevator", "crossing",
}
NO = {"no", "private"}
YES = {"yes", "designated", "permissive", "destination", "official"}


def walkable(tags):
    hw = tags.get("highway")
    foot = tags.get("foot")
    if foot in NO:
        return False
    if tags.get("access") in NO and foot not in YES:
        return False
    if hw in WALK_HIGHWAYS:
        return True
    if hw in ("trunk", "trunk_link"):
        return foot in YES or tags.get("sidewalk") in ("both", "left", "right", "yes", "separate")
    if tags.get("railway") == "platform" or tags.get("public_transport") == "platform":
        return True
    return False


def is_platform(tags):
    return "platform" in (tags.get("railway"), tags.get("public_transport"), tags.get("highway"))


def dist(lat1, lon1, lat2, lon2):
    x = math.radians(lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2))
    y = math.radians(lat2 - lat1)
    return R * math.hypot(x, y)


def simplify(pts, tol):
    """Douglas-Peucker on (lat, lon) points, tolerance in metres; keeps both ends."""
    if len(pts) <= 2:
        return pts
    lat0 = math.radians(pts[0][0])
    xy = [(math.radians(p[1]) * math.cos(lat0) * R, math.radians(p[0]) * R) for p in pts]
    keep = [False] * len(pts)
    keep[0] = keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        i, j = stack.pop()
        (x1, y1), (x2, y2) = xy[i], xy[j]
        dx, dy = x2 - x1, y2 - y1
        L = dx * dx + dy * dy
        best, bi = -1.0, -1
        for k in range(i + 1, j):
            px, py = xy[k]
            if L == 0:
                d = math.hypot(px - x1, py - y1)
            else:
                t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L))
                d = math.hypot(px - x1 - t * dx, py - y1 - t * dy)
            if d > best:
                best, bi = d, k
        if best > tol:
            keep[bi] = True
            stack += [(i, bi), (bi, j)]
    return [p for p, k in zip(pts, keep) if k]


def read_ways(pbf, bbox):
    """[((kind, level, side, where), points, area)] of the walkable ways (area: False, or what the rings of one have
    in common), for each its layer, what nobody
    walks through [(points, layer)], where roads are crossed, and for each way whether it leads up or down
    by itself (heights.lift)."""
    import osmium
    s, w, n, e = bbox
    ways, layers, closed_off, roads, crossings, lifts = [], [], [], [], walking.Crossings(), []
    tracks, platforms = where.Tracks(dist), []  # [(way, tags, points)]
    areas, alone = rings.read(pbf)
    fp = osmium.FileProcessor(pbf).with_locations().with_filter(osmium.filter.KeyFilter("highway", "railway", "public_transport", "barrier"))
    for o in fp:
        if o.is_node():
            crossings.node(o.id, o.tags)
        if not o.is_way():
            continue
        tags = {t.k: t.v for t in o.tags}
        level = walking.LEVEL.get(tags.get("highway"), 0)
        walk = walkable(tags)
        blocks = tags.get("barrier") in BARRIERS or ("railway" in tags and not walk)
        if not walk and not level and not blocks:
            continue
        pts = []
        for nd in o.nodes:
            if not nd.location.valid():
                continue
            pts.append((nd.ref, nd.location.lat, nd.location.lon))
        if len(pts) < 2 or not any(s <= p[1] <= n and w <= p[2] <= e for p in pts):
            continue
        layer = tags.get("layer", "0"), "tunnel" in tags, "bridge" in tags
        tracks.add(tags, pts)
        if not walk:
            closed_off.append((pts, layer))
            if not level:
                continue
        if level:
            roads.append((pts, level))
        else:
            crossings.across([p[0] for p in pts], tags)
        if not walk or (o.id in alone and pts[0][0] == pts[-1][0] and is_platform(tags)):
            continue  # or it comes with its relation
        platform = is_platform(tags)
        closed = len(pts) > 3 and pts[0][0] == pts[-1][0]
        if platform:
            platforms.append((len(ways), tags, pts))
        ways.append(((*walking.way(tags, tags.get("highway") == "steps", platform), where.of(tags)), pts, f"w{o.id}" if closed and (platform or tags.get("area") == "yes") else False))
        layers.append(None if ways[-1][2] else layer)
        whole = sum(dist(*p[1:], *q[1:]) for p, q in zip(pts, pts[1:]))
        up = None if ways[-1][2] or platform else heights.lift(tags, whole)
        lifts.append(up and (up, "tunnel" if layer[1] else "bridge" if layer[2] else "", whole))
    for k, (tags, parts) in enumerate(areas):
        if walkable(tags) and any(s <= p[1] <= n and w <= p[2] <= e for p in parts[0]):
            for ring in parts:
                if is_platform(tags):
                    platforms.append((len(ways), tags, parts[0]))
                ways.append(((*walking.way(tags, False, is_platform(tags)), where.of(tags)), ring, f"r{k}"))
                layers.append(None)
                lifts.append(None)
    for w, tags, pts in platforms:  # now that all tracks are known
        ways[w] = (*ways[w][0][:3], where.of(tags, True, tracks.tunnel(tags, pts))), *ways[w][1:]
    for pts, level in roads:
        crossings.road(pts, level, dist)
    return ways, layers, closed_off, crossings, lifts


def step_over(ways, layers, closed_off):
    """Joins sidewalks drawn next to a road to its corners: whoever comes to a road can step onto the
    sidewalk along it, also the one across, unless something is in between. The map only joins them where
    there is a crossing or a way, so walks went on along the road to the next one."""
    cell = 0.0004
    use = defaultdict(int)
    for _, pts, _ in ways:
        for i, p in enumerate(pts):
            use[p[0]] += 2 if i in (0, len(pts) - 1) else 1
    corners = []
    for w, ((kind, level, *_), pts, _) in enumerate(ways):
        if level in STEP and layers[w] and kind < walking.ROAD + 4 * (walking.SMALLEST - 1):
            corners += [(w, i) for i, p in enumerate(pts) if use[p[0]] > (2 if i in (0, len(pts) - 1) else 1)]
    if not corners:
        return ways
    near = {(int(p[1] // cell) + i, int(p[2] // cell) + j) for w, k in corners for p in [ways[w][1][k]] for i in (-1, 0, 1) for j in (-1, 0, 1)}
    segs = defaultdict(list)  # what is around the corners: (points, k, way or -1, layer)
    for w, (pts, layer) in [*((w, (pts, layers[w])) for w, (_, pts, _) in enumerate(ways)), *((-1, x) for x in closed_off)]:
        for k, (p, q) in enumerate(zip(pts, pts[1:])):
            for i in range(int(min(p[1], q[1]) // cell), int(max(p[1], q[1]) // cell) + 1):
                for j in range(int(min(p[2], q[2]) // cell), int(max(p[2], q[2]) // cell) + 1):
                    if (i, j) in near:
                        segs[i, j].append((pts, k, w, layer))
    cuts, extra, done, fresh = defaultdict(list), [], set(), 0
    side = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])  # noqa: E731
    for w, i in corners:
        (_, level, *_), pts, _ = ways[w]
        o = pts[i]
        ky = math.radians(1) * R
        kx = ky * math.cos(math.radians(o[1]))
        flat = lambda p: ((p[2] - o[2]) * kx, (p[1] - o[1]) * ky)  # noqa: B023, E731
        ends = [flat(pts[k]) for k in (i - 1, i + 1) if 0 <= k < len(pts)]
        rx, ry = ends[-1] if len(ends) == 1 else (ends[1][0] - ends[0][0], ends[1][1] - ends[0][1])
        rl = math.hypot(rx, ry)
        if not rl:
            continue
        rx, ry = rx / rl, ry / rl
        c = int(o[1] // cell), int(o[2] // cell)
        around = {(id(s[0]), s[1]): s for a in (-1, 0, 1) for b in (-1, 0, 1) for s in segs.get((c[0] + a, c[1] + b), ())}.values()
        best = {}  # side of the road -> (distance, way, k, t, point)
        for spts, k, v, layer in around:
            if v < 0 or ways[v][0][:2] != (walking.WAY, 0) or layer != layers[w] or o[0] in (spts[k][0], spts[k + 1][0]):
                continue
            (x1, y1), (x2, y2) = flat(spts[k]), flat(spts[k + 1])
            dx, dy = x2 - x1, y2 - y1
            l2 = dx * dx + dy * dy
            if not l2 or abs(dx * rx + dy * ry) < ALONG * math.sqrt(l2):
                continue
            t = max(0.0, min(1.0, -(x1 * dx + y1 * dy) / l2))
            q = (x1 + t * dx, y1 + t * dy)
            d = math.hypot(*q)
            hand = rx * q[1] - ry * q[0]
            if 2.0 < d <= STEP[level] and abs(hand) > ALONG * d and d < best.get(hand > 0, (math.inf,))[0]:
                best[hand > 0] = (d, v, k, t, q)
        for d, v, k, t, q in best.values():
            vpts = ways[v][1]
            free = (o[0], v) not in done
            for spts, n, u, layer in around:
                a, b = spts[n], spts[n + 1]
                if o[0] in (a[0], b[0]) or (u == v and abs(n - k) < 2):
                    # a way that already leads there
                    if u >= 0 and o[0] in (a[0], b[0]):
                        x, y = flat(b if a[0] == o[0] else a)
                        free = free and x * q[0] + y * q[1] < 0.5 * d * math.hypot(x, y)
                    continue
                if u >= 0 and layer != layers[w]:
                    continue
                a, b = flat(a), flat(b)
                if side((0, 0), q, a) * side((0, 0), q, b) <= 0 and side(a, b, (0, 0)) * side(a, b, q) <= 0:
                    free = False
                if not free:
                    break
            if not free:
                continue
            done.add((o[0], v))
            a, b = vpts[k], vpts[k + 1]
            whole = dist(*a[1:], *b[1:])
            if min(t, 1 - t) * whole < 2.0:
                to = a if t < 0.5 else b
            else:
                fresh += 1
                to = (f"step{fresh}", a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
                cuts[v].append((k, t, to))
            extra.append(((walking.WAY, 0, 0, where.STREET), [o, to], False))
    for v, new in cuts.items():
        kind, pts, area = ways[v]
        out = []
        for k, p in enumerate(pts):
            out += [p, *(x[2] for x in sorted(x for x in new if x[0] == k))]
        ways[v] = kind, out, area
    print(f"sidewalks: {len(extra)} ways to them from corners", flush=True)
    return ways + extra


def cross_areas(ways):
    """Ways across platforms and squares, which OSM draws as an outline, some with holes: from every entrance
    (a node shared with another way) straight to the opposite side, and to every other entrance in sight;
    from the corners of holes to the outline. Without them a walk from the stairs to the far edge of a
    platform goes around its end."""
    use, areas = defaultdict(int), defaultdict(list)
    for w, (_, pts, area) in enumerate(ways):
        for ref in {p[0] for p in pts}:
            use[ref] += 1
        if area:
            areas[area].append(w)
    out, extra, fresh = [(kind, pts) for kind, pts, _ in ways], [], 0
    for members in areas.values():
        kind, rings_ = ways[members[0]][0], [ways[w][1] for w in members]
        doors = [(r, i) for r, pts in enumerate(rings_) for i in range(len(pts) - 1) if use[pts[i][0]] > 1]
        if not doors:
            continue
        o = rings_[0][0]
        ky = math.radians(1) * R
        kx = ky * math.cos(math.radians(o[1]))
        xy = [[((p[2] - o[2]) * kx, (p[1] - o[1]) * ky) for p in pts] for pts in rings_]
        walls = [(a, b) for line in xy for a, b in zip(line, line[1:])]
        cum = []
        for line in xy:
            cum.append([0.0])
            for p, q in zip(line, line[1:]):
                cum[-1].append(cum[-1][-1] + math.hypot(q[0] - p[0], q[1] - p[1]))

        def inside(p, q):
            """Does the straight line p-q stay in the area?"""
            for f in (0.1, 0.3, 0.5, 0.7, 0.9):
                x, y = p[0] + f * (q[0] - p[0]), p[1] + f * (q[1] - p[1])
                odd = False
                for (x1, y1), (x2, y2) in walls:
                    if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                        odd = not odd
                if not odd:
                    return False
            side = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])  # noqa: E731
            return not any(side(p, q, a) * side(p, q, b) < -1e-6 and side(a, b, p) * side(a, b, q) < -1e-6
                           for a, b in walls)

        def around(r, s, t):
            d = abs(s - t)
            return min(d, cum[r][-1] - d)

        cuts = defaultdict(list)  # ring, segment -> [(t, node)]
        corners = [(r, i) for r in range(1, len(xy)) for i in range(len(xy[r]) - 1)]
        for r, i in dict.fromkeys(doors + corners):
            p, best = xy[r][i], None
            for u in range(len(xy)) if (r == 0) else (0,):
                for k, ((x1, y1), (x2, y2)) in enumerate(zip(xy[u], xy[u][1:])):
                    dx, dy = x2 - x1, y2 - y1
                    l2 = dx * dx + dy * dy
                    t = max(0.0, min(1.0, ((p[0] - x1) * dx + (p[1] - y1) * dy) / l2)) if l2 else 0.0
                    q = (x1 + t * dx, y1 + t * dy)
                    d = math.hypot(q[0] - p[0], q[1] - p[1])
                    # the other side, not the same side a little further on
                    if d < 0.5 or (best and d >= best[0]) or u == r and around(r, cum[r][i], cum[r][k] + t * math.sqrt(l2)) < 3 * d:
                        continue
                    if inside(p, q):
                        best = (d, u, k, t)
            if best:
                _, u, k, t = best
                if t in (0.0, 1.0):
                    to = rings_[u][k + int(t)]
                else:
                    fresh += 1
                    a, b = rings_[u][k], rings_[u][k + 1]
                    to = (-fresh, a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))
                    cuts[u, k].append((t, to))
                extra.append((kind, [rings_[r][i], to]))
        if len(doors) <= MAX_DOORS:
            for x, (r, i) in enumerate(doors):
                for u, j in doors[x + 1:]:
                    p, q = xy[r][i], xy[u][j]
                    d = math.hypot(p[0] - q[0], p[1] - q[1])
                    if d > 0.5 and (u != r or around(r, cum[r][i], cum[r][j]) > d * 1.05) and inside(p, q):
                        extra.append((kind, [rings_[r][i], rings_[u][j]]))
        for r, w in enumerate(members):
            ring, pts = [], rings_[r]
            for k in range(len(pts) - 1):
                ring += [pts[k], *(c[1] for c in sorted(cuts[r, k]))]
            out[w] = (kind, ring + [pts[-1]])
    print(f"areas: {len(extra)} ways across", flush=True)
    return out + extra


def junctions(ways, crossings, lifts):
    """Nodes (lat, lon) and edges (a, b, length, kind, points, crossing at a, at b, side, where, what the map
    says of how it leads up or down) of the ways."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    use = defaultdict(int)
    for _, pts in ways:
        for i, (ref, _, _) in enumerate(pts):
            use[ref] += 2 if i in (0, len(pts) - 1) else 1
    node_of, nodes, edges = {}, [], []

    def node(ref, lat, lon):
        if ref not in node_of:
            node_of[ref] = len(nodes)
            nodes.append((lat, lon))
        return node_of[ref]

    for w, ((kind, level, side, place), pts) in enumerate(ways):
        start = 0
        over = [crossings.of(p[0], level) for p in pts]
        for i in range(1, len(pts)):
            if use[pts[i][0]] >= 2 or over[i] or i == len(pts) - 1:
                seg = pts[start:i + 1]
                a, b = node(*seg[0]), node(*seg[-1])
                length = sum(dist(*p[1:], *q[1:]) for p, q in zip(seg, seg[1:]))
                if length > 0:
                    edges.append((a, b, length, kind, simplify([p[1:] for p in seg], SIMPLIFY), over[start], over[i], side, place, lifts[w] if w < len(lifts) else None))
                start = i
    if not edges:
        return [], []
    n = len(nodes)
    _, lab = connected_components(coo_matrix((np.ones(len(edges)), ([e[0] for e in edges], [e[1] for e in edges])), shape=(n, n)), directed=False)
    keep = np.bincount(lab)[lab] >= MIN_COMPONENT
    new = np.cumsum(keep) - 1
    return [p for p, k in zip(nodes, keep) if k], [(int(new[e[0]]), int(new[e[1]]), *e[2:]) for e in edges if keep[e[0]]]


def write_tiles(nodes, edges, wanted, folder, height, extra):
    q = lambda p: (round(p[0] * 1e6 / UNIT), round(p[1] * 1e6 / UNIT))  # noqa: E731
    at = [q(p) for p in nodes]
    high = dict(zip(at, (round(10 * h) for h in height)))
    tile = [grid.tile(*p, grid.STREET) for p in nodes]
    tiles = defaultdict(set)
    for n, (a, b, *_r) in enumerate(edges):
        for t in (tile[a], tile[b]):
            if t in wanted:
                tiles[t].add(n)
    os.makedirs(folder, exist_ok=True)
    total = 0
    for (i, j), mine in tiles.items():
        shapes = {}  # by place: ways drawn twice are one, with what one of them says of where it leads
        for n in mine:
            a, b, _, kind, pts, ca, cb, side, place, _ = edges[n]
            more = round(10 * extra[n])
            g = (at[a], *(q(p) for p in pts[1:-1]), at[b])
            g = tuple(p for k, p in enumerate(g) if k == 0 or p != g[k - 1])
            if len(g) > 1:
                shape = min((g, kind, ca, cb, side, more), (g[::-1], kind, cb, ca, walking.turned(side), more))
                shapes[shape] = min(shapes.get(shape) or place, place or shapes.get(shape, place))
        order = sorted({p for g, *_ in shapes for p in (g[0], g[-1])}, key=lambda p: (p[0] // 50, p[1], p[0]))
        no = {p: k for k, p in enumerate(order)}
        es = sorted((no[g[0]], no[g[-1]], kind, g, ca, cb, side, more, place) if no[g[0]] <= no[g[-1]] else (no[g[-1]], no[g[0]], kind, g[::-1], cb, ca, walking.turned(side), more, place)
                    for (g, kind, ca, cb, side, more), place in shapes.items())
        if not es:
            continue
        blob = tilefile.pack({
            "nlat": ("d", [p[0] for p in order]), "nlon": ("d", [p[1] for p in order]),
            "nh": ("d", [high[p] for p in order]), "over": ("v", [e[7] for e in es]),
            "ea": ("d", [e[0] for e in es]), "eb": ("v", [e[1] - e[0] for e in es]), "kind": ("b", [e[2] for e in es]),
            "ca": ("b", [e[4] for e in es]), "cb": ("b", [e[5] for e in es]), "side": ("b", [e[6] for e in es]),
            **({"where": ("b", [e[8] for e in es])} if any(e[8] for e in es) else {}),
            "gn": ("v", [len(e[3]) - 2 for e in es]),
            "glat": ("v", [y[0] - x[0] for e in es for x, y in zip(e[3], e[3][1:-1])]),
            "glon": ("v", [y[1] - x[1] for e in es for x, y in zip(e[3], e[3][1:-1])])}, unit=UNIT)
        total += len(blob)
        with open(os.path.join(folder, f"{i}_{j}.bin"), "wb") as f:
            f.write(blob)
    return len(tiles), total


def cut(nodes, edges, stops, height, extra):
    """The graph with the stops [(number, lat, lon)] as nodes: (neighbours per node, node per stop).
    A neighbour is (node, length, what the way there counts for, m up, m down)."""
    cell = 0.0025
    cells = defaultdict(list)
    for ei, e in enumerate(edges):
        g = e[4]
        for k in range(len(g) - 1):
            n = max(1, math.ceil(max(abs(g[k + 1][0] - g[k][0]), abs(g[k + 1][1] - g[k][1])) / cell))
            for c in {(int((g[k][0] + (g[k + 1][0] - g[k][0]) * t / n) // cell), int((g[k][1] + (g[k + 1][1] - g[k][1]) * t / n) // cell)) for t in range(n + 1)}:
                cells[c].append((ei, k))
    cuts = defaultdict(list)
    for no, la, lo in stops:
        ci, cj, cx = int(la // cell), int(lo // cell), math.cos(math.radians(la))
        best = (SNAP_MAX,)
        for di in (-1, 0, 1):
            for dj in (-2, -1, 0, 1, 2):
                for ei, k in cells.get((ci + di, cj + dj), ()):
                    (a1, o1), (a2, o2) = edges[ei][4][k:k + 2]
                    dx, dy = (o2 - o1) * cx, a2 - a1
                    l2 = dx * dx + dy * dy
                    t = max(0.0, min(1.0, ((lo - o1) * cx * dx + (la - a1) * dy) / l2)) if l2 else 0.0
                    d = dist(la, lo, a1 + t * dy, o1 + t * (o2 - o1))
                    if d < best[0]:
                        best = (d, ei, k, t)
        if len(best) > 1:
            d, ei, k, t = best
            g = edges[ei][4]
            total = sum(dist(*p, *q) for p, q in zip(g, g[1:])) or 1.0
            along = sum(dist(*p, *q) for p, q in zip(g[:k + 1], g[1:k + 1])) + t * dist(*g[k], *g[k + 1])
            cuts[ei].append((along / total * edges[ei][2], no, d))
    adj = [[] for _ in nodes]
    node = {}

    penalty = {0: 0.0, **walking.penalties()}

    def link(a, b, length, up, down, kind, more):
        for u, v, x, y in ((a, b, up, down), (b, a, down, up)):
            adj[u].append((v, length, heights.effort(length, x, y, kind == walking.STEPS) * walking.KINDS[kind] + more, x, y))

    for ei, (a, b, length, kind, _pts, ca, cb, *_r) in enumerate(edges):
        last, off, more = a, 0.0, penalty[ca] / 2
        rise = height[b] - height[a]
        up, down = (extra[ei] + max(0.0, x) for x in (rise, -rise))
        for along, no, d in sorted(cuts.get(ei, ())):
            adj.append([])
            d = max(0.0, along - off)
            link(last, len(adj) - 1, d, up * d / length, down * d / length, kind, more)
            node[no] = last = len(adj) - 1
            off, more = along, 0.0
        d = max(0.0, length - off)
        link(last, b, d, up * d / length, down * d / length, kind, more + penalty[cb] / 2)
    return adj, node


def footpaths(adj, node, sources):
    at = defaultdict(list)
    for no, n in node.items():
        at[n].append(no)
    for no in sources:
        if no not in node:
            continue
        best, heap = {node[no]: 0.0}, [(0.0, 0.0, node[no], 0.0, 0.0)]
        while heap:
            c, d, u, up, down = heapq.heappop(heap)
            if c > best[u]:
                continue
            for other in at.get(u, ()):
                if other != no:
                    yield no, other, (d, up, down)
            for v, length, cost, x, y in adj[u]:
                w = c + cost
                if d + length <= FOOT_MAX and w < best.get(v, 1e18):
                    best[v] = w
                    heapq.heappush(heap, (w, d + length, v, up + x, down + y))


def main():
    pbf, work, bi, bj = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    t0 = time.time()
    log = lambda *x: print(*x, f" ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731
    s, w = bi * grid.BLOCK[0], bj * grid.BLOCK[1]
    box = (s - MARGIN[0], w - MARGIN[1], s + grid.BLOCK[0] + MARGIN[0], w + grid.BLOCK[1] + MARGIN[1])
    net = dict(np.load(os.path.join(work, "net.npz")))
    lat, lon, parent = net["lat"], net["lon"], net["parent"].tolist()
    near = np.flatnonzero((lat >= box[0]) & (lat <= box[2]) & (lon >= box[1]) & (lon <= box[3]))
    block = lambda t, size: (math.floor(t[0] * size[0] / grid.BLOCK[0] + 1e-9), math.floor(t[1] * size[1] / grid.BLOCK[1] + 1e-9)) == (bi, bj)  # noqa: E731
    wanted = {(i + a, j + b) for i, j in zip(*(x.tolist() for x in grid.tiles(lat[near], lon[near], grid.STREET))) for a in (-1, 0, 1) for b in (-1, 0, 1)}
    wanted = {t for t in wanted if block(t, grid.STREET)}

    ways, layers, closed_off, crossings, lifts = read_ways(pbf, box)
    ways = cross_areas(step_over(ways, layers, closed_off))
    nodes, edges = junctions(ways, crossings, lifts)
    log(f"block {bi}/{bj}: {len(near)} stops, {len(ways)} ways, {len(nodes)} junctions, {len(edges)} edges")
    del ways, layers, closed_off, crossings
    height, extra = heights.along(nodes, edges, dist)
    log("heights", f"{min(height):.0f} to {max(height):.0f} m" if len(height) else "")
    log("street tiles: {}, {:.1f} MB".format(*(lambda n, b: (n, b / 1e6))(*write_tiles(nodes, edges, wanted, os.path.join(work, "street"), height, extra))))

    off, stops, rail_pat = net["pat_off"], net["pat_stops"], net["pat_rail"]
    rail = np.zeros(len(lat), dtype=bool)
    rail[stops[np.repeat(rail_pat, np.diff(off))]] = True
    local = np.zeros(len(lat), dtype=bool)
    local[stops[~np.repeat(rail_pat, np.diff(off))]] = True
    adj, node = cut(nodes, edges, [(int(n), float(lat[n]), float(lon[n])) for n in near], height, extra)
    mine = [int(n) for n in near if grid.tile(lat[n], lon[n], grid.BLOCK) == (bi, bj)]
    log(f"{len(node)} of {len(near)} stops next to a street")
    paths = {(a, b): d for a, b, d in footpaths(adj, node, mine)}
    station = defaultdict(list)
    for n in near:
        if parent[n] >= 0:
            station[parent[n]].append(int(n))
    for a in mine:
        for b in station.get(parent[a], ()):
            if a != b and (a, b) not in paths:
                d = dist(lat[a], lon[a], lat[b], lon[b]) * DETOUR
                if d <= FOOT_MAX:
                    paths[a, b] = d, 0.0, 0.0
    files = defaultdict(list)
    for (a, b), way in paths.items():
        row = (a, b - a, *(round(x) for x in way))
        if local[a] and (a < b or not local[b]):
            files["cell", grid.tile(lat[a], lon[a], grid.CELL)].append(row)
        if rail[a] and rail[b] and a < b:
            files["rail", grid.tile(lat[a], lon[a], grid.RAIL)].append(row)
    total = 0
    for (layer, (i, j)), rows in files.items():
        os.makedirs(os.path.join(work, layer), exist_ok=True)
        fa, fb, fl, fu, fd = zip(*sorted(rows))
        blob = tilefile.pack({"fa": ("d", fa), "fb": ("v", fb), "fl": ("v", fl), "fu": ("v", fu), "fd": ("v", fd)})
        total += len(blob)
        with open(os.path.join(work, layer, f"{i}_{j}.f"), "wb") as f:
            f.write(blob)
    log(f"walks between stops: {len(paths)} both ways, {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
