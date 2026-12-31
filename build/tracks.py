"""Finds the tracks a train takes: over a whole trip, and only as switches allow it.

A train is somewhere on a track and heads somewhere, so what is searched are directed pieces of track, not
points. From one piece it goes on to the next:
  at a switch      along, from the points to either branch or back, never from branch to branch
  at a crossing    straight on; a slip lets it change over. Not all slips are in the map as such, so changing
                   over where none is known counts as OVER metres
  anywhere         it may turn round, but that counts as TURN metres
A trip is one: what leaves a stop is the train that came, on the same track. All tracks around a stop are
tried for all hops, and the best chain of them is taken (Viterbi). Trains keep to their side of the line where
the map says which one it is (railway:preferred_direction) or has a second track next to it.
"""
import heapq
import math

import numpy as np
from numba import njit

TURN = 15000.0  # m: to turn round between two stops, which hardly any train does
OVER = 800.0  # m
TURN_AT_STOP = 1000.0  # m: at a stop, in a terminus
SLACK = 3000.0  # m: ways that much longer than the best one of a hop are not looked at
STRAIGHT = 0.0  # cosine: branches of a switch lead back at more than a right angle
HEADING = 8.0  # m along a track to tell where it leads
WRONG_WAY = {"tag": 1.6, "side": 1.3}  # a track against its direction counts as so many times longer
OFF_LINE = 2.0  # one outside the line's relation, too: not all of those are up to date
MOST = 28  # tracks tried at a stop
NEAR = (150.0, 700.0)  # m from a stop to its tracks; the second if there are none
WIDE = 100, (500.0, 1500.0)  # the same where a way is longer than ODD x the straight distance + ODD_MORE m: the
ODD, ODD_MORE = 2.0, 4000.0   # timetable may have the station on another level, or on the wrong side
NO_PLATFORM = 200.0  # m: for a stop where there is no platform
BESIDE = 9.0  # m from the middle of a track to the edge of its platform
OF_THE_LINE = 300.0  # m: for a stop on a track that is not the line's
SIDE = (2.5, 7.5)  # m between the two tracks of a line
AROUND, VOTES = 60000.0, 20  # m, tracks: to tell on which side trains go


def _dir(x, y):
    n = math.hypot(x, y)
    return (x / n, y / n) if n else (0.0, 0.0)


def _heading(xs, ys):
    """The direction in which a line leaves its first point."""
    gone = 0.0
    for k in range(1, len(xs)):
        gone += math.hypot(xs[k] - xs[k - 1], ys[k] - ys[k - 1])
        if gone >= HEADING:
            break
    return _dir(xs[k] - xs[0], ys[k] - ys[0])


@njit
def _search(first, follow, toll, length, factor, line, ex, ey, starts, costs, goal, along, target, turn, limit, best, back, g, before, seen, run):
    """A* over directed pieces of track. starts: pieces and costs at their ends. goal: per piece the number of
    the place on it that is looked for, or -1; along: metres to there. target: x, y and radius around all of
    them. Fills best (cost to each place), back (the piece before each) and before (the piece before each
    piece). seen: `run` where g and before are of this search, -run where they are final."""
    gx, gy, reach = target
    heap = [(0.0, 0.0, 0)]
    heap.pop()
    for k in range(len(starts)):
        d = starts[k]
        if seen[d] != run or costs[k] < g[d]:
            seen[d], g[d], before[d] = run, costs[k], -1
            h = max(0.0, math.hypot(ex[d] - gx, ey[d] - gy) - reach)
            heapq.heappush(heap, (costs[k] + h, costs[k], d))
    off = OFF_LINE if line[-1] else 1.0
    while heap:
        f, c, d = heapq.heappop(heap)
        if f > limit:
            break
        if seen[d] == -run:
            continue
        seen[d] = -run
        last = first[d + 1]
        for x in range(first[d], last + 1):
            # the last one is the same track back
            v = follow[x] if x < last else d ^ 1
            a = c + toll[x] if x < last else c + turn
            w = factor[v] if line[v >> 1] else factor[v] * off
            i = goal[v]
            if i >= 0:
                e = a + along[v] * w
                if e < best[i]:
                    best[i], back[i] = e, d
                    limit = min(limit, e + SLACK)
            if seen[v] == -run:
                continue
            b = a + length[v >> 1] * w
            if seen[v] != run or b < g[v]:
                h = max(0.0, math.hypot(ex[v] - gx, ey[v] - gy) - reach)
                if b + h <= limit:
                    seen[v], g[v], before[v] = run, b, d
                    heapq.heappush(heap, (b + h, b, v))


class Tracks:
    """net: shapes.Net of the tracks; kinds, tags per edge from read_tracks(); marks: node -> "slip" | "cross"."""
    turn = TURN

    def __init__(self, net, info, marks):
        self.net = net
        m = len(net.ea)
        self.length = np.array(net.elen)
        self.kind = [info[w][0] for w in net.way]
        self.no = {w: [] for w in net.way}
        for e, w in enumerate(net.way):
            self.no[w].append(e)
        self.ex, self.ey = np.zeros(2 * m), np.zeros(2 * m)
        out, into = [None] * (2 * m), [None] * (2 * m)  # how a piece begins and ends
        for e in range(m):
            xs, ys = net.gx[e], net.gy[e]
            a, b = _heading(xs, ys), _heading(xs[::-1], ys[::-1])
            out[2 * e], out[2 * e + 1] = a, b
            into[2 * e], into[2 * e + 1] = (-b[0], -b[1]), (-a[0], -a[1])
            self.ex[2 * e], self.ey[2 * e], self.ex[2 * e + 1], self.ey[2 * e + 1] = xs[-1], ys[-1], xs[0], ys[0]
        leave = [[] for _ in net.nx]
        for e, (a, b) in enumerate(zip(net.ea, net.eb)):
            leave[a].append(2 * e)
            leave[b].append(2 * e + 1)
        first, follow, toll = np.zeros(2 * m + 1, np.int64), [], []
        for d in range(2 * m):
            v = net.ea[d >> 1] if d & 1 else net.eb[d >> 1]
            h = into[d]
            on = [(h[0] * out[x][0] + h[1] * out[x][1], x) for x in leave[v] if x != d ^ 1]
            cross = 0.0
            if len(on) > 1:
                mark = marks.get(net.ref[v])
                if mark == "cross" or (len(on) == 3 and mark is None):
                    cross = OVER
                on = sorted((x for x in on if x[0] > STRAIGHT), reverse=True)
            follow += [x for _, x in on]
            toll += [cross if k else 0.0 for k in range(len(on))]
            first[d + 1] = len(follow)
        self.first, self.follow = first, np.array(follow or [0], np.int64)
        self.toll = np.array(toll or [0.0])
        base = np.repeat([info[w][1] for w in net.way], 2).astype(float)
        way = np.array([info[w][2] for w in net.way])  # 1, -1: the direction it is meant for, 0 unknown
        side = self._keep(self._sides(info), way)
        wrong = np.where(way != 0, WRONG_WAY["tag"], np.where(side != 0, WRONG_WAY["side"], 1.0))
        way = np.where(way != 0, way, side)
        base[0::2] *= np.where(way < 0, wrong, 1.0)
        base[1::2] *= np.where(way > 0, wrong, 1.0)
        self.base, self.factors = base, {}
        self.goal, self.along = np.full(2 * m, -1, np.int64), np.zeros(2 * m)
        self.sided = int((side != 0).sum()), int((np.array([info[w][2] for w in net.way]) != 0).sum())
        self.near, self.costs, self.ways = {}, {}, {}
        self.g, self.before, self.seen, self.run = np.zeros(2 * m), np.zeros(2 * m, np.int64), np.zeros(2 * m, np.int64), 0

    def _sides(self, info):
        """On which side of a pair of tracks each one lies: 1 if it is the right one from a to b."""
        from scipy.spatial import cKDTree
        net, px, py, hx, hy, of = self.net, [], [], [], [], []
        for e, w in enumerate(net.way):
            if not info[w][3]:
                continue
            xs, ys = net.gx[e], net.gy[e]
            for k in range(len(xs) - 1):
                n = math.hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k])
                if not n:
                    continue
                steps = max(1, round(n / 15))
                for i in range(steps):
                    t = (i + 0.5) / steps
                    px.append(xs[k] + t * (xs[k + 1] - xs[k]))
                    py.append(ys[k] + t * (ys[k + 1] - ys[k]))
                    hx.append((xs[k + 1] - xs[k]) / n)
                    hy.append((ys[k + 1] - ys[k]) / n)
                    of.append(e)
        out = np.zeros(len(net.ea), int)
        if not px:
            return out
        p, h, of = np.column_stack([px, py]), np.column_stack([hx, hy]), np.array(of)
        at, other = cKDTree(p).query(p, k=6, distance_upper_bound=12)
        left, right = np.zeros(len(p), bool), np.zeros(len(p), bool)
        for k in range(1, 6):
            ok = np.isfinite(at[:, k])
            i, j = np.flatnonzero(ok), other[ok, k]
            d = p[j] - p[i]
            off = h[i, 0] * d[:, 1] - h[i, 1] * d[:, 0]
            alike = (np.abs((h[i] * h[j]).sum(1)) > 0.98) & (np.abs(off) > SIDE[0]) & (np.abs(off) < SIDE[1])
            left[i[alike & (off > 0)]] = True
            right[i[alike & (off < 0)]] = True
        n = np.maximum(1, np.bincount(of, minlength=len(out)))
        l, r = (np.bincount(of, x, len(out)) / n for x in (left & ~right, right & ~left))
        out[l > 0.6], out[r > 0.6] = 1, -1
        return out

    def _keep(self, side, way):
        """Trains keep to the right in some countries and to the left in others. Which it is around a track
        say those that have both, a direction in the map and a second track; where they do not, nobody knows.
        Trams go with the cars."""
        cell = np.array([(xs[0] // AROUND, ys[0] // AROUND) for xs, ys in zip(self.net.gx, self.net.gy)], int).reshape(-1, 2)
        votes = {}
        for e in np.flatnonzero((side != 0) & (way != 0)).tolist():
            i, j = cell[e]
            for c in ((i + a, j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)):
                v = votes.setdefault(c, [0, 0])
                v[0] += side[e] * way[e]
                v[1] += 1
        out = side.copy()
        for e in np.flatnonzero(side).tolist():
            if self.kind[e] != "tram":
                s, n = votes.get(tuple(cell[e]), (0, 0))
                out[e] *= np.sign(s) if n >= VOTES and abs(s) > n / 2 else 0
        return out

    def factor(self, cls):
        """What each piece counts for vehicles of a class: trains hardly go on tram tracks."""
        if cls not in self.factors:
            fit = np.array([1.0 if k in CLASSES[cls] else 4.0 for k in self.kind])
            self.factors[cls] = self.base * np.repeat(fit, 2)
        return self.factors[cls]

    def around(self, key, x, y, cls, sure, wide=False):
        """The places on tracks near a stop: [(edge, metres along it, cost)]. sure: whether the timetable knows
        the platform, not only the station."""
        if (key, cls, wide) in self.near:
            return self.near[key, cls, wide]
        found = []
        most, radii = WIDE if wide else (MOST, NEAR)
        for radius in radii:
            for e, s, d in self.net.snap(x, y, radius, most=4 * most):
                fit = self.kind[e] in CLASSES[cls]
                if not fit and radius > radii[0]:
                    continue
                q = self.net.sub(e, s, s)[0]
                bare = self.net.platforms is not None and self.net.platforms.query(q)[0] > BESIDE
                f = self.base[2 * e:2 * e + 2].min()
                found.append((d * (10.0 if sure else 2.0) + bare * NO_PLATFORM + (f - 1) * 200 + (not fit) * 500, e, s))
            if found:
                break
        found.sort()
        self.near[key, cls, wide] = [(e, s, c) for c, e, s in found[:most]]
        return self.near[key, cls, wide]

    def _aim(self, places, line):
        """Marks the places a search looks for."""
        for i, (e, s, _) in enumerate(places):
            for back in (0, 1):
                self.goal[2 * e + back] = 2 * i + back
                self.along[2 * e + back] = self.length[e] - s if back else s

    def _clear(self, places):
        for e, _, _ in places:
            self.goal[2 * e:2 * e + 2] = -1

    def _run(self, src, dst, line, factor, target, limit):
        """src: [(place, direction)]: cost of each place of dst and the piece before it."""
        starts, costs = [], []
        best, back = np.full(2 * len(dst), np.inf), np.full(2 * len(dst), -9, np.int64)
        for (e, s, _), way in src:
            d = 2 * e + way
            w = factor[d] * (OFF_LINE if line[-1] and not line[e] else 1.0)
            left = s if way else self.length[e] - s
            starts.append(d)
            costs.append(left * w)
            i = self.goal[d]  # further on, on the same piece
            if i >= 0:
                on = self.along[d] - (self.length[e] - left)
                if 0 <= on and on * w < best[i]:
                    best[i], back[i] = on * w, -1
        self.run += 1
        _search(self.first, self.follow, self.toll, self.length, factor, line, self.ex, self.ey, np.array(starts), np.array(costs), self.goal,
                self.along, target, self.turn, min(limit, best.min() + SLACK), best, back, self.g, self.before, self.seen, self.run)
        return best, back

    def matrix(self, places, line, cls, at):
        """What each way from the places of one stop to those of the next costs: [place, direction] each."""
        src, dst = places
        factor = self.factor(cls)
        reach = max(math.dist(at[1], self.net.sub(e, s, s)[0]) for e, s, _ in dst) + 1
        crow = math.dist(*at)
        target = (at[1][0], at[1][1], reach)
        out = np.full((2 * len(src), 2 * len(dst)), np.inf)
        self._aim(dst, line)
        try:
            every = [(p, way) for p in src for way in (0, 1)]
            best, _ = self._run(every, dst, line, factor, target, OFF_LINE * (3 * crow + 20000))
            least = best.min()
            if np.isfinite(least):
                for i, one in enumerate(every):
                    out[i] = self._run([one], dst, line, factor, target, least + SLACK)[0]
        finally:
            self._clear(dst)
        if line[-1]:
            out += np.repeat([0.0 if line[e] else OF_THE_LINE for e, _, _ in dst], 2)[None, :]
        return out

    def path(self, src, way, dst, end, line, cls, at):
        """The track from one place to another, as points."""
        self._aim(dst, line)
        try:
            reach = max(math.dist(at[1], self.net.sub(e, s, s)[0]) for e, s, _ in dst) + 1
            _, back = self._run([(src, way)], dst, line, self.factor(cls), (at[1][0], at[1][1], reach), 1e12)
        finally:
            self._clear(dst)
        i = 2 * dst.index(end[0]) + end[1]
        d = int(back[i])
        e, s, _ = src
        f, t, _ = end[0]
        if d == -1:
            return self.net.sub(e, s, t)
        chain = []
        while d != -1:
            chain.append(d)
            d = int(self.before[d])
        chain.reverse()
        pts = self.net.sub(e, s, 0.0 if way else self.net.elen[e])
        for d in chain[1:]:
            q = list(zip(self.net.gx[d >> 1], self.net.gy[d >> 1]))
            pts += (q[::-1] if d & 1 else q)[1:]
        return pts + self.net.sub(f, self.net.elen[f] if end[1] else 0.0, t)[1:]


# railway=* a class of vehicles runs on
CLASSES = {
    "train": {"rail", "light_rail", "narrow_gauge"},
    "tram": {"tram", "light_rail", "narrow_gauge"},
    "metro": {"subway", "light_rail"},
    "other": {"funicular", "monorail", "narrow_gauge"},
}


def class_of(kind):
    """By GTFS route type."""
    return ("tram" if kind in (0, 5) or 900 <= kind < 1000 else "metro" if kind == 1 or 400 <= kind < 405
            else "other" if kind in (6, 7, 12, 405, 1400) or 1300 <= kind < 1308 else "train")


def chain(tracks, stops, lines, cls):
    """As _chain(); once more with more tracks around the stops where the way is odd."""
    hops, odd = _chain(tracks, stops, lines, cls, frozenset())
    return _chain(tracks, stops, lines, cls, odd)[0] if odd else hops


def _chain(tracks, stops, lines, cls, wide):
    """The track of a whole trip. stops: [(key, x, y, sure)], lines: per hop the flags of the line's own edges
    (tracks.flags) with a name for it. Returns per hop (points, edge, metres along, direction at its start,
    the same at its end) or None where there is no way; and the stops at the ends of odd ones."""
    n = len(stops)
    places = [tracks.around(*s[:3], cls, s[3], i in wide) for i, s in enumerate(stops)]
    at = [(s[1], s[2]) for s in stops]
    hops, odd = [None] * (n - 1), set()
    k = 0
    while k < n - 1:
        if not places[k]:
            k += 1
            continue
        cost = np.repeat([p[2] for p in places[k]], 2)
        came, begin = [], k
        while k < n - 1 and places[k + 1]:
            name, line = lines[k]
            key = (stops[k][0], stops[k + 1][0], name, cls, k in wide, k + 1 in wide)
            m = tracks.costs.get(key)
            if m is None:
                m = tracks.costs[key] = tracks.matrix(places[k:k + 2], line, cls, at[k:k + 2])
            if came:  # leaves as it came, or turns round
                turned = cost.reshape(-1, 2)[:, ::-1].ravel() + TURN_AT_STOP
                leave = np.where(turned < cost, np.arange(len(cost)) ^ 1, np.arange(len(cost)))
                cost = np.minimum(cost, turned)
            else:
                leave = np.arange(len(cost))
            total = cost[:, None] + m
            by = total.argmin(0)
            new = total[by, np.arange(total.shape[1])]
            if not np.isfinite(new).any():
                odd |= {k, k + 1}
                break
            came.append((leave, by, m))
            cost = new + np.repeat([p[2] for p in places[k + 1]], 2)
            k += 1
        # back along the best chain
        if came:
            end = int(cost.argmin())
            for q in range(k - 1, begin - 1, -1):
                leave, by, m = came[q - begin]
                start = int(by[end])
                if m[start, end] > ODD * math.dist(*at[q:q + 2]) + ODD_MORE:
                    odd |= {q, q + 1}
                a, b = places[q][start >> 1], places[q + 1][end >> 1]
                name, line = lines[q]
                key = (stops[q][0], stops[q + 1][0], name, cls, q in wide, q + 1 in wide, start, end)
                if key not in tracks.ways:
                    pts = tracks.path(a, start & 1, places[q + 1], (b, end & 1), line, cls, at[q:q + 2])
                    tracks.ways[key] = (pts, (a[0], a[1], not start & 1), (b[0], b[1], not end & 1))
                hops[q] = tracks.ways[key]
                end = int(leave[start])
        else:
            k += 1
    return hops, frozenset(odd)
