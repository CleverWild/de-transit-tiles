"""How high the streets are, from Mapterhorn (terrain without houses and trees, measured by laser for all of
Germany), one height per about 12 m.

Bridges, tunnels, stairs and ramps do not follow the ground, which is all that was measured: an underpass
is as high there as the platforms above it. How far they lead up is known from the map: the number of
steps, the incline. So the heights around them are those that fit best to all of that together (_settle).
"""
import io
import math
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

URL = os.environ.get("TERRAIN", "https://tiles.mapterhorn.com/{z}/{x}/{y}.webp")
ZOOM, SIZE = 12, 512
STEP = 12.0  # m between the heights looked at along a street
BUMP = 1.0  # m: less than that up and down again along a street is no climb
TREAD = 0.165  # m up per step
STAIR = 0.5  # m up per m of stairs whose steps nobody has counted
RAMP = 150.0  # m: on longer ways an incline is only the steepest part
GROUND = 0.7  # m that the ground may be off where something is built into it

# also in the index (pack.py): what the way up and down counts for
CLIMB, EASE, BEST, STEEPEST, STAIRS = 8.3, 3.5, 0.05, 0.3, (1.5, 6.0, 4.0)


def _fetch(x, y):
    from PIL import Image
    url = URL.format(z=ZOOM, x=x, y=y)
    for wait in (2, 10, 30, 60, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "de-transit-tiles/1.0"}), timeout=60) as r:
                a = np.asarray(Image.open(io.BytesIO(r.read())).convert("RGB")).astype(np.float32)
            return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
        except (urllib.error.URLError, OSError) as e:
            if getattr(e, "code", 0) == 404:
                return np.zeros((SIZE, SIZE), dtype=np.float32)  # the sea
            if wait is None:
                raise
            time.sleep(wait)


def ground(lat, lon):
    """Heights in m, between the four next to each place."""
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    n = 2**ZOOM * SIZE
    x = (lon + 180) / 360 * n - 0.5
    y = (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    corners = [(x0 + i, y0 + j, (fx if i else 1 - fx) * (fy if j else 1 - fy)) for i in (0, 1) for j in (0, 1)]
    keys = [(a // SIZE) * 2**ZOOM + b // SIZE for a, b, _ in corners]
    need = np.unique(np.concatenate(keys)).tolist()
    out = np.zeros(len(x))
    pool = ThreadPoolExecutor(8)
    some = 64  # tiles at once in memory
    for k in range(0, len(need), some):
        for key, tile in zip(need[k:k + some], pool.map(lambda key: _fetch(key >> ZOOM, key & 2**ZOOM - 1), need[k:k + some])):
            for (a, b, share), at in zip(corners, keys):
                m = np.flatnonzero(at == key)
                out[m] += share[m] * tile[b[m] % SIZE, a[m] % SIZE]
    pool.shutdown()
    return out


def lift(tags, length):
    """What the map says of a way that does not follow the ground: (m it leads up from its beginning to its
    end, how far that may be off, whether that is known), None for an ordinary one. +-: which way is up."""
    stairs = tags.get("highway") == "steps"
    apart = "tunnel" in tags or "bridge" in tags
    incline = tags.get("incline", "").replace(",", ".").strip()
    share = None
    if m := re.fullmatch(r"([+-]?[\d.]+) ?(%|°)", incline):
        try:
            share = float(m[1]) / 100 if m[2] == "%" else math.tan(math.radians(min(60.0, float(m[1]))))
        except ValueError:
            pass
    sign = {"up": 1, "down": -1}.get(incline, 0) or (0 if share is None else (share > 0) - (share < 0))
    if stairs:
        try:
            n = int(tags.get("step_count", ""))
        except ValueError:
            n = 0
        rise = n * TREAD if 0 < n < 1000 else length * STAIR
        return sign * rise, 0.1 * rise + 0.1 if n else 0.4 * rise + 0.1, sign != 0, rise
    if share is not None and abs(share) < 0.3 and length < RAMP:
        return share * length, 0.015 * length + 0.1, True, 0.0
    return (0.0, 0.03 * length + 0.1, True, 0.0) if apart else None


def _settle(edges, height):
    """Heights of the places on bridges, in tunnels, and at stairs and ramps. Where ordinary streets begin
    the ground is right, but it is only known for what is around there, too."""
    on_ground = {n for e in edges if not e[-1] for n in e[:2]}
    under, over = ({n for e in edges if e[-1] and e[-1][1] == k for n in e[:2]} for k in ("tunnel", "bridge"))
    ties = []
    for a, b, length, *_, up in edges:
        if not up:
            continue
        (rise, off, known, size), _kind, whole = up
        part = length / whole if whole else 1.0
        if not known:  # which end is up? the one that is not in the tunnel, or the one on the bridge
            side = ((a in under) - (b in under)) or ((b in over) - (a in over))
            if not side:
                continue
            rise = side * size
        ties.append((a, b, rise * part, off * part + 0.05))
    if not ties:
        return
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    at = {n: k for k, n in enumerate(sorted({n for t in ties for n in t[:2]}))}
    who = np.array(list(at))
    hold = np.array([1 / GROUND**2 if n in on_ground else 1e-4 for n in at])
    a, b = (np.array([at[t[k]] for t in ties]) for k in (0, 1))
    rise, w = np.array([t[2] for t in ties]), np.array([t[3] for t in ties]) ** -2.0
    n, k = len(at), np.arange(len(at))
    for last in (False, False, True):
        right = hold * height[who] + np.bincount(b, w * rise, n) - np.bincount(a, w * rise, n)
        left = coo_matrix((np.concatenate([hold, w, w, -w, -w]), (np.concatenate([k, a, b, a, b]), np.concatenate([k, a, b, b, a]))), shape=(n, n))
        h = spsolve(left.tocsc(), right)
        # what does not go with the ground at all is a mistake in the map: up and down mixed up, mostly
        moved = np.abs(h - height[who]) * (hold > 1e-3)
        wrong = np.maximum(moved[a], moved[b]) > 3 * GROUND
        if last or not wrong.any():
            break
        w = np.where(wrong, 1e-4, w)
    height[who] = h


def climb(h):
    """m up along these heights, without bumps."""
    up, low, high = 0.0, h[0], h[0]  # high: the top since the lowest place
    for x in h[1:]:
        if x > high:
            high = x
        elif high - x >= BUMP:
            if high - low >= BUMP:
                up += high - low
            low = high = x
        if x < low:
            low = high = x
    return up + (high - low if high - low >= BUMP else 0.0)


def along(nodes, edges, dist):
    """(height of each node, for each edge the m it climbs from its first end to the other beyond the
    difference between the two, the same both ways). edges: (a, b, length, kind, points, …, what lift() said of its way,
    with that it is a tunnel or a bridge and the length of all of it, or None)."""
    if not edges:
        return [], []
    lat, lon, first = [p[0] for p in nodes], [p[1] for p in nodes], []
    for a, b, length, _kind, pts, *_r, up in edges:
        first.append(len(lat))
        if up:
            continue
        n = int(length // STEP)
        if n < 1:
            continue
        legs = [dist(*p, *q) for p, q in zip(pts, pts[1:])]
        whole, k, gone = sum(legs), 0, 0.0
        for i in range(1, n + 1):
            x = whole * i / (n + 1)
            while k < len(legs) - 1 and gone + legs[k] < x:
                gone += legs[k]
                k += 1
            t = (x - gone) / legs[k] if legs[k] else 0.0
            p, q = pts[k], pts[k + 1]
            lat.append(p[0] + t * (q[0] - p[0]))
            lon.append(p[1] + t * (q[1] - p[1]))
    first.append(len(lat))
    h = ground(lat, lon)
    height = h[:len(nodes)].copy()
    _settle(edges, height)
    extra = []
    for (a, b, *_), i, j in zip(edges, first, first[1:]):
        rise = height[b] - height[a]
        extra.append(max(0.0, climb([height[a], *h[i:j], height[b]]) - max(0.0, rise)) if j > i else 0.0)
    return height, extra


def effort(length, up, down, stairs=False):
    """m on flat ground that take as long: each m up like CLIMB m (Naismith), gently down is up to a sixth
    faster, steeply down slower again (Tobler). On stairs it is the height that takes the time (Fruin)."""
    if stairs:
        return max(STAIRS[0] * length, STAIRS[1] * up + STAIRS[2] * down)
    if not up and not down or not length:
        return length
    steep = min(STEEPEST, (up + down) / length)
    return length + CLIMB * up + length * down / (up + down) * (math.exp(EASE * (abs(steep - BEST) - BEST)) - 1)
