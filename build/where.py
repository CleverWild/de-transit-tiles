"""Where a way leads, if not along the street: `where` in the street tiles.

  0 a street, or nothing known   1 underground   2 on a bridge   3 inside or through a building

Levels and layers alone do not say that something is underground: platforms in a cutting and squares below
a bridge have them, too, with the sky above. So a platform is underground where the track beside it is in a
tunnel, and other ways where the map says so or where they have a roof as well.
"""
import math
from collections import defaultdict

STREET, UNDER, BRIDGE, INDOORS = range(4)
BESIDE = 15.0  # m from the edge of a platform to the middle of its track
OTHER = 6.0  # m: a track on another layer counts as that much further away
STEP = 5.0  # m between the places looked at along a track
CELL = 0.0005  # degrees
TRACKS = {"rail", "subway", "light_rail", "tram", "narrow_gauge", "monorail", "funicular"}


def _said(tags, key):
    return tags.get(key, "no") != "no"


def _numbers(text):
    try:
        return [float(x) for x in text.replace(",", ";").split(";") if x.strip()]
    except ValueError:
        return []  # a range or a name


def below(tags):
    """Does the map put all of it below the ground floor? The level tells more than the layer."""
    levels, layers = _numbers(tags.get("level", "")), _numbers(tags.get("layer", ""))
    return max(levels) <= -1 if levels else bool(layers) and max(layers) < 0


def of(tags, platform=False, tunnel=False):
    """Where a way leads; tunnel: the track beside this platform is in one."""
    passage = tags.get("tunnel") == "building_passage"
    roof = _said(tags, "indoor") or tags.get("covered") == "yes" or tags.get("highway") == "corridor"
    if _said(tags, "tunnel") and not passage or tags.get("location") == "underground":
        return UNDER
    if below(tags) and (platform and tunnel or roof and not (platform and not tunnel)):
        return UNDER
    if _said(tags, "bridge"):
        return BRIDGE
    return INDOORS if passage or _said(tags, "indoor") or tags.get("highway") == "corridor" else STREET


class Tracks:
    """Which tracks are in a tunnel."""

    def __init__(self, dist):
        self.dist, self.at = dist, defaultdict(list)

    def add(self, tags, pts):
        if tags.get("railway") not in TRACKS:
            return
        inside = _said(tags, "tunnel") or tags.get("covered") == "yes"
        for (_, a, b), (_, c, d) in zip(pts, pts[1:]):
            n = max(1, math.ceil(self.dist(a, b, c, d) / STEP))
            for k in range(n + 1):
                x, y = a + (c - a) * k / n, b + (d - b) * k / n
                self.at[int(x // CELL), int(y // CELL)].append((x, y, inside, tags.get("layer", "0")))

    def tunnel(self, tags, pts):
        """Is the track beside this platform in a tunnel, at most of its points that have one?"""
        layer, votes = tags.get("layer", "0"), 0
        for _, a, b in pts:
            best = BESIDE, None
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    for x, y, inside, on in self.at.get((int(a // CELL) + i, int(b // CELL) + j), ()):
                        best = min(best, (self.dist(a, b, x, y) + (0 if on == layer else OTHER), inside), key=lambda t: t[0])
            votes += 0 if best[1] is None else 1 if best[1] else -1
        return votes > 0
