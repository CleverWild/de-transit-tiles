"""What a walk prefers: kinds of ways, kinds of crossings, and what each counts for.

A walk is chosen by its length weighted with KINDS plus a penalty per crossing. The penalties are in
metres one would rather walk than cross there: they stand for the risk of the place and of having to
wait, not for time. How long a walk takes only depends on its real length.

The tiles only say what is there; a planner may weigh it differently without new tiles. The weights here
are for the walks between stops and the default in index.json (`walk`; `codes` counts up when the codes
change their meaning).

Kinds of an edge (`kind` in the street tiles):
  0 for people on foot   1 steps   2 platform   3 cycleway not signed for people on foot
  4 + 4 * (level - 1) + sidewalk   a road
     level     1 quiet   2 tertiary   3 secondary   4 primary and larger   5 smaller than quiet: driveways, tracks
     sidewalk  0 has one   1 unknown   2 has none   3 is a way of its own next to the road
A sidewalk that is only a tag of its road costs a little more than one that is a way of its own: where
both lead on, the walk stays on the way for people.
Side of the sidewalk that is a tag of its road (`side`): 1 left + 2 right, from node a to b; 0 for none or unknown
Crossing at an end of an edge (`ca`, `cb`): type + 8 * level + 64 * island; 0 for none
  type   1 signals   2 marked (zebra)   3 unmarked crossing place   4 no crossing known here
         5 railway   6 tram
  level  1 quiet road   2 tertiary   3 secondary   4 primary and larger
  island 1 if there is a refuge in the middle
A crossing has the road's node in its middle: each edge on its way through counts half of it.
"""
CODES = 2
WAY, STEPS, PLATFORM, CYCLEWAY, ROAD = range(5)
SIDEWALK, UNSAID, NONE, SEPARATE = range(4)
SIGNALS, MARKED, UNMARKED, UNKNOWN, RAIL, TRAM = range(1, 7)
KINDS = [1.0, 1.0, 1.0, 1.15,
         1.1, 1.15, 1.15, 2.0,
         1.25, 1.4, 2.0, 2.0,
         1.25, 1.4, 2.0, 2.0,
         1.25, 1.4, 2.0, 2.0,
         1.1, 1.15, 1.15, 2.0]

QUIET_ROADS = {"residential", "service", "unclassified", "track", "road"}
SMALL = {"service", "track"}
SMALLEST = 5  # among the kinds; to cross them is like crossing a quiet road
LEVEL = {**{h: 1 for h in QUIET_ROADS}, "tertiary": 2, "secondary": 3, "primary": 4, "trunk": 4, "motorway": 4}
LEVEL.update({f"{h}_link": n for h, n in list(LEVEL.items()) if n > 1})
PENALTY = {SIGNALS: (35, 35, 35, 35), MARKED: (5, 5, 10, 20), UNMARKED: (0, 15, 40, 90), UNKNOWN: (0, 25, 70, 160)}
ISLAND = 0.5  # of the penalty of a crossing without signals: one direction at a time
RAILWAY = {RAIL: 60, TRAM: 15}
SIDES = ("sidewalk", "sidewalk:both", "sidewalk:left", "sidewalk:right")


def code(kind, level=0, island=False):
    return kind + 8 * level + 64 * bool(island)


def penalties():
    """Metres by code."""
    out = {code(k): float(m) for k, m in RAILWAY.items()}
    for kind, by_level in PENALTY.items():
        for n, m in enumerate(by_level, 1):
            out[code(kind, n)] = float(m)
            out[code(kind, n, True)] = m * (1 if kind == SIGNALS else ISLAND)
    return out


def way(tags, steps, platform):
    """(kind, level of the road or 0, sides with a sidewalk) of a way."""
    hw = tags.get("highway")
    if steps or platform:
        return STEPS if steps else PLATFORM, 0, 0
    if hw == "cycleway":
        return (WAY if tags.get("foot") in ("yes", "designated", "permissive") else CYCLEWAY), 0, 0
    level = LEVEL.get(hw, 0)
    if not level:
        return WAY, 0, 0
    side = {tags[k] for k in SIDES if k in tags}
    if side & {"both", "left", "right", "yes"}:
        walk = SIDEWALK
    elif "separate" in side or tags.get("foot") == "use_sidepath":
        walk = SEPARATE
    else:
        walk = NONE if side & {"no", "none"} else UNSAID
    size = SMALLEST if hw in SMALL else level
    return ROAD + 4 * (size - 1) + walk, level, sides(tags) if walk == SIDEWALK else 0


def sides(tags):
    has = lambda s: tags.get("sidewalk") in (s, "both", "yes") or "yes" in (tags.get(f"sidewalk:{s}"), tags.get("sidewalk:both"))  # noqa: E731
    return has("left") + 2 * has("right")


def turned(side):
    """The same for the way in the other direction."""
    return (side >> 1) + 2 * (side & 1)


def crossing(tags):
    """(type, island) of a node on a road or of a way across one, or None."""
    kind, marks = tags.get("crossing"), tags.get("crossing:markings")
    if kind == "no":
        return None
    here = tags.get("highway") == "crossing" or "crossing" in (tags.get("footway"), tags.get("path"), tags.get("cycleway"))
    island = tags.get("crossing:island") == "yes"
    if tags.get("highway") == "traffic_signals" or (here and (kind == "traffic_signals" or tags.get("crossing:signals") == "yes")):
        return SIGNALS, island
    if not here:
        return None
    # drivers have to stop at a zebra, not at dashes or a coloured surface
    zebra = "zebra" in (kind, tags.get("crossing_ref")) or "zebra" in (marks or "")
    if marks != "no" and (zebra or (marks in (None, "yes") and (kind in ("uncontrolled", "marked") or (marks and kind is None)))):
        return MARKED, island
    return UNMARKED, island


class Crossings:
    """Where people cross roads and tracks, by node."""
    BESIDE = 30.0  # m: a road's crossing this close to a junction is the one used there

    def __init__(self):
        self.at = {}  # node -> (type, island)
        self.beside = {}  # node of a road -> the same, of the crossing next to it
        self.rail = {}  # node -> code
        self.level = {}  # node -> level of the largest road through it

    def node(self, ref, tags):
        r = tags.get("railway")
        if r in ("level_crossing", "crossing"):
            self.rail[ref] = code(RAIL)
        elif r in ("tram_level_crossing", "tram_crossing"):
            self.rail[ref] = code(TRAM)
        c = crossing(tags)
        if c:
            self.at[ref] = c

    def across(self, refs, tags):
        """A way tagged as a crossing: its type is that of the roads it crosses."""
        c = crossing(tags)
        for ref in refs if c else ():
            if ref not in self.at or c[0] < self.at[ref][0]:
                self.at[ref] = c

    def road(self, pts, level, dist):
        for p in pts:
            self.level[p[0]] = max(self.level.get(p[0], 0), level)
        along = [0.0]
        for p, q in zip(pts, pts[1:]):
            along.append(along[-1] + dist(*p[1:], *q[1:]))
        for i, p in enumerate(pts):
            c = self.at.get(p[0])
            if not c:
                continue
            for step in (-1, 1):
                k = i + step
                while 0 <= k < len(pts) and abs(along[k] - along[i]) <= self.BESIDE:
                    ref = pts[k][0]
                    if ref not in self.beside or c[0] < self.beside[ref][0]:
                        self.beside[ref] = c
                    k += step

    def of(self, ref, level):
        """What someone crosses who comes to a node on a way of some level (0: not a road)."""
        if ref in self.rail:
            return self.rail[ref]
        big = self.level.get(ref, 0)
        if level >= big:
            return 0
        kind, island = self.at.get(ref) or (level and self.beside.get(ref)) or (UNKNOWN, False)
        return 0 if big == 1 and kind in (UNMARKED, UNKNOWN) else code(kind, big, island)
