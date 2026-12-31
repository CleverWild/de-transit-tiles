#!/usr/bin/env python3
"""Looks for the ways that are still missing once all blocks are done, on a map that goes further (europe.sh).

    python build/fill.py work/ far-road.osm.pbf

Adds them to work/cell/*.l (shapes.py) and says what is left.
"""
import os
import sys
import time
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rest  # noqa: E402
import shapes  # noqa: E402
import tilefile  # noqa: E402

KINDS = {"hop": "v", "hn": "v", "hlat": "d", "hlon": "d", "hs": "v", "he": "v", "pk": "d", "pla": "d", "plo": "d", "pbay": "v",
         "klat": "d", "klon": "d", "col": "s", "pcol": "v"}


def main():
    work, pbf = sys.argv[1:3]
    t0 = time.time()
    log = lambda *x: print(*x, f" ({time.time() - t0:.0f}s)", flush=True)  # noqa: E731
    net = dict(np.load(os.path.join(work, "net.npz")))
    lat, lon, off, pst, ptype = (net[k].tolist() for k in ("lat", "lon", "pat_off", "pat_stops", "pat_type"))
    tiles = defaultdict(list)
    for layer, i, j, p, pos, n in zip(*(net["piece_" + k].tolist() for k in ("layer", "ti", "tj", "pid", "pos", "len"))):
        tiles["rail" if layer else "cell", i, j].append((p, pos, n))
    missing, files, hops = defaultdict(list), {}, 0
    for (folder, i, j), ps in tiles.items():
        path = os.path.join(work, folder, f"{i}_{j}.l")
        # nothing of the block was in the map of Germany
        a = tilefile.unpack(open(path, "rb").read())[0] if os.path.exists(path) else {
            **{k: [] for k in KINDS}, "hop": [0] * sum(n for *_, n in ps), "col": [""], "pcol": [0] * len(ps)}
        at = 0
        for p, pos, n in ps:
            last = off[p + 1] - off[p] - 1
            for k in range(pos, min(pos + n, last)):
                hops += 1
                if not a["hop"][at + k - pos]:
                    missing[shapes.net_of(ptype[p], folder), pst[off[p] + k], pst[off[p] + k + 1]].append((path, at + k - pos))
                    files[path] = a
            at += n
    log(f"{sum(map(len, missing.values()))} of {hops} hops have no way")
    found = rest.ways(pbf, sorted(x for x in missing if x[0] in ("road", "water")), lat, lon, log)
    new = defaultdict(list)
    for x, way in found.items():
        for path, k in missing[x]:
            new[path].append((k, way))
    for path, more in new.items():
        a = {k: list(v) for k, v in files[path].items()}
        no = {}
        for k, way in more:
            if way not in no:
                no[way] = len(a["hn"]) + 1
                a["hn"].append(len(way[0]))
                lats, lons = zip(*way[0])
                a["hlat"] += lats
                a["hlon"] += lons
                a["hs"].append(way[1])
                a["he"].append(way[2])
            a["hop"][k] = no[way]
        with open(path, "wb") as f:
            f.write(tilefile.pack({k: (KINDS[k], v) for k, v in a.items()}))
    left = defaultdict(int)
    for x, at in missing.items():
        if x not in found:
            left[x[0]] += len(at)
    log(f"still without: {dict(left)}")


if __name__ == "__main__":
    main()
