#!/usr/bin/env python3
"""Looks for the ways that are still missing once all blocks are done, on a map that goes further (europe.sh).

    python build/fill.py work/ far-road.osm.pbf

Adds them to work/{cell,rail}/*.l (shapes.py) and says what is left. Needs osmium-tool: the map is cut into parts
around the hops first, as it is too large to be read at once.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import far  # noqa: E402
import rest  # noqa: E402
import shapes  # noqa: E402
import tilefile  # noqa: E402

KINDS = {"hop": "v", "hn": "v", "hlat": "d", "hlon": "d", "hs": "v", "he": "v", "pk": "d", "pla": "d", "plo": "d", "pbay": "v",
         "klat": "d", "klon": "d", "col": "s", "pcol": "v"}


PART = 2.0, 3.0  # degrees: hops whose middle is in the same square are looked for together, long ones
FAR_PART = 6.0, 9.0  # in larger ones
ROADS = "motorway,trunk,primary,secondary,tertiary,motorway_link,trunk_link,primary_link,secondary_link,tertiary_link," \
    "unclassified,residential,living_street,service,road,busway,bus_guideway,pedestrian,track"


def parts_of(hops, lat, lon):
    out = defaultdict(list)
    for x in hops:
        _, a, b = x
        long = math.hypot(lat[a] - lat[b], (lon[a] - lon[b]) * 0.63) > rest.LONG
        h, w = FAR_PART if long else PART
        out[long, math.floor((lat[a] + lat[b]) / 2 / h), math.floor((lon[a] + lon[b]) / 2 / w)].append(x)
    return list(out.values())


def cut(pbf, parts, lat, lon, folder):
    """A map for each part."""
    osmium = lambda *a: subprocess.run(["osmium", *a, "--no-progress", "--overwrite"], check=True)  # noqa: E731
    road, small = os.path.join(folder, "road.osm.pbf"), os.path.join(folder, "small.osm.pbf")
    osmium("tags-filter", "-o", road, pbf, f"w/highway={ROADS}", "w/route=ferry")
    osmium("renumber", "-o", small, road)  # the tables for cutting are as long as the highest number
    os.remove(road)
    extracts = []
    for k, hops in enumerate(parts):
        near, wide = rest._squares([x[1:] for x in hops], lat, lon)
        # one set of small squares: where polygons lie over each other, osmium takes it for a hole
        n = [round(c / f) for c, f in zip(far.COARSE, far.FINE)]
        near |= {(i * n[0] + a, j * n[1] + b) for i, j in wide for a in range(n[0]) for b in range(n[1])}
        area = far.squares(near, far.FINE)
        extracts.append({"output": f"{k}.osm.pbf", "multipolygon": area})
    config = os.path.join(folder, "config.json")
    for k in range(0, len(extracts), 40):
        with open(config, "w") as f:
            json.dump({"directory": folder, "extracts": extracts[k:k + 40]}, f)
        osmium("extract", "-s", "complete_ways", "-c", config, small)
    os.remove(small)


def look(args):
    pbf, hops, lat, lon = args
    out = rest.ways(pbf, hops, lat, lon, lambda *x: None)
    os.remove(pbf)
    return out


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
                    missing[shapes.net_of(ptype[p]), pst[off[p] + k], pst[off[p] + k + 1]].append((path, at + k - pos))
                    files[path] = a
            at += n
    log(f"{sum(map(len, missing.values()))} of {hops} hops have no way")
    parts, found = parts_of(sorted(x for x in missing if x[0]), lat, lon), {}
    with tempfile.TemporaryDirectory(dir=work) as folder:
        cut(pbf, parts, lat, lon, folder)
        maps = [os.path.join(folder, f"{k}.osm.pbf") for k in range(len(parts))]
        log(f"{len(maps)} parts of the map, {sum(map(os.path.getsize, maps)) / 1e6:.0f} MB, the largest {max(map(os.path.getsize, maps), default=0) / 1e6:.0f}")
        # the large ones first; a new process for each gives the memory back
        todo = sorted(((m, x, lat, lon) for m, x in zip(maps, parts)), key=lambda t: -os.path.getsize(t[0]))
        with ProcessPoolExecutor(3, mp_context=get_context("spawn"), max_tasks_per_child=1) as pool:
            for more in pool.map(look, todo):
                found.update(more)
    log(f"{len(found)} of {sum(map(len, parts))} different ones found")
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
    for x in sorted((x for x in missing if x not in found), key=lambda x: -len(missing[x]))[:20]:
        print("  ", x[0] or "air", *(f"{lat[k]:.4f},{lon[k]:.4f}" for k in x[1:]), len(missing[x]))


if __name__ == "__main__":
    main()
