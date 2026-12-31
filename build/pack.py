#!/usr/bin/env python3
"""Puts the tiles of all steps together into the site.

    python build/pack.py work/ site/

  index.json                     version, days, sizes and lists of the tiles that exist;
                                 walk: what kinds of ways and crossings count for (walking.py), and climbs (heights.effort)
  <version>/cell/<i>_<j>.bin     timetable + walks between stops + the street tiles of the cell:
                                 si, sj (tile), sh (4 bytes each: what the tile's address ends with)
  <version>/rail/<i>_<j>.bin     timetable + walks of trains
  <version>/{cell,rail}/<i>_<j>.line   the ways of the lines (only needed to draw)
  street/<i>_<j>.bin             streets; ask for it with ?<hash>, so that a changed tile is a new address

Numbers of stops and patterns only fit within one version.
"""
import hashlib
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid  # noqa: E402
import heights  # noqa: E402
import tilefile  # noqa: E402
import walking  # noqa: E402


def main():
    work, site = sys.argv[1:3]
    read = lambda *p: open(os.path.join(work, *p), "rb").read()  # noqa: E731
    names = lambda d: [x for x in sorted(os.listdir(os.path.join(work, d)))] if os.path.isdir(os.path.join(work, d)) else []  # noqa: E731
    meta = json.loads(read("meta.json"))

    os.makedirs(os.path.join(site, "street"), exist_ok=True)
    streets, size = defaultdict(list), defaultdict(int)
    per = [round(grid.CELL[k] / grid.STREET[k]) for k in (0, 1)]
    for x in names("street"):
        i, j = map(int, x[:-4].split("_"))
        blob = read("street", x)
        streets[i // per[0], j // per[1]].append((i, j, hashlib.sha256(blob).digest()[:4]))
        size["street"] += len(blob)
        with open(os.path.join(site, "street", x), "wb") as f:
            f.write(blob)

    out, lists, version = {}, {}, hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    for layer in ("cell", "rail"):
        have = defaultdict(dict)
        for x in names(layer):
            key, ext = x.rsplit(".", 1)
            have[tuple(map(int, key.split("_")))][ext] = x
        if layer == "cell":
            for t in streets:
                have.setdefault(t, {})
        for (i, j), files in sorted(have.items()):
            parts = [read(layer, files[e]) for e in "tf" if e in files]
            if layer == "cell" and (st := sorted(streets.get((i, j), ()))):
                parts.append(tilefile.pack({"si": ("d", [s[0] for s in st]), "sj": ("d", [s[1] for s in st]), "sh": ("b", list(b"".join(s[2] for s in st)))}))
            if not parts:
                continue
            out[layer, f"{i}_{j}.bin"] = tilefile.join(parts)
            lists.setdefault(layer, defaultdict(list))[i].append(j)
            if "l" in files:
                out[layer, f"{i}_{j}.line"] = read(layer, files["l"])
    for key in sorted(out):
        version.update(out[key])
        size[key[0] + key[1][key[1].index("."):]] += len(out[key])
    v = version.hexdigest()[:12]
    for (layer, name), blob in out.items():
        os.makedirs(os.path.join(site, v, layer), exist_ok=True)
        with open(os.path.join(site, v, layer, name), "wb") as f:
            f.write(blob)
    index = {"version": v, "day0": meta["day0"], "ndays": meta["ndays"], "svc_bytes": meta["svc_bytes"],
             "size": {"cell": grid.CELL, "rail": grid.RAIL, "street": grid.STREET},
             "walk": {"codes": walking.CODES, "kinds": walking.KINDS, "crossings": walking.penalties(),
                      "climb": {"up": heights.CLIMB, "ease": heights.EASE, "best": heights.BEST, "steepest": heights.STEEPEST, "stairs": heights.STAIRS}},
             **{k: {str(i): js for i, js in t.items()} for k, t in lists.items()},
             "attribution": "Fahrplan: gtfs.de / DELFI, CC BY-SA 4.0. Straßen, Linienverlauf: © OpenStreetMap-Mitwirkende, ODbL. Höhen: Mapterhorn (mapterhorn.com/attribution)"}
    with open(os.path.join(site, "index.json"), "w") as f:
        json.dump(index, f, separators=(",", ":"))
    print(f"version {v}: {sum(len(js) for t in lists.values() for js in t.values())} timetable tiles, {len(names('street'))} street tiles;",
          ", ".join(f"{k} {n / 1e6:.1f} MB" for k, n in sorted(size.items())), f"in all {sum(size.values()) / 1e6:.0f} MB")
    if sum(size.values()) > 950e6:
        raise SystemExit("too large for GitHub Pages (1 GB)")


if __name__ == "__main__":
    main()
