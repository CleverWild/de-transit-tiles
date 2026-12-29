#!/usr/bin/env python3
"""Cuts the filtered map of Germany into the blocks that have stops.

    python build/blocks.py work/ streets.osm.pbf blocks/

Writes blocks/<i>_<j>.osm.pbf and prints their names as JSON for the workflow. Needs osmium-tool.
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid  # noqa: E402

MARGIN = (0.15, 0.22)  # degrees: what streets.py and shapes.py read around a block, and a little more
AT_ONCE = 6  # each keeps its own tables in memory
EMPTY = 20_000  # bytes: a block of a neighbour country that only touches the border


def main():
    work, pbf, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    net = np.load(os.path.join(work, "net.npz"))
    lat, lon = net["lat"], net["lon"]
    s, w, n, e = grid.AREA
    here = (lat >= s) & (lat < n) & (lon >= w) & (lon < e)
    blocks = sorted(set(zip(*(x.tolist() for x in grid.tiles(lat[here], lon[here], grid.BLOCK)))))
    for k in range(0, len(blocks), AT_ONCE):
        config = {"directory": out, "extracts": [
            {"output": f"{i}_{j}.osm.pbf", "bbox": [round(x, 3) for x in (
                j * grid.BLOCK[1] - MARGIN[1], i * grid.BLOCK[0] - MARGIN[0],
                (j + 1) * grid.BLOCK[1] + MARGIN[1], (i + 1) * grid.BLOCK[0] + MARGIN[0])]}
            for i, j in blocks[k:k + AT_ONCE]]}
        path = os.path.join(out, "config.json")
        with open(path, "w") as f:
            json.dump(config, f)
        subprocess.run(["osmium", "extract", "--no-progress", "--overwrite", "-c", path, pbf], check=True, stdout=sys.stderr)
        os.remove(path)
    names = []
    for i, j in blocks:
        path = os.path.join(out, f"{i}_{j}.osm.pbf")
        if os.path.getsize(path) < EMPTY:
            os.remove(path)
        else:
            names.append(f"{i}_{j}")
            print(names[-1], f"{os.path.getsize(path) / 1e6:.0f} MB", file=sys.stderr)
    print(json.dumps(names))


if __name__ == "__main__":
    main()
