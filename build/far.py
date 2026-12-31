#!/usr/bin/env python3
"""Which parts of the map of Europe the lines need that leave Germany or their block of the map.

    python build/far.py work/ germany.poly far/

The timetable goes as far as London and Kyiv, the blocks end at the border. Writes far/config.json for
`osmium extract` with these areas:
  rail   where trains may run between their stops
  road   the same for buses that go far: only main roads are kept there
  near   around stops outside Germany and those of buses that go far: all roads
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grid  # noqa: E402

COARSE = (0.25, 0.4)  # degrees: size of the squares the areas are made of
FINE = (0.05, 0.08)
WIDTH = 0.3, 0.15  # degrees around the straight line between two stops, and as a part of its length
BUS_TYPES = {3, 11, *range(200, 210), *range(700, 717), 800, 4, *range(1000, 1022), 1200}


def read_poly(path):
    """Rings [(lon, lat)] of a polygon file; those with "!" are holes."""
    rings, ring, hole = [], None, False
    for line in open(path).read().split("\n")[1:]:
        x = line.split()
        if not x:
            continue
        if ring is None:
            if x[0] == "END":
                break
            ring, hole = [], x[0].startswith("!")
        elif x[0] == "END":
            rings.append((np.array(ring), hole))
            ring = None
        else:
            ring.append((float(x[0]), float(x[1])))
    return rings


def within(rings, lon, lat):
    out = np.zeros(len(lon), bool)
    for ring, hole in rings:
        x1, y1 = ring.T
        x2, y2 = np.roll(ring, -1, 0).T
        odd = np.zeros(len(lon), bool)
        for a, b, c, d in zip(x1, y1, x2, y2):
            if b != d:
                odd ^= ((lat < b) != (lat < d)) & (lon < (c - a) * (lat - b) / (d - b) + a)
        out = out & ~odd if hole else out | odd
    return out


def squares(cells, size):
    """Rectangles of a set of squares, joined along each row."""
    out, cells = [], sorted(cells)
    k = 0
    while k < len(cells):
        i, j = cells[k]
        n = 1
        while k + n < len(cells) and cells[k + n] == (i, j + n):
            n += 1
        s, w, t, e = i * size[0], j * size[1], (i + 1) * size[0], (j + n) * size[1]
        out.append([[[round(x, 4), round(y, 4)] for x, y in ((w, s), (e, s), (e, t), (w, t), (w, s))]])
        k += n
    return out


def along(hops, lat, lon):
    """The coarse squares around the straight lines between stops."""
    out = set()
    for a, b in hops:
        k = math.cos(math.radians((lat[a] + lat[b]) / 2))
        d = math.hypot(lat[a] - lat[b], (lon[a] - lon[b]) * k)
        r = WIDTH[0] + WIDTH[1] * d
        n = max(1, math.ceil(d / 0.2))
        for t in range(n + 1):
            y, x = (p[a] + (p[b] - p[a]) * t / n for p in (lat, lon))
            for i in range(math.floor((y - r) / COARSE[0]), math.floor((y + r) / COARSE[0]) + 1):
                for j in range(math.floor((x - r / k) / COARSE[1]), math.floor((x + r / k) / COARSE[1]) + 1):
                    out.add((i, j))
    return out


def main():
    work, poly, out = sys.argv[1:4]
    net = np.load(os.path.join(work, "net.npz"))
    lat, lon, off, pst = net["lat"], net["lon"], net["pat_off"], net["pat_stops"]
    # all pairs of stops, one after the other in a pattern
    pattern = np.repeat(np.arange(len(off) - 1), np.diff(off))
    same = pattern[:-1] == pattern[1:]
    kind = net["pat_type"][pattern[:-1][same]]
    rail = net["pat_rail"][pattern[:-1][same]]
    bus = np.isin(kind, list(BUS_TYPES)) & ~rail
    pairs = np.column_stack([pst[:-1][same], pst[1:][same]])
    abroad = ~within(read_poly(poly), lon, lat)

    def alike(which):
        """One pair for all between the same small squares."""
        p = pairs[which]
        key = np.column_stack([np.floor(x[p[:, k]] / 0.02).astype(int) for k in (0, 1) for x in (lat, lon)])
        return p[np.unique(key, axis=0, return_index=True)[1]].tolist()

    trains, buses = alike(rail), alike(bus)
    block = [np.floor(x / size).astype(int) for x, size in ((lat, grid.BLOCK[0]), (lon, grid.BLOCK[1]))]
    far = [(a, b) for a, b in buses if abroad[a] or abroad[b] or block[0][a] != block[0][b] or block[1][a] != block[1][b]]
    far = [(a, b) for a, b in far if abroad[a] or abroad[b] or math.hypot(lat[a] - lat[b], (lon[a] - lon[b]) * 0.63) > 0.05]
    ends = {s for p in far for s in p} | {s for p in trains for s in p if abroad[s]}
    near = {(math.floor(lat[s] / FINE[0]) + i, math.floor(lon[s] / FINE[1]) + j) for s in ends for i in (-1, 0, 1) for j in (-1, 0, 1)}
    areas = {"rail": squares(along(trains, lat, lon), COARSE), "road": squares(along(far, lat, lon), COARSE), "near": squares(near, FINE)}
    os.makedirs(out, exist_ok=True)
    for name, area in areas.items():
        with open(os.path.join(out, f"{name}.geojson"), "w") as f:
            json.dump({"type": "Feature", "properties": {}, "geometry": {"type": "MultiPolygon", "coordinates": area}}, f)
    print(f"{len(trains)} hops of trains, {len(far)} of buses that go far, {int(abroad.sum())} stops abroad; rectangles:",
          ", ".join(f"{name} {len(area)}" for name, area in areas.items()))


if __name__ == "__main__":
    main()
