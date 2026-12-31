"""Platforms and squares that the map draws as a relation: an outline, often of several ways, with holes for
stairs and buildings."""
WHERE = {"railway": {"platform"}, "public_transport": {"platform"}, "highway": {"pedestrian", "footway", "platform"}}


def _join(ways):
    """Closed rings of ways that meet at their ends; what does not close is left out."""
    out, open_ = [], [w for w in ways if len(w) > 1]
    while open_:
        ring = open_.pop()
        while ring[0][0] != ring[-1][0]:
            k = next((k for k, w in enumerate(open_) if ring[-1][0] in (w[0][0], w[-1][0])), None)
            if k is None:
                break
            w = open_.pop(k)
            ring = ring + (w if w[0][0] == ring[-1][0] else w[::-1])[1:]
        if len(ring) > 3 and ring[0][0] == ring[-1][0]:
            out.append(ring)
    return out


def _holds(ring, p):
    odd = False
    for (_, y1, x1), (_, y2, x2) in zip(ring, ring[1:]):
        if (y1 > p[1]) != (y2 > p[1]) and p[2] < x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1):
            odd = not odd
    return odd


def read(pbf, where=WHERE):
    """[(tags, [outline, *holes])], each ring [(node, lat, lon)], and the ways that are an outline alone."""
    import osmium
    found, need = [], set()
    for o in osmium.FileProcessor(pbf, osmium.osm.RELATION).with_filter(osmium.filter.KeyFilter(*where)):
        tags = {t.k: t.v for t in o.tags}
        if tags.get("type") == "multipolygon" and any(tags.get(k) in v for k, v in where.items()):
            parts = [[m.ref for m in o.members if m.type == "w" and (m.role == "inner") == inner] for inner in (False, True)]
            found.append((tags, parts))
            need.update(x for p in parts for x in p)
    if not need:
        return [], set()
    ways = {}
    fp = osmium.FileProcessor(pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations().with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
    for o in fp.with_filter(osmium.filter.IdFilter(need)):
        ways[o.id] = [(n.ref, n.location.lat, n.location.lon) for n in o.nodes if n.location.valid()]
    out, alone = [], set()
    for tags, (outer, inner) in found:
        if not all(x in ways for x in outer):
            continue  # cut off at the edge of the map
        alone.update(x for x in outer if ways[x] and ways[x][0][0] == ways[x][-1][0])
        holes = _join([ways[x] for x in inner if x in ways])
        for ring in _join([ways[x] for x in outer]):
            out.append((tags, [ring, *(h for h in holes if _holds(ring, h[0]))]))
    return out, alone
