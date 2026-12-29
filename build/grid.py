"""How the country is cut. All tiles are counted in degrees from 0/0: number = floor(degree / size).

  cell    timetable of buses, trams, metros and ferries, with the walks between stops
  rail    timetable of trains; trains go far, so these are larger
  street  walkable streets
  block   one build job: whole cells, whole rail tiles, whole street tiles
"""
import math

CELL = (0.1, 0.15)  # latitude, longitude: about 11 x 11 km
RAIL = (0.5, 0.75)
STREET = (0.02, 0.03)
BLOCK = (1.0, 1.5)
AREA = (47.0, 5.5, 55.5, 15.5)  # south, west, north, east: where streets are built


def tile(lat, lon, size):
    # the grid lines are not exact in binary: count in steps of a millionth
    return (math.floor(round(lat * 1e6) / round(size[0] * 1e6)), math.floor(round(lon * 1e6) / round(size[1] * 1e6)))


def tiles(lat, lon, size):
    """The same for numpy arrays."""
    import numpy as np
    return (np.floor_divide(np.round(np.asarray(lat) * 1e6).astype(np.int64), round(size[0] * 1e6)),
            np.floor_divide(np.round(np.asarray(lon) * 1e6).astype(np.int64), round(size[1] * 1e6)))
