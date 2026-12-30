# de-transit-tiles

Public transport timetables and walkable streets of Germany, cut into small static files, so that a
journey planner can run in the browser and only fetch the surroundings of the journey.

The files are built weekly by GitHub Actions and served by GitHub Pages:

- `index.json` — version, days covered, list of tiles
- `<version>/cell/<i>_<j>.bin` — buses, trams, metros and walks between stops, about 11 × 11 km
- `<version>/rail/<i>_<j>.bin` — trains, about 55 × 55 km
- `<version>/…/<i>_<j>.line` — the ways the lines take, for drawing
- `street/<i>_<j>.bin` — walkable streets, about 2 × 2 km, around stops

`i` and `j` are latitude and longitude divided by the tile size, rounded down. The format is described
in [build/tilefile.py](build/tilefile.py), the contents in [build/pack.py](build/pack.py),
[build/timetable.py](build/timetable.py), [build/streets.py](build/streets.py) and
[build/shapes.py](build/shapes.py).

Trains are drawn from and to the middle of where they stand at a platform, as the boards along the
track say it (Ne 5, with the length of the train where it is given), and `.line` has how far they reach
from there.

Walks prefer sidewalks and safe crossings. The street tiles say what kind of way each street is and what
kind of crossing (signals, marked, unmarked, none known; size of the road) is at its ends;
[build/walking.py](build/walking.py) has the kinds and what they count for, also found under `walk` in
`index.json`. A planner can weigh them differently without new tiles.

## Build

The map and the timetable are fetched and cut once a week ([build/cut.sh](build/cut.sh)). A change to the
code starts from the last cut and takes a few minutes, unless it changes the cutting itself.

## Data

- Timetable: [gtfs.de](https://gtfs.de) / DELFI e.V., CC BY-SA 4.0, cut and re-encoded
- Streets, tracks, stops and lines: © [OpenStreetMap](https://www.openstreetmap.org/copyright)
  contributors, ODbL, extract by [Geofabrik](https://download.geofabrik.de)

The tiles are derived from these and come under the same terms, without any warranty.
