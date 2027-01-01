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

The way of a train is looked for on directed pieces of track over its whole trip
([build/tracks.py](build/tracks.py)): at a switch it goes on along either branch, never from one branch to
the other; at a crossing it goes straight on, unless there is a slip. It leaves a stop on the track it came
on, and keeps to the side of the line that trains use there. Buses and ships for which nothing is found get a
second look with less strict rules ([build/rest.py](build/rest.py)). Cable cars do go straight.

Walks prefer sidewalks and safe crossings. The street tiles say what kind of way each street is and what
kind of crossing (signals, marked, unmarked, none known; size of the road) is at its ends;
[build/walking.py](build/walking.py) has the kinds and what they count for, also found under `walk` in
`index.json`. A planner can weigh them differently without new tiles.

They also say where a way leads underground, on a bridge or through a building
([build/where.py](build/where.py)).

Platforms and squares can be walked across, also those that the map has as an outline with holes for
stairs ([build/rings.py](build/rings.py)).

Street tiles have the height of every node and walks between stops how much they lead up and down.
The ground is measured; stairs, ramps, underpasses and bridges, which do not follow it, are fitted to it
by what the map says of them, such as the number of steps. [build/heights.py](build/heights.py) also has
how much longer a walk takes for it (`effort`).

## Build

The map and the timetable are fetched and cut once a week ([build/cut.sh](build/cut.sh)). A change to the
code starts from the last cut and takes a few minutes, unless it changes the cutting itself.

Lines go further than Germany. Tracks, main roads and ferries beyond, where the timetable needs them, come
from a map that is cut every other month ([build/europe.sh](build/europe.sh), its own workflow), as that
takes the map of all Europe. [build/fill.py](build/fill.py) uses it for what is still missing in the end and
says how much stays without a way.

## Data

- Timetable: [gtfs.de](https://gtfs.de) / DELFI e.V., CC BY-SA 4.0, cut and re-encoded
- Streets, tracks, stops and lines: © [OpenStreetMap](https://www.openstreetmap.org/copyright)
  contributors, ODbL, extracts by [Geofabrik](https://download.geofabrik.de),
  that of Europe from the mirror of [GWDG](https://ftp.gwdg.de/pub/misc/openstreetmap/)
- Heights: [Mapterhorn](https://mapterhorn.com/attribution), from the terrain models of the German states
  (CC BY 4.0, dl-de/by-2-0, dl-de/zero-2-0)

The tiles are derived from these and come under the same terms, without any warranty.
