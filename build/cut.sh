#!/usr/bin/env bash
# Fetches timetable and map of Germany, reduces the map to streets, tracks and stops, and cuts it into
# blocks. Leaves work/ (timetable tiles, net.npz), blocks/, rail.osm.pbf and names.json (the blocks).
set -euo pipefail

get() { curl -fsSL --retry 6 --retry-delay 10 --retry-all-errors --speed-limit 200000 --speed-time 60 -o "$1" "$2"; }
get feed.zip https://download.gtfs.de/germany/free/latest.zip & feed=$!
{ get germany.osm.pbf https://download.geofabrik.de/europe/germany-latest.osm.pbf ||
  get germany.osm.pbf https://ftp.gwdg.de/pub/misc/openstreetmap/download.geofabrik.de/germany-latest.osm.pbf; } & map=$!
wait $feed
wait $map
ls -l feed.zip germany.osm.pbf

python build/timetable.py feed.zip work
rm feed.zip
osmium tags-filter --no-progress -o part.osm.pbf germany.osm.pbf \
  w/highway w/railway nw/public_transport n/highway=bus_stop \
  w/barrier=fence,wall,hedge,guard_rail,retaining_wall,city_wall,jersey_barrier,handrail \
  r/railway=platform r/public_transport=platform r/highway=pedestrian,footway,platform \
  r/route=bus,trolleybus,train,light_rail,subway,tram,monorail,funicular
rm germany.osm.pbf
osmium tags-filter --no-progress -o rail.osm.pbf part.osm.pbf w/railway r/railway=platform r/route=train,light_rail,subway,tram,monorail,funicular
# small numbers: the tables for cutting are as long as the highest number
osmium renumber --no-progress -o streets.osm.pbf part.osm.pbf
rm part.osm.pbf
python build/blocks.py work streets.osm.pbf blocks > names.json
cat names.json
ls -l ./*.pbf
