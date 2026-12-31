#!/usr/bin/env bash
# The parts of the map of Europe that lines need beyond Germany or their block (far.py). Leaves
# far-rail.osm.pbf and far-road.osm.pbf. Takes the whole of Europe, so this is done every other month only.
set -euo pipefail

get() { curl -fsSL --retry 8 --retry-delay 20 --retry-all-errors -C - --speed-limit 200000 --speed-time 60 -o "$1" "$2"; }
get feed.zip https://download.gtfs.de/germany/free/latest.zip
python build/timetable.py feed.zip work
rm feed.zip
get germany.poly https://download.geofabrik.de/europe/germany.poly
python build/far.py work germany.poly far
get europe.osm.pbf https://ftp.gwdg.de/pub/misc/openstreetmap/download.geofabrik.de/europe-latest.osm.pbf
ls -l europe.osm.pbf

filter() { osmium tags-filter --no-progress "$@"; }
filter -o rail-all.osm.pbf europe.osm.pbf w/railway=rail,light_rail,subway,tram,narrow_gauge,funicular,monorail,platform,platform_edge \
  n/railway=switch,railway_crossing,tram_crossing n/railway:signal:stop r/route=train,light_rail,subway,tram,monorail,funicular
filter -o main.osm.pbf europe.osm.pbf w/highway=motorway,motorway_link,trunk,trunk_link,primary,primary_link,secondary,secondary_link w/route=ferry
osmium extract --no-progress -s complete_ways -p far/near.geojson -o near-all.osm.pbf europe.osm.pbf
rm europe.osm.pbf
filter -o near.osm.pbf near-all.osm.pbf w/highway w/route=ferry
rm near-all.osm.pbf
osmium extract --no-progress -s complete_ways -p far/road.geojson -o road.osm.pbf main.osm.pbf
osmium merge --no-progress -o far-road.osm.pbf road.osm.pbf near.osm.pbf
osmium extract --no-progress -s smart -S types=route -p far/rail.geojson -o far-rail.osm.pbf rail-all.osm.pbf
ls -l ./*.pbf
