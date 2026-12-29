#!/usr/bin/env bash
# Fetches an artifact of a run:  build/fetch.sh RUN NAME FOLDER
# Some downloads hang for a quarter of an hour where others take seconds, so a slow one is started again.
set -uo pipefail
for limit in 60 60 120 600; do
  rm -rf fetched
  if timeout "$limit" gh run download "$1" -R "$GITHUB_REPOSITORY" -n "$2" -D fetched; then
    mkdir -p "$3" && cp -r fetched/. "$3" && rm -rf fetched
    exit
  fi
  echo "::warning::$2 did not come within $limit s"
done
exit 1
