#!/usr/bin/env bash
# Fetches the newest map beyond Germany (europe.yml):  build/beyond.sh far-rail|far-road
set -euo pipefail
# only from this repository's own main branch
run=$(gh api "repos/$GITHUB_REPOSITORY/actions/artifacts?name=$1&per_page=100" --jq '
  [.artifacts[] | select(.expired | not)
   | select(.workflow_run.head_branch == "main" and .workflow_run.head_repository_id == .workflow_run.repository_id)]
  | sort_by(.created_at) | last | .workflow_run.id // empty')
if [ -z "$run" ]; then echo "::error::no $1: run the workflow europe first"; exit 1; fi
bash build/fetch.sh "$run" "$1" .
ls -l "$1.osm.pbf"
