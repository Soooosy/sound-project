#!/usr/bin/env bash
# Record the sweep, then analyze that recording.
# Any options are passed on to record.py, e.g.  ./measure.sh --device 4,5
set -euo pipefail                      # stop at the first error

cd "$(dirname "$(readlink -f "$0")")"  # work from this script's own folder
python=../.venv/bin/python

# --list and --help only print information, so there is nothing to analyze
for arg in "$@"; do
    case "$arg" in
        --list | -h | --help) exec "$python" record.py "$@" ;;
    esac
done

"$python" record.py "$@"

# folder names are dates, so the last one is the recording just made
folders=(recordings/*/)
latest="${folders[-1]}"

# Agg = draw straight to plots.png without trying to open a Python window
MPLBACKEND=Agg "$python" analyze.py "$latest"

# show the graphs in the normal image viewer, if there is one
if command -v xdg-open >/dev/null; then
    xdg-open "${latest}plots.png" >/dev/null 2>&1 || echo "Open ${latest}plots.png yourself."
fi
