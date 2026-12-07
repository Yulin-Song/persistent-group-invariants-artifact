#!/bin/sh
# Portable plotting plan: verify bundled inputs, redraw, preserve all input files.
# No group solver, scheduler submission, or scientific production is performed.
set -eu
plot_package_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "${PYTHON:-python3}" "$plot_package_dir/regenerate.py" "$@"
