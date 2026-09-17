#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible entry point.  Normalization is now contextual and its
# targets are selected from the supplied Tesseract unicharset.
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$script_dir/normalize_greek_punctuation.py" "$@"
