#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
export TESSTRAIN_ROOT="$root" PDFOCR_ROOT="${PDFOCR_ROOT:-$root/../pdfocr}"
exec cxx_execute --cache strict --cache-dir "$root/work/.tools/cxx" \
    "$root/tools/train_v3/compare.cpp" "$@"
