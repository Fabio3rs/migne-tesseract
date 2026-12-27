#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
export TESSTRAIN_ROOT="$root"
export OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# O build local do Tesseract usa a ABI do g++. Isole o leitor do DocumentData.
tess="$root/tesseract"
src="$root/tools/train_v3/lstmf_info.cpp"
export V3_INSPECTOR="$root/work/.tools/lstmf_info"
if [[ ! -x "$V3_INSPECTOR" || "$src" -nt "$V3_INSPECTOR" || "$tess/build/libtesseract.a" -nt "$V3_INSPECTOR" ]]; then
    mkdir -p "$(dirname "$V3_INSPECTOR")"
    tmp=$(mktemp "$V3_INSPECTOR.XXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    g++ -std=gnu++20 -O2 -Wno-stringop-overflow -I"$tess/include" -I"$tess/src" \
        -I"$tess/src/ccstruct" -I"$tess/src/ccutil" -I"$tess/build" -I"$tess/build/include" \
        -I/usr/include/leptonica "$src" "$tess/build/libtesseract.a" -fopenmp -lpthread \
        -larchive -lcurl -llept -licui18n -licuuc -licudata -o "$tmp"
    mv "$tmp" "$V3_INSPECTOR"
    trap - EXIT
fi
exec cxx_execute --cache strict --cache-dir "$root/work/.tools/cxx" \
    "$root/tools/train_v3/main.cpp" "$@"
