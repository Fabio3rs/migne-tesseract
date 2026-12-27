#!/usr/bin/env bash
# A mesma semente gera as mesmas páginas com qualquer número de processos, e a
# segunda execução reaproveita tudo. Depois treina o perfil smoke até o pacote.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export OSD_ROOT=$root
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
"$root/cli/synth.cpp" --out "$work/a" --profile smoke --seed 7 --jobs 2 2> /dev/null &
"$root/cli/synth.cpp" --out "$work/b" --profile smoke --seed 7 --jobs 5 2> /dev/null &
"$root/cli/synth.cpp" --out "$work/c" --profile smoke --seed 8 --jobs 5 2> /dev/null &
wait
diff -r "$work/a" "$work/b"
if diff -rq "$work/a" "$work/c" > /dev/null; then echo "semente ignorada" >&2; exit 1; fi
again=$("$root/cli/synth.cpp" --out "$work/a" --profile smoke --seed 7 --jobs 2 2>&1)
if grep -qE 'reutilizadas 0 ' <<< "$again"; then echo "cache não reaproveitado" >&2; exit 1; fi
"$root/train.sh" smoke "$work/smoke" 7 8 2> "$work/log" || { tail -20 "$work/log" >&2; exit 1; }
grep -q 'inttemp' "$work/smoke/components.txt"
echo ok
