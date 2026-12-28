#!/usr/bin/env bash
# Empacota um modelo treinado. Não publica nem instala.
# osd/package.sh TREINO [SEMENTE] [PERFIL]
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
train=$(cd "${1:?diretório do treino}" && pwd) seed=${2:-42} profile=${3:-final}
out=$root/build/package
for part in osd.unicharset osd.inttemp osd.pffmtable osd.normproto osd.shapetable; do
    [[ -s $train/model/$part ]] || { echo "componente ausente: $part" >&2; exit 1; }
done
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cp "$train/model/osd.traineddata" "$work/"
# O modelo precisa carregar em um diretório que só tem ele.
convert -size 900x120 xc:white -font "$root/fonts/OSD-CBCoptic.ttf" -pointsize 48 -draw "text 20,70 'ⲟⲩⲟϩ ⲁϥϣⲱⲡⲓ ϧⲉⲛ ⲡⲓⲉϩⲟⲟⲩ'" "$work/t.png"
found=$(tesseract "$work/t.png" - --tessdata-dir "$work" -l osd --psm 0 -c min_characters_to_try=10 2> /dev/null)
grep -q 'Script: ' <<< "$found" || { echo "o pacote não carregou" >&2; exit 1; }
mkdir -p "$out"
install -m644 "$train/model/osd.traineddata" "$out/migne-osd.traineddata"
cp "$train/classes.tsv" "$train/steps.tsv" "$train/accepted.tsv" "$out/"
# Letras reais usadas, se houver.
rm -f "$out"/letters-*.tsv "$out/real.sha256"
if [[ -s $train/real.sha256 ]]; then
    cp "$train/real.sha256" "$out/"
    for f in summary sources; do cp "${OSD_REAL:-$root/build/real}/$f.tsv" "$out/letters-$f.tsv"; done
fi
cp "$root/config/scripts.json" "$root/config/profiles.json" "$root/fonts.sha256" "$out/"
{
    echo "perfil	$profile"
    echo "semente	$seed"
    echo "sha256	$(sha256sum < "$out/migne-osd.traineddata" | cut -d' ' -f1)"
    echo "bytes	$(stat -c %s "$out/migne-osd.traineddata")"
    echo "tesseract	$(tesseract --version 2>&1 | head -1)"
} | tee "$out/MODEL.tsv"
