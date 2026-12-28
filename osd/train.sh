#!/usr/bin/env bash
# Treina o OSD: síntese, seleção de classes, extração, agrupamento, pacote.
# osd/train.sh PERFIL SAIDA [SEMENTE] [PROCESSOS]
# Perfis com "real" somam as letras de OSD_REAL (padrão: build/real), extraídas
# por pdfocr/tools/ocr/cli/ocr-letters.cpp. OSD_HOLDOUT="PO002 PO009" deixa de
# fora as letras desses volumes, para avaliar neles.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
profile=${1:?perfil} out=${2:?saída} seed=${3:-42} jobs=${4:-16}
tess=$root/../tesseract
tools=$root/build/tools
tessdata=${OSD_TESSDATA:-/usr/share/tesseract-ocr/5/tessdata}
export OSD_ROOT=$root OMP_THREAD_LIMIT=1 OMP_NUM_THREADS=1
mkdir -p "$out" "$tools"
out=$(cd "$out" && pwd)
src=$root/native/features.cpp bin=$tools/osd_features
if [[ ! -x $bin || $src -nt $bin || $tess/build/libtesseract.a -nt $bin ]]; then
    g++ -std=gnu++20 -O2 -Wno-stringop-overflow -I"$tess/include" -I"$tess/build" -I"$tess/build/include" \
        $(find "$tess/src" -maxdepth 1 -mindepth 1 -type d -printf '-I%p ') -I/usr/include/leptonica \
        "$src" "$tess/build/libtesseract.a" -fopenmp -lpthread -larchive -lcurl -llept -o "$bin.part"
    mv "$bin.part" "$bin"
fi
step() { printf '%s\t%s\n' "$(date +%s.%N)" "$1" >> "$out/steps.tsv"; echo "== $1" >&2; }
: > "$out/steps.tsv"
step synth;   "$root/cli/synth.cpp" --out "$out" --profile "$profile" --seed "$seed" --jobs "$jobs"
# Letras de um treino anterior neste diretório não podem sobrar.
find "$out/pages" -name '*_Real*' -delete
if grep -q "\"$profile\":.*\"real\": true" "$root/config/profiles.json"; then
    step real
    real=${OSD_REAL:-$root/build/real}
    [[ -s $real/summary.tsv ]] || { echo "letras reais ausentes: $real" >&2; exit 1; }
    while IFS= read -r file; do
        group=${file##*_Real}; group=${group%%.*}
        [[ " ${OSD_HOLDOUT:-} " == *" $group "* ]] || cp "$file" "$out/pages/"
    done < <(find "$real/pages" -name '*_Real*' | LC_ALL=C sort)
fi
( cd "$out/pages" && find . -name '*_Real*.tsv' -print0 | LC_ALL=C sort -z | xargs -0r sha256sum ) > "$out/real.sha256"
step classes; "$root/cli/classes.cpp" --out "$out" --profile "$profile"
step features
rm -rf -- "$out/tr"; mkdir "$out/tr"
cut -d' ' -f1 "$out/font_properties" | xargs -P "$jobs" -I{} bash -c '
    args=(); for p in "$1"/pages/"$2".[0-9]*.png; do args+=("$p" "${p%.png}.sel"); done
    "$3" "$4" "$1/tr/$2.tr" "$2" "${args[@]}"' _ "$out" {} "$bin" "$tessdata" | sort > "$out/accepted.tsv"
awk -F'\t' '{w+=$2; l+=$3} END {printf "amostras aceitas %d de %d\n", l, w; exit !(l > 0.98*w)}' "$out/accepted.tsv" >&2
mapfile -t tr < <(find "$out/tr" -name '*.tr' | LC_ALL=C sort)
step cluster
model=$out/model; rm -rf -- "$model"; mkdir "$model"
( cd "$model" && mftraining -F "$out/font_properties" -U "$out/unicharset" -O osd.unicharset "${tr[@]}" ) > "$out/mftraining.log" 2>&1 &
a=$!
( mkdir -p "$out/cn" && cd "$out/cn" && cntraining "${tr[@]}" ) > "$out/cntraining.log" 2>&1 &
b=$!
wait "$a"; wait "$b"
step package
mv "$out/cn/normproto" "$model/osd.normproto"
for f in inttemp pffmtable shapetable; do mv "$model/$f" "$model/osd.$f"; done
( cd "$model" && combine_tessdata osd. ) > "$out/combine.log" 2>&1
combine_tessdata -d "$model/osd.traineddata" > "$out/components.txt" 2>&1
step done
ls -la "$model/osd.traineddata" >&2
