#!/usr/bin/env bash
# Baixa fontes livres (OFL) ausentes no sistema para osd/fonts, sem instalá-las.
# fonts.sha256 fixa o conteúdo. Use --lock para regravar após revisar a origem.
set -euo pipefail
cd "$(dirname "$0")"
base=https://raw.githubusercontent.com/google/fonts/main/ofl
files=(
    'notosanssyriacwestern/NotoSansSyriacWestern[wght].ttf'
    'notosanssyriaceastern/NotoSansSyriacEastern[wght].ttf'
    'amiri/Amiri-Regular.ttf' 'amiri/Amiri-Bold.ttf'
    'scheherazadenew/ScheherazadeNew-Regular.ttf'
    'frankruhllibre/FrankRuhlLibre[wght].ttf'
    'davidlibre/DavidLibre-Regular.ttf'
    'ponomar/Ponomar-Regular.ttf' 'monomakh/Monomakh-Regular.ttf' 'shafarik/Shafarik-Regular.ttf'
    'bodonimoda/BodoniModa[opsz,wght].ttf' 'bodonimoda/BodoniModa-Italic[opsz,wght].ttf'
)
mkdir -p fonts
for f in "${files[@]}"; do
    dir=${f%%/*} name=${f#*/}
    if [[ ! -s "fonts/$name" ]]; then
        curl -fsSL --globoff -o "fonts/$name.part" "$base/$dir/$name"
        mv "fonts/$name.part" "fonts/$name"
    fi
    if [[ ! -s "fonts/OFL-$dir.txt" ]]; then
        curl -fsSL -o "fonts/OFL-$dir.txt" "$base/$dir/OFL.txt"
    fi
done
# Tipos históricos distribuídos para TeX: boáirico (cbcoptic) e bolorgir
# cursivo (ArmTeX). A conversão para Unicode é local.
armenian=fonts/armtex.zip
[[ -s $armenian ]] || curl -fsSL -o "$armenian" https://mirrors.ctan.org/language/armenian/armtex.zip
coptic=$(kpsewhich -var-value=TEXMFDIST)/fonts/type1/public/cbcoptic
[[ -s $coptic/copto.pfb ]] || { echo "instale texlive-lang-other (cbcoptic)" >&2; exit 1; }
./type1-to-unicode.py coptic "$coptic/copto.pfb" fonts/OSD-CBCoptic.ttf "OSD CBCoptic"
./type1-to-unicode.py coptic "$coptic/copti.pfb" fonts/OSD-CBCopticSlanted.ttf "OSD CBCoptic Slanted"
install -m644 "$(kpsewhich -var-value=TEXMFDIST)/fonts/truetype/public/theanodidot/TheanoDidot-Regular.ttf" fonts/
type1=$(mktemp -d)
trap 'rm -rf -- "$type1"' EXIT
unzip -qojd "$type1" "$armenian" 'armtex/fonts/type1/artm*.pfb'
./type1-to-unicode.py armenian "$type1/artmi10.pfb" fonts/OSD-ArmTeXCursive.ttf "OSD ArmTeX Cursive"
./type1-to-unicode.py armenian "$type1/artmbi10.pfb" fonts/OSD-ArmTeXBoldCursive.ttf "OSD ArmTeX Bold Cursive"
if [[ "${1:-}" == --lock ]]; then
    (cd fonts && sha256sum -- *.ttf) > fonts.sha256
fi
(cd fonts && sha256sum --quiet -c ../fonts.sha256)
echo "fontes: ok"
