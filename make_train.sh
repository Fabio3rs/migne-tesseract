#!/usr/bin/env bash
# make_train.sh — geração de ground-truth para tesstrain
# Uso: ./make_train.sh [OPÇÕES]
set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
TRAINING_TEXT="/homessddata/Projects/pdfocr/migne.training_text"
CHUNK_LINES=5000
PAGES_PER_RUN=200
LANG="lat"
LANGDATA_DIR="./langdata_lstm-main"
TESSDATA_DIR="./langdata_lstm-main"
WORDLIST="./langdata_lstm-main/migne/migne.wordlist"
FONTS_DIR="/usr/share/fonts"
OUT_ROOT="./data/migne-ground-truth_chunks"
WORK_ROOT="./work/migne-splits"
PTSIZE=10
START_CHUNK=""          # ex.: "chunk_0003" — processa a partir daí
DISTORT=true            # --distort_image ligado por padrão
EXPOSURES=(-3 -2 -1 0 1 2 3)
FONTLIST=(
  "GFS Didot"
  "GFS Didot Bold"
  "GFS Didot Italic"
  "Old Standard TT"
  "Old Standard TT Bold"
  "Old Standard TT Italic"
  "New Athena Unicode"
  "New Athena Unicode Bold"
  "New Athena Unicode Bold Italic"
  "New Athena Unicode Italic"
)

# ---------------------------------------------------------------------------
# Ajuda
# ---------------------------------------------------------------------------
usage() {
  cat <<EOF
Uso: $0 [OPÇÕES]

Opções de dados:
  -t, --training-text PATH    Arquivo .training_text de entrada
                              (padrão: $TRAINING_TEXT)
  -c, --chunk-lines N         Linhas por chunk no split
                              (padrão: $CHUNK_LINES)
  -o, --out-root DIR          Diretório raiz de saída
                              (padrão: $OUT_ROOT)
  -w, --work-root DIR         Diretório de trabalho (chunks)
                              (padrão: $WORK_ROOT)
  --wordlist PATH             Wordlist para tesstrain
                              (padrão: $WORDLIST)
  --langdata-dir DIR          Diretório langdata_lstm
                              (padrão: $LANGDATA_DIR)
  --tessdata-dir DIR          Diretório tessdata
                              (padrão: $TESSDATA_DIR)
  --fonts-dir DIR             Diretório de fontes do sistema
                              (padrão: $FONTS_DIR)

Opções de treino:
  -l, --lang CODE             Código de língua tesseract
                              (padrão: $LANG)
  -p, --pages N               Máx. páginas por chunk (--maxpages)
                              (padrão: $PAGES_PER_RUN)
  --ptsize N                  Tamanho de fonte em pt
                              (padrão: $PTSIZE)
  --exposures "E1 E2 ..."     Lista de exposures (entre aspas)
                              (padrão: "${EXPOSURES[*]}")
  --no-distort                Desativa --distort_image
  -f, --fonts "F1" "F2" ...   Lista de fontes; substitui o padrão.
                              Use aspas e repita a flag ou passe tudo
                              de uma vez: --fonts "Font A" "Font B"

Controle de execução:
  -s, --start-from CHUNK      Nome do chunk a partir do qual começar,
                              inclusive (ex.: chunk_0003).
                              Chunks anteriores são pulados.
  -h, --help                  Exibe esta ajuda e sai.

Comportamento de skip:
  - O split em chunks só é refeito se nenhum chunk_*.training_text
    existir em WORK_ROOT (ou se --training-text mudar de conteúdo).
  - O tesstrain de um chunk é pulado se o diretório de saída já
    contiver pelo menos um arquivo .lstmf (sinal de conclusão prévia).

Exemplos:
  # Execução padrão
  $0

  # Sem ruído, só duas fontes, começando do chunk 5
  $0 --no-distort --fonts "GFS Didot" "Old Standard TT" --start-from chunk_0005

  # Mudar o texto-fonte e o tamanho de chunk
  $0 -t /data/outro.training_text -c 3000
EOF
  exit 0
}

# ---------------------------------------------------------------------------
# Parse de argumentos
# ---------------------------------------------------------------------------
CUSTOM_FONTS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--training-text) TRAINING_TEXT="$2"; shift 2 ;;
    -c|--chunk-lines)   CHUNK_LINES="$2";   shift 2 ;;
    -o|--out-root)      OUT_ROOT="$2";      shift 2 ;;
    -w|--work-root)     WORK_ROOT="$2";     shift 2 ;;
    --wordlist)         WORDLIST="$2";      shift 2 ;;
    --langdata-dir)     LANGDATA_DIR="$2";  shift 2 ;;
    --tessdata-dir)     TESSDATA_DIR="$2";  shift 2 ;;
    --fonts-dir)        FONTS_DIR="$2";     shift 2 ;;
    -l|--lang)          LANG="$2";          shift 2 ;;
    -p|--pages)         PAGES_PER_RUN="$2"; shift 2 ;;
    --ptsize)           PTSIZE="$2";        shift 2 ;;
    --exposures)
      IFS=' ' read -r -a EXPOSURES <<< "$2"; shift 2 ;;
    --no-distort)       DISTORT=false;      shift ;;
    -s|--start-from)    START_CHUNK="$2";   shift 2 ;;
    -f|--fonts)
      shift
      # Coleta todos os próximos args que não começam com '-'
      while [[ $# -gt 0 && "$1" != -* ]]; do
        CUSTOM_FONTS+=("$1"); shift
      done
      ;;
    -h|--help) usage ;;
    *) echo "Opção desconhecida: $1" >&2; usage ;;
  esac
done

# Sobrescreve FONTLIST se --fonts foi passado
if [[ ${#CUSTOM_FONTS[@]} -gt 0 ]]; then
  FONTLIST=("${CUSTOM_FONTS[@]}")
fi

# ---------------------------------------------------------------------------
# Funções utilitárias
# ---------------------------------------------------------------------------
log()  { echo "[$(date '+%H:%M:%S')] $*"; }
info() { log "==> $*"; }
skip() { log "--- SKIP: $*"; }

# Verifica se um diretório de chunk já tem .lstmf (considerado "pronto")
chunk_done() {
  local outdir="$1"
  [[ -d "$outdir" ]] && compgen -G "$outdir/**/*.lstmf" > /dev/null 2>&1
}

# ---------------------------------------------------------------------------
# Etapa 1 — Split em chunks (idempotente)
# ---------------------------------------------------------------------------
mkdir -p "$OUT_ROOT" "$WORK_ROOT"

EXISTING_CHUNKS=( "$WORK_ROOT"/chunk_*.training_text )

# Verifica se já há chunks E se o training_text não mudou desde o último split
STAMP_FILE="$WORK_ROOT/.last_split_md5"
CURRENT_MD5=$(md5sum "$TRAINING_TEXT" | cut -d' ' -f1)

NEED_SPLIT=false
if [[ ! -f "$STAMP_FILE" ]] || [[ "$(cat "$STAMP_FILE")" != "$CURRENT_MD5" ]]; then
  NEED_SPLIT=true
fi
# Também faz o split se não houver nenhum chunk
if ! compgen -G "$WORK_ROOT/chunk_*.training_text" > /dev/null 2>&1; then
  NEED_SPLIT=true
fi

if $NEED_SPLIT; then
  info "Dividindo $TRAINING_TEXT em chunks de $CHUNK_LINES linhas..."
  rm -f "$WORK_ROOT"/chunk_*.training_text
  split -l "$CHUNK_LINES" -d -a 4 \
    --additional-suffix=.training_text \
    "$TRAINING_TEXT" \
    "$WORK_ROOT/chunk_"
  echo "$CURRENT_MD5" > "$STAMP_FILE"
  info "Split concluído."
else
  skip "Chunks já existem e o training_text não mudou — pulando split."
fi

# ---------------------------------------------------------------------------
# Etapa 2 — Loop de geração por chunk
# ---------------------------------------------------------------------------
SKIP_UNTIL_CHUNK="$START_CHUNK"   # vazio = não pular nada
FOUND_START=false
[[ -z "$SKIP_UNTIL_CHUNK" ]] && FOUND_START=true

# Monta args opcionais
DISTORT_FLAG=""
$DISTORT && DISTORT_FLAG="--distort_image"

for chunk in "$WORK_ROOT"/chunk_*.training_text; do
  base=$(basename "$chunk" .training_text)
  outdir="$OUT_ROOT/$base"

  # --- controle de start-from ---
  if ! $FOUND_START; then
    if [[ "$base" == "$SKIP_UNTIL_CHUNK" ]]; then
      FOUND_START=true
    else
      skip "Antes de $SKIP_UNTIL_CHUNK — pulando $base"
      continue
    fi
  fi

  # --- skip se já concluído ---
  if chunk_done "$outdir"; then
    skip "$base já tem .lstmf — pulando."
    continue
  fi

  mkdir -p "$outdir"
  info "Processando $base -> $outdir"

  python -m tesstrain \
    --fontlist "${FONTLIST[@]}" \
    --langdata_dir "$LANGDATA_DIR" \
    --tessdata_dir "$TESSDATA_DIR" \
    --lang "$LANG" \
    --training_text "$chunk" \
    --fonts_dir "$FONTS_DIR" \
    --wordlist "$WORDLIST" \
    --maxpages "$PAGES_PER_RUN" \
    --exposures "${EXPOSURES[@]}" \
    --ptsize "$PTSIZE" \
    --linedata_only \
    ${DISTORT_FLAG} \
    --extract_font_properties \
    --output_dir "$outdir"

  info "$base concluído."
done

# ---------------------------------------------------------------------------
# Etapa 3 — Consolidação de .lstmf (idempotente via -n)
# ---------------------------------------------------------------------------
# mkdir -p "$OUT_ROOT/all_lstmf"
# find "$OUT_ROOT" -path '*/train/*.lstmf' -exec cp -n {} "$OUT_ROOT/all_lstmf/" \;

# log "Pronto. Chunks em $OUT_ROOT, .lstmf consolidados em $OUT_ROOT/all_lstmf"
