#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# TESSERACT OCR TRAINING PIPELINE V2
# ============================================================================
# Uso: ./make_train_v2.sh [OPÇÕES]
# ============================================================================

# ===== DEFAULTS =====
LANG="grc"
LANGDATA_DIR="./langdata_lstm-main"
TESSDATA_DIR="./langdata_lstm-main"
TRAINING_TEXT="teste2.selected-20pct.training_text"
WORDLIST="./langdata_lstm-main/migne/migne.wordlist"
FONTS_DIR="/usr/share/fonts"

# Chunking
CHUNK_LINES=5000
CHUNK_STRATEGY="balanced"

# Renderização
LEADINGS_WEIGHTED=(
  4 4 4 4 5 5 6 6
  7 7 7 8 8 8 9 9 9 10 10 10
  11 12 13 14
  16 18 20 24 26 32
)
EXPOSURES=(-2 -1 -1 0 0 0 1 1 2)
PTSIZE=11
PAGES_PER_RUN=200
DISTORT=true
MAX_JOBS=4
START_CHUNK=""
DISTORT_PROB=1.0
FONT_BLOCK_SIZE=0   # 0 = usar todas as fontes; >0 = tamanho do bloco aleatório por chunk

# Diretórios
OUT_ROOT="./data/migne-ground-truth_chunks"
WORK_ROOT="./work/migne-splits"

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

# ===== AJUDA =====
usage() {
  cat <<EOF
Uso: $0 [OPÇÕES]

Dados:
  -t, --training-text PATH    Arquivo de texto de entrada       (padrão: $TRAINING_TEXT)
  -c, --chunk-lines N         Linhas por chunk                  (padrão: $CHUNK_LINES)
      --chunk-strategy S      balanced | charset | bigramas     (padrão: $CHUNK_STRATEGY)
  -o, --out-root DIR          Diretório raiz de saída           (padrão: $OUT_ROOT)
  -w, --work-root DIR         Diretório de trabalho             (padrão: $WORK_ROOT)
      --wordlist PATH         Wordlist para tesstrain           (padrão: $WORDLIST)
      --langdata-dir DIR      Diretório langdata_lstm           (padrão: $LANGDATA_DIR)
      --tessdata-dir DIR      Diretório tessdata                (padrão: $TESSDATA_DIR)
      --fonts-dir DIR         Diretório de fontes do sistema    (padrão: $FONTS_DIR)

Renderização:
  -l, --lang CODE             Código de língua para text2image  (padrão: $LANG)
  -p, --pages N               Máx. páginas por chunk            (padrão: $PAGES_PER_RUN)
      --ptsize N              Tamanho de fonte em pt            (padrão: $PTSIZE)
      --exposures "E1 E2 ..."  Lista de exposures               (padrão: "${EXPOSURES[*]}")
      --no-distort            Desativa --distort_image
      --distort-prob FLOAT    Probabilidade (0..1) de aplicar --distort_image por chunk (padrão: $DISTORT_PROB)
      -j, --jobs N            Jobs em paralelo (padrão: $MAX_JOBS)
      --font-block-size N     Qtd. de fontes sorteadas por chunk (0 = todas)  (padrão: $FONT_BLOCK_SIZE)
  -f, --fonts "F1" "F2" ...   Lista de fontes (substitui o padrão)

Execução:
  -s, --start-from CHUNK      Retomar a partir deste chunk (ex: chunk_0005)
  -h, --help                  Exibe esta ajuda

Comportamento de skip:
  - O chunking só é refeito se o training_text mudou (verificado por md5)
  - Um chunk é pulado se o diretório de saída já contiver .lstmf

Exemplos:
  $0
  $0 --no-distort --start-from chunk_0010
  $0 -t /data/outro.txt -c 30000 --chunk-strategy charset
  $0 --fonts "GFS Didot" "Cardo" --exposures "-1 0 1"
  $0 --font-block-size 4 --distort-prob 0.7
EOF
  exit 0
}

# ===== PARSE DE ARGUMENTOS =====
CUSTOM_FONTS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--training-text)   TRAINING_TEXT="$2";    shift 2 ;;
    -c|--chunk-lines)     CHUNK_LINES="$2";      shift 2 ;;
       --chunk-strategy)  CHUNK_STRATEGY="$2";   shift 2 ;;
    -o|--out-root)        OUT_ROOT="$2";         shift 2 ;;
    -w|--work-root)       WORK_ROOT="$2";        shift 2 ;;
       --wordlist)        WORDLIST="$2";         shift 2 ;;
       --langdata-dir)    LANGDATA_DIR="$2";     shift 2 ;;
       --tessdata-dir)    TESSDATA_DIR="$2";     shift 2 ;;
       --fonts-dir)       FONTS_DIR="$2";        shift 2 ;;
    -l|--lang)            LANG="$2";             shift 2 ;;
    -p|--pages)           PAGES_PER_RUN="$2";    shift 2 ;;
       --ptsize)          PTSIZE="$2";           shift 2 ;;
       --exposures)       IFS=' ' read -r -a EXPOSURES <<< "$2"; shift 2 ;;
       --no-distort)      DISTORT=false;         shift ;;
  -j|--jobs)            MAX_JOBS="$2";         shift 2 ;;
  --distort-prob)    DISTORT_PROB="$2";    shift 2 ;;
       --font-block-size) FONT_BLOCK_SIZE="$2";  shift 2 ;;
    -s|--start-from)      START_CHUNK="$2";      shift 2 ;;
    -f|--fonts)
      shift
      while [[ $# -gt 0 && "$1" != -* ]]; do
        CUSTOM_FONTS+=("$1"); shift
      done ;;
    -h|--help) usage ;;
    *) echo "Opção desconhecida: $1" >&2; usage ;;
  esac
done

[[ ${#CUSTOM_FONTS[@]} -gt 0 ]] && FONTLIST=("${CUSTOM_FONTS[@]}")

# Valida FONT_BLOCK_SIZE
N_FONTS_TOTAL=${#FONTLIST[@]}
if [[ "$FONT_BLOCK_SIZE" -gt 0 && "$FONT_BLOCK_SIZE" -gt "$N_FONTS_TOTAL" ]]; then
  echo "⚠ --font-block-size $FONT_BLOCK_SIZE > total de fontes ($N_FONTS_TOTAL); usando todas."
  FONT_BLOCK_SIZE=0
fi

# Valida MAX_JOBS
if [[ ! "$MAX_JOBS" =~ ^[0-9]+$ ]] || [[ "$MAX_JOBS" -lt 1 ]]; then
  echo "✗ --jobs precisa ser um inteiro >= 1 (valor recebido: $MAX_JOBS)"
  exit 1
fi

DISTORT_FLAG=""
# NOTE: DISTORT_FLAG will be decided per-chunk using --distort-prob (0..1).
# If DISTORT is false, no chunk will have distortion regardless of the prob.

# ===== SETUP =====
LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "$OUT_ROOT" "$WORK_ROOT" "$LOG_DIR"

LOG_FILE="${LOG_DIR}/pipeline.log"
exec 1> >(tee -a "$LOG_FILE")
exec 2>&1

log_section() {
    echo ""
    echo "╔════════════════════════════════════════════════════════════╗"
    echo "║ $1"
    echo "╚════════════════════════════════════════════════════════════╝"
}
log()  { echo "[$(date '+%H:%M:%S')] $*"; }
skip() { log "--- SKIP: $*"; }

# ===== STAGE 0: PRÉ-REQUISITOS =====
log_section "STAGE 0: Pré-requisitos"

command -v python3    >/dev/null 2>&1 || { echo "✗ python3 não encontrado";    exit 1; }
command -v text2image >/dev/null 2>&1 || { echo "✗ text2image não encontrado"; exit 1; }
test -f "$TRAINING_TEXT" || { echo "✗ training_text não encontrado: $TRAINING_TEXT"; exit 1; }
test -f "$WORDLIST"      || echo "⚠ wordlist não encontrado: $WORDLIST"

echo "✓ Pré-requisitos OK"

# ===== STAGE 1: CHUNKING =====
log_section "STAGE 1: Chunking"

CHUNKS_DIR="$WORK_ROOT/chunks"
STAMP_FILE="$WORK_ROOT/.last_split_md5"
CURRENT_MD5=$(md5sum "$TRAINING_TEXT" | cut -d' ' -f1)
NEED_SPLIT=false

if [[ ! -f "$STAMP_FILE" ]] || [[ "$(cat "$STAMP_FILE")" != "$CURRENT_MD5" ]]; then
  NEED_SPLIT=true
fi
compgen -G "$CHUNKS_DIR/chunk_*" >/dev/null 2>&1 || NEED_SPLIT=true

if $NEED_SPLIT; then
  log "Dividindo $TRAINING_TEXT em chunks de $CHUNK_LINES linhas..."
  rm -rf "$CHUNKS_DIR"
  python3 chunk_manager.py \
      "$TRAINING_TEXT" \
      "$CHUNKS_DIR" \
      --strategy "$CHUNK_STRATEGY" \
      --chunk-lines "$CHUNK_LINES" \
      2>&1 | tee -a "$LOG_FILE"
  echo "$CURRENT_MD5" > "$STAMP_FILE"
else
  skip "Chunks já existem e o training_text não mudou."
fi

N_CHUNKS=$(ls -d "$CHUNKS_DIR/chunk_"* 2>/dev/null | wc -l)
echo "✓ $N_CHUNKS chunks disponíveis"
[[ "$N_CHUNKS" -eq 0 ]] && { echo "✗ Nenhum chunk criado!"; exit 1; }

# ===== STAGE 2: RENDERIZAÇÃO =====
log_section "STAGE 2: Renderização (text2image → .lstmf)"

RENDERED_DIR="${OUT_ROOT}/rendered"
mkdir -p "$RENDERED_DIR"

log "Fontes:     ${FONTLIST[*]}"
log "FontBlock:  ${FONT_BLOCK_SIZE} (0=todas)"
log "Exposures:  ${EXPOSURES[*]}"
log "Point size: $PTSIZE  |  Max pages: $PAGES_PER_RUN  |  Distort: $DISTORT"
log "Jobs:       $MAX_JOBS"

render_chunk() {
  local chunk_dir="$1"
  local chunk_id chunk_text chunk_output
  local leading rand cmp
  local DISTORT_FLAG_CHUNK=""
  local n_lstmf
  local -a CHUNK_FONTS
  local -a USING_EXPOSURES

  chunk_id=$(basename "$chunk_dir")
  chunk_text="$chunk_dir/text.txt"
  chunk_output="${RENDERED_DIR}/${chunk_id}"

  # Seleciona subconjunto de fontes por chunk (se FONT_BLOCK_SIZE > 0)
  if [[ "$FONT_BLOCK_SIZE" -gt 0 ]]; then
    mapfile -t CHUNK_FONTS < <(printf '%s\n' "${FONTLIST[@]}" | shuf | head -n "$FONT_BLOCK_SIZE")
  else
    CHUNK_FONTS=("${FONTLIST[@]}")
  fi
  log "  -> [${chunk_id}] fontes (${#CHUNK_FONTS[@]}): ${CHUNK_FONTS[*]}"

  leading="${LEADINGS_WEIGHTED[$RANDOM % ${#LEADINGS_WEIGHTED[@]}]}"

  # Decide per-chunk whether to enable --distort_image based on DISTORT and DISTORT_PROB
  if $DISTORT; then
    # generate random float in [0,1)
    rand=$(awk 'BEGIN {srand(); printf("%.6f\n", rand())}')
    cmp=$(awk -v r="$rand" -v p="$DISTORT_PROB" 'BEGIN {print (r < p) ? 1 : 0}')
    if [[ "$cmp" -eq 1 ]]; then
      DISTORT_FLAG_CHUNK="--distort_image"
      log "  -> [${chunk_id}] distorção: ON (rand=$rand < prob=$DISTORT_PROB)"
    else
      log "  -> [${chunk_id}] distorção: OFF (rand=$rand >= prob=$DISTORT_PROB)"
    fi
  else
    log "  -> [${chunk_id}] distorção global desativada (--no-distort)"
  fi

  USING_EXPOSURES=("${EXPOSURES[@]}")
  if [[ "$FONT_BLOCK_SIZE" -gt 0 ]]; then
    mapfile -t USING_EXPOSURES < <(printf '%s\n' "${USING_EXPOSURES[@]}" | shuf | head -n "$FONT_BLOCK_SIZE")
  fi
  log "  -> [${chunk_id}] exposições (${#USING_EXPOSURES[@]}): ${USING_EXPOSURES[*]}"

  python3 -m tesstrain \
      --fontlist "${CHUNK_FONTS[@]}" \
      --langdata_dir "$LANGDATA_DIR" \
      --tessdata_dir "$TESSDATA_DIR" \
      --lang "$LANG" \
      --training_text "$chunk_text" \
      --fonts_dir "$FONTS_DIR" \
      --wordlist "$WORDLIST" \
      --maxpages "$PAGES_PER_RUN" \
      --exposures "${USING_EXPOSURES[@]}" \
      --ptsize "$PTSIZE" \
      --output_dir "$chunk_output" \
      --linedata_only \
      --leading "$leading" \
      ${DISTORT_FLAG_CHUNK} \
      || {
        echo "⚠ Falha ao renderizar $chunk_id"
        return 1
      }

  n_lstmf=$(find "$chunk_output" -name "*.lstmf" | wc -l)
  log "✓ $chunk_id — $n_lstmf .lstmf gerados"
  return 0
}

FOUND_START=false
[[ -z "$START_CHUNK" ]] && FOUND_START=true
RUNNING_JOBS=0
FAILED_JOBS=0

for chunk_dir in "$CHUNKS_DIR/chunk_"*; do
  chunk_id=$(basename "$chunk_dir")
  chunk_text="$chunk_dir/text.txt"
  chunk_output="${RENDERED_DIR}/${chunk_id}"

  # Controle de start-from
  if ! $FOUND_START; then
    if [[ "$chunk_id" == "$START_CHUNK" ]]; then
      FOUND_START=true
    else
      skip "Antes de $START_CHUNK — pulando $chunk_id"
      continue
    fi
  fi

  # Skip se já tem .lstmf
  if compgen -G "$chunk_output/*.lstmf" >/dev/null 2>&1; then
    skip "$chunk_id já tem .lstmf"
    continue
  fi

  mkdir -p "$chunk_output"
  log "Renderizando $chunk_id..."
  render_chunk "$chunk_dir" &
  RUNNING_JOBS=$((RUNNING_JOBS + 1))

  if (( RUNNING_JOBS >= MAX_JOBS )); then
    if ! wait -n; then
      FAILED_JOBS=$((FAILED_JOBS + 1))
    fi
    RUNNING_JOBS=$((RUNNING_JOBS - 1))
  fi
done

while (( RUNNING_JOBS > 0 )); do
  if ! wait -n; then
    FAILED_JOBS=$((FAILED_JOBS + 1))
  fi
  RUNNING_JOBS=$((RUNNING_JOBS - 1))
done

if (( FAILED_JOBS > 0 )); then
  echo "✗ $FAILED_JOBS chunk(s) falharam. Veja o log para detalhes: $LOG_FILE"
  exit 1
fi

# ===== STAGE 3: GERAR LIST.TRAIN =====
log_section "STAGE 3: Gerar list.train"

LIST_TRAIN="${OUT_ROOT}/list.train"
find "$RENDERED_DIR" -name "*.lstmf" | sort > "$LIST_TRAIN"

N_LSTMF_TOTAL=$(wc -l < "$LIST_TRAIN")
echo "✓ $N_LSTMF_TOTAL arquivos .lstmf em $LIST_TRAIN"

# ===== RESUMO =====
echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║ ✓ PIPELINE COMPLETA                                        "
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "Próximo passo — treinar:"
echo ""
echo "  lstmtraining \\"
echo "    --train_listfile  $LIST_TRAIN \\"
echo "    --oldmodel        ./data/migne/migne.traineddata \\"
echo "    --output_dir      ./data/checkpoints \\"
echo "    --max_iterations  100000"
echo ""
echo "Logs: $LOG_FILE"
