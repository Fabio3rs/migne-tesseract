#!/usr/bin/env bash
# Verifica dependências para a pipeline de treino Tesseract neste repositório
# Saída: 0 se tudo OK, >0 caso contrário

set -euo pipefail

missing=0
need_cmds=(tesseract lstmtraining unicharset_extractor combine_tessdata merge_unicharsets lstmeval combine_lang_model wget)

echo "Verificando comandos essenciais..."
for cmd in "${need_cmds[@]}"; do
  if command -v "$cmd" >/dev/null 2>&1; then
    echo "  OK: $cmd"
  else
    echo "  MISSING: $cmd"
    missing=$((missing+1))
  fi
done

echo
echo "Verificando Python 3 e pacotes (Pillow, numpy, opencv, requests, sqlite3, cairocffi/pycairo)..."
PY=python3
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "  MISSING: python3"
  missing=$((missing+1))
else
  pkgs=(PIL numpy cv2 requests sqlite3)
  for p in "${pkgs[@]}"; do
    if "$PY" -c "import ${p}" >/dev/null 2>&1; then
      echo "  OK: python package ${p}"
    else
      echo "  MISSING: python package ${p}"
      missing=$((missing+1))
    fi
  done
  # check for cairo/pango binding (try cairocffi or pycairo)
  if "$PY" -c "import cairocffi" >/dev/null 2>&1 || "$PY" -c "import cairo" >/dev/null 2>&1; then
    echo "  OK: cairo python bindings (cairocffi/pycairo)"
  else
    echo "  MISSING: cairo python bindings (cairocffi or pycairo)"
    missing=$((missing+1))
  fi
fi

echo
echo "Verificando presença de arquivos e scripts no repositório..."
files=(Makefile generate_line_box.py generate_wordstr_box.py generate_eval_train.py shuffle.py langdata_lstm-main)
for f in "${files[@]}"; do
  if [ -e "$f" ]; then
    echo "  OK: $f"
  else
    echo "  MISSING: $f"
    missing=$((missing+1))
  fi
done

echo
echo "Checando fonte GFS Didot instalada (procura por 'GFS Didot')..."
if command -v fc-list >/dev/null 2>&1 && fc-list | grep -i "gfs didot" >/dev/null 2>&1; then
  echo "  OK: GFS Didot encontrada"
else
  echo "  AVISO: fonte GFS Didot não encontrada via fc-list (pode ser necessária para render_synthetic.py)."
  echo "         Você pode instalar a fonte ou ajustar o script para usar outra fonte disponível."
fi

echo
echo "Observações adicionais:"
echo " - A pipeline espera pares de arquivos com o mesmo prefixo: <nome>.png e <nome>.gt.txt dentro do diretório de ground-truth (ver Makefile)."
echo " - O Makefile e os scripts assumem que você tem binários de treino do Tesseract (lstmtraining, unicharset_extractor, combine_tessdata, merge_unicharsets, lstmeval, combine_lang_model)."
echo " - Você deve fornecer modelos base (por exemplo lat.traineddata e grc.traineddata) no diretório apontado por TESSDATA ou ajustar a variável TESSDATA no Makefile."
echo " - Se pretende usar rendering sintético: instale GFS Didot e dependências do Cairo/Pango; ver pipeline_bibliotheca_patristica.md"

if [ "$missing" -eq 0 ]; then
  echo
  echo "Tudo mínimo presente — você pode trazer os pares .png + .gt.txt e rodar a pipeline (veja Makefile e pipeline_bibliotheca_patristica.md)."
  exit 0
else
  echo
  echo "Faltam $missing itens essenciais. Veja mensagens acima."
  exit 2
fi
