# Pipeline BibliothecaPatristica — Documentação Técnica

## Contexto do Projeto

Projeto de digitalização e OCR do corpus completo do **Migne** (Patrologia Latina, Patrologia Graeca, Patrologia Orientalis), com o objetivo de criar a primeira biblioteca digital patrística completa em português, disponível em https://fabio3rs.github.io/BibliothecaPatristica.

O corpus tem ~362.000 linhas de 300 volumes já processadas (sessão 1), cobrindo PL, PG e PO. O texto é majoritariamente latim e grego politônico do século XIX (tipografia Didot da Imprimerie Royale), com ocorrências de siríaco, francês, alemão (Fraktur) e latim medieval.

**Stack:**
- OCR base: Tesseract 5.3.4
- OCR de refinamento: Qwen via Ollama (local) e GPT-5 via OpenAI API
- Banco de dados: SQLite com WAL
- Renderização sintética: Cairo + Pango com fonte GFS Didot
- Treinamento: lstmtraining (Tesseract finetuning)
- Servidor: Astro + PageFind (GitHub Pages)

---

## Schema do Banco SQLite (`ocr.db`)

```sql
CREATE TABLE sessions (
    id          INTEGER PRIMARY KEY,
    created_at  TEXT DEFAULT (datetime('now')),
    updated_at  TEXT DEFAULT (datetime('now')),
    description TEXT,
    sample_size INTEGER,
    volumes     TEXT   -- JSON list
);

CREATE TABLE lines (
    id              INTEGER PRIMARY KEY,
    session_id      INTEGER REFERENCES sessions(id),
    page_id         TEXT,          -- ex: "PG009-217"
    volume          TEXT,          -- ex: "PG001"
    image_path      TEXT,
    line_index      INTEGER,
    bbox            TEXT,          -- JSON {x, y, w, h}
    line_image      BLOB,          -- crop PNG bytes
    tesseract_text  TEXT,
    qwen_text       TEXT,
    detected_lang   TEXT,
    agreement_score REAL,
    reviewed_text   TEXT,
    status          TEXT DEFAULT 'pending',
    created_at      TEXT DEFAULT (datetime('now')),
    updated_at      TEXT DEFAULT (datetime('now'))
);
```

---

## Scripts da Pipeline

### `sample.py`
Ingesta volumes do Migne: amostra aleatória de páginas por volume, extrai linhas via Tesseract, salva crops PNG + texto no banco. Balanceamento implícito PG/PL por volume (uniforme).

### `infer.py`
Inferência em batch via Ollama (Qwen) ou OpenAI API. Suporta múltiplos workers paralelos com reserva atômica de lotes via `UPDATE ... RETURNING` (SQLite WAL). Calcula `agreement_score` (Levenshtein normalizado) entre Tesseract e LLM. Aplica `strip_think()` para remover blocos `<think>` do Qwen3.

**Decisões importantes:**
- `agreement_score = 1.0` → ground truth confiável para treino
- `agreement_score >= 0.85` → confiável com ressalvas (diacríticos podem diferir)
- `agreement_score < 0.85` → revisar manualmente ou descartar para treino
- Linhas com `detected_lang NOT IN ('Latin', 'Greek', 'unknown')` → excluir do treino (siríaco, Fraktur, cirílico — maioria é falsa detecção do OSD)

### `export_training.py`
Exporta pares (PNG crop, `.gt.txt`) do banco para treino do Tesseract. Estratificação por volume e balanceamento PG/PL:

```python
# Filtra linhas confiáveis
WHERE agreement_score = 1.0          # só score perfeito
  AND status = 'inferred'
  AND detected_lang IN ('Latin', 'Greek', 'unknown')
  AND LENGTH(qwen_text) > 10
  AND LENGTH(qwen_text) < 300
  AND qwen_text NOT LIKE '%Digitized%'
  AND qwen_text NOT GLOB '[0-9]*'
```

Resultado: ~26.877 linhas únicas com score 1.0 disponíveis; exportação usa ~7.796 linhas (500/volume, balanceado PG/PL).

### `render_synthetic.py`
Gera linhas sintéticas limpas a partir dos XMLs anotados do Migne usando Cairo + Pango com GFS Didot. Estrutura de entrada: `teste/PG001/text/*.txt` (XMLs com anotação de script e tipo de bloco).

**Fontes calibradas:**
- Texto principal: `GFS Didot 13`
- Aparato crítico: `GFS Didot 9`
- Letter spacing: -256 (latino), -384 (grego — mais comprimido no Migne)

O corpus XML tem **16.077.335 linhas** disponíveis. Com `--per-volume 500` usa ~5% do corpus. Cada rodada com seed diferente acessa texto genuinamente novo.

### `synth_augment.py`
Augmentação de linhas sintéticas com degradações calibradas para o Migne:

- **`clean_scan`**: variação mínima — âncora de treino
- **`migne_typical`**: caso médio — ink spread, ondulação, ruído de scanner
- **`migne_degraded`**: volumes antigos — foxing, borrão maior
- **`apparatus`**: aparato crítico — fonte menor, degradação intensa

Degradações implementadas: contraste/brilho, ink spread (tinta que "vaza"), waviness (ondulação de página), foxing (manchas de oxidação), DPI jitter, blur gaussiano, ruído gaussiano.

### `box_gen.py`
Gera arquivos `.box` no formato WordStr para o lstmtraining. O formato WordStr usa transcrição space-delimited após `#`:

```
WordStr 0 0 W H 0 #t r a n s c r i ç ã o   a q u i
```

### `genimglstm.sh`
Converte pares (PNG + `.box`) em `.lstmf` via `tesseract lstm.train`, em paralelo com `xargs -P`. Com NVMe PCIe4 e 24 cores, cada arquivo leva ~20ms → 80k arquivos em ~14 minutos.

**Atenção:** limite de ~10M arquivos por diretório no ext4. Usar subdiretórios (`out/`) para volumes grandes.

---

## Pipeline de Treinamento do Modelo Migne

### Estrutura de arquivos

```
trainmodels/
  lat.traineddata       # modelo base (tessdata_best)
  lat.lstm              # extraído com combine_tessdata -e
  lat.unicharset        # extraído com combine_tessdata -e
  grc.traineddata
  grc.lstm
  grc.unicharset
  migne.unicharset      # fusão lat + grc via merge_unicharsets
  migne/
    migne.traineddata   # modelo base (só unicharset, sem pesos)
  output/
    migne_*.checkpoint  # checkpoints do lstmtraining
```

### Passo 1: Extrair componentes dos modelos base

```bash
combine_tessdata -e lat.traineddata lat.lstm
combine_tessdata -e grc.traineddata grc.lstm
combine_tessdata -e lat.traineddata lat.lstm-unicharset
combine_tessdata -e grc.traineddata grc.lstm-unicharset
mv lat.lstm-unicharset lat.unicharset
mv grc.lstm-unicharset grc.unicharset
merge_unicharsets lat.unicharset grc.unicharset migne.unicharset
```

### Passo 2: Gerar migne.traineddata base (só unicharset, sem pesos)

```bash
combine_lang_model \
  --input_unicharset migne.unicharset \
  --script_dir /usr/share/tesseract-ocr/5/tessdata/ \
  --lang migne \
  --output_dir ./migne/
```

### Passo 3: Gerar dados de treino

```bash
# Linhas reais do banco
python export_training.py --per-volume 500

# Linhas sintéticas limpas
python render_synthetic.py \
  --root ./teste \
  --output ./synthetic_lines \
  --font-greek "GFS Didot 13" \
  --font-latin "GFS Didot 13" \
  --font-apparatus "GFS Didot 9" \
  --per-volume 1000 \
  --seed 42 \
  --workers 6

# Augmentação com degradações do Migne
python synth_augment.py \
  --input ./synthetic_lines \
  --output ./training_augmented \
  --variants 4 --clean --workers 8

# Geração de .box
python box_gen.py training_augmented -j 24

# Geração de .lstmf
bash genimglstm.sh
```

### Passo 4: Gerar listas de treino e avaliação

```bash
find training_augmented -name "*.lstmf" | shuf > all.lstmf.list
TOTAL=$(wc -l < all.lstmf.list)
TRAIN=$(( TOTAL * 90 / 100 ))
head -n "$TRAIN" all.lstmf.list > list.train.lstmf
tail -n +"$((TRAIN + 1))" all.lstmf.list > list.eval.lstmf
```

### Passo 5: Finetuning

Partindo do `grc.lstm` (melhor base para corpus grecolatino):

```bash
mkdir -p trainmodels/output

lstmtraining \
  --continue_from trainmodels/grc.lstm \
  --old_traineddata trainmodels/grc.traineddata \
  --traineddata trainmodels/migne/migne.traineddata \
  --train_listfile list.train.lstmf \
  --eval_listfile list.eval.lstmf \
  --model_output trainmodels/output/migne \
  --max_iterations 200000
```

### Passo 6: Empacotar modelo final

```bash
# Usa o checkpoint com menor BCER (número no nome do arquivo)
lstmtraining --stop_training \
  --continue_from trainmodels/output/migne_BCER_ITER.checkpoint \
  --traineddata trainmodels/migne/migne.traineddata \
  --model_output trainmodels/migne_final.lstm

combine_tessdata -o trainmodels/migne.traineddata \
  trainmodels/migne_final.lstm
```

### Passo 7: Testar

```bash
tesseract teste/PG001/images/PG001-018.png output \
  -l migne \
  --tessdata-dir ./trainmodels \
  --psm 6
```

---

## Métricas de Treino

- **BCER** (Character Error Rate): alvo < 5% para material histórico; atual ~7% na rodada 1
- **BWER** (Word Error Rate): tipicamente ~2x o BCER
- **rms / delta**: monitorar estabilidade — delta caindo indica convergência
- Interromper quando BCER eval parar de cair ou começar a subir (overfitting)

---

## Estratégia de Rodadas Progressivas

Com 16M linhas disponíveis nos XMLs e ~5% usados na rodada 1:

```
Rodada 1: --per-volume 500,  seed 42   → ~819k sintéticos
Rodada 2: --per-volume 1000, seed 1337 → texto genuinamente novo
Rodada 3: --per-volume 2000, seed 9999 → cobertura crescente
```

Cada rodada continua do melhor checkpoint da anterior. As linhas revisadas manualmente acumuladas devem ser injetadas com oversample (3-4x repetição na `list.train.lstmf`) por serem o ground truth mais confiável.

---

## Proporção Recomendada do Dataset de Treino

```
Sintéticos GFS Didot (limpos + augmentados):  ~60%
Reais score = 1.0 do banco:                   ~25%
Reais revisados manualmente:                  ~15% (com oversample 3-4x)
```

---

## Decisões de Projeto

**Por que partir do `grc.lstm` e não do `lat.lstm`?**
O grego politônico é o charset mais difícil e o modelo `grc` já conhece espíritos, acentos e iota subscrito. O finetuning expande para latim Didot + grego Didot simultaneamente.

**Por que score = 1.0 apenas para treino?**
Linhas com score < 1.0 têm divergências reais — diacríticos trocados, letras similares confundidas, alucinações da LLM. Para treino do Tesseract qualquer erro no ground truth é veneno; para leitura humana na biblioteca é aceitável com o aviso de qualidade já presente no site.

**Por que dados sintéticos dominam?**
O Tesseract base nunca viu a fonte Didot do Migne em volume suficiente — os erros são sistemáticos e ligados à fonte, não à degradação. Sintetizar com GFS Didot correta resolve o problema na raiz.

**Por que `detected_lang = 'Arabic'` captura o siríaco?**
O OSD do Tesseract confunde siríaco com árabe por similaridade visual de glifos RTL cursivos. As páginas siríacas reais (ex: PG001 p.190, Epistola de Clemente Romano) são identificadas como Arabic — o filtro as exclui corretamente.

---

## Ambiente

```
OS: Ubuntu 24 (Linux)
CPU: AMD Ryzen 5900X (12c/24t)
RAM: 128GB
Storage: NVMe PCIe4
GPU: AMD RX 7900XTX 24GB (ROCm — não usado no lstmtraining)
Tesseract: 5.3.4 (sem OpenCL — GPU não acelera lstmtraining)
tessdata: /usr/share/tesseract-ocr/5/tessdata/
Python: venv com opencv, cairo, pango, sqlite3, requests
```

---

## Problemas Conhecidos e Soluções

**`Serialize failed` / `Failed to write .lstmf`**
Limite de entradas por diretório no ext4 (~10M). Solução: usar subdiretório `out/` ou estrutura `out/XX/` por hash do nome.

**`Encoding of string failed`**
Caracteres fora do `migne.unicharset`: `☩` (cruz de malta), `ꝫ` `ʒ` (abreviações medievais), `÷` (separador), combinantes soltos (`͂` sem base), `\uFFFD` (replacement character), `­` (soft hyphen). O modelo pula essas linhas (`skip ratio`). Adicionar ao unicharset na próxima rodada ou filtrar no `box_gen.py`.

**`lstm_recognizer_->Load` assert fail**
O `migne.traineddata` não tem pesos — só o unicharset. É necessário empacotar o checkpoint com `lstmtraining --stop_training` + `combine_tessdata -o` antes de usar para inferência.

**Alucinações da LLM em linhas difíceis**
Linhas com degradação severa: a LLM confabula texto plausível em latim/grego que não corresponde ao impresso. Solução: usar apenas score = 1.0 para treino; as linhas difíceis entram só como dado de avaliação.
