# Guia: Uso da CLI para geração de imagens e fine-tuning (resumo e melhorias)

Data: 2026-04-29

Este documento resume o que foi testado no repositório, explica o comando que você usou, descreve o comportamento atual do wrapper `tesstrain` e sugere melhorias práticas e workflows para treinar/finetunar modelos quando se gera datasets a partir de N fontes × N tamanhos.

## 1) Comando usado (exato)

```bash
python -m tesstrain \
  --fontlist "GFS Didot" \
  --fonts_dir /usr/share/fonts \
  --langdata_dir ./langdata_lstm-main \
  --tessdata_dir ./langdata_lstm-main \
  --lang grc \
  --training_text ./langdata_lstm-main/migne/migne.training_text \
  --wordlist ./langdata_lstm-main/migne/migne.wordlist \
  --maxpages 10 \
  --exposures -1 0 1 \
  --ptsize 11 \
  --save_box_tiff \
  --linedata_only \
  --distort_image \
  --extract_font_properties \
  --output_dir ./data/migne-ground-truth
```

O comando chama o pacote `tesstrain` (módulo `__main__`) que monta um contexto (`TrainingArguments`) e executa as fases: inicialização do fontconfig, Phase I (text2image), Phase UP (unicharset), Phase E (extrair features) e move os arquivos `.lstmf` para o `output_dir`.

Observações rápidas:
- `--save_box_tiff` instrui a manter .box/.tif no output.
- `--linedata_only` indica que apenas LSTM data é necessária (skip de fases extras não relacionadas).
- `--training_text` e `--wordlist` substituem os arquivos padrão do `langdata_dir`.
- `--lang grc` seleciona parâmetros específicos de língua/Script (fonts/exposures defaults, norm_mode, etc.).

## 2) Onde os artefatos vão parar

- `--output_dir` (ctx.output_dir) recebe os `.tif`, `.box`, `.lstmf` e um arquivo `<lang>.training_files.txt`.
- O wrapper cria internamente um `training_dir` temporário. Ao final, arquivos relevantes são movidos para `output_dir`.

Ex.: após rodar o comando com `--output_dir ./data/migne-ground-truth` você terá:
- `./data/migne-ground-truth/*.tif` (renderizados)
- `./data/migne-ground-truth/*.box`
- `./data/migne-ground-truth/*.lstmf` (se `phase_E_extract_features` foi executado)
- `./data/migne-ground-truth/grc.training_files.txt`

## 3) Geração de `.gt.txt`

O wrapper não gera `.gt.txt` automaticamente a partir de `.box` — existe no repositório o script `generate_gt_from_box.py` que converte um `.box` em um `.gt.txt`.

Exemplo (batch):
```bash
OUT=./data/migne-ground-truth
for b in "$OUT"/*.box; do
  python3 generate_gt_from_box.py -t "${b%.box}.gt.txt" -b "$b"
done
```

## 4) Workflow recomendado para N fontes × N tamanhos

Problema: gerar combinatorialmente vários fonts × ptsizes × exposures e manter dataset organizado.

Recomendações práticas:

- Estrutura de saída por `output_dir/<font>/<ptsize>/...` para evitar diretórios superlotados e facilitar amostragem/oversample.
- Gerar `.box`/`.tif` por grupo e produzir `.gt.txt` imediatamente.
- Manter `--save_box_tiff` durante geração para reprocessos.
- Usar `--maxpages` pequeno para testes e grande para execução final.

Exemplo de script de batch (bash) para muitas fontes/ptsizes/exposures (modelo):
```bash
OUTROOT=./data/migne-ground-truth
FONTS=("GFS Didot" "GFS Bodoni")
PTS=(11 13 15)
EXPOSURES=(-1 0 1)
for font in "${FONTS[@]}"; do
  for pts in "${PTS[@]}"; do
    sub="$OUTROOT/$(echo "$font" | tr ' ' '_' )/pt$pts"
    mkdir -p "$sub"
    PYTHONPATH=./src python -m tesstrain \
      --fontlist "$font" \
      --fonts_dir /usr/share/fonts \
      --langdata_dir ./langdata_lstm-main \
      --tessdata_dir ./langdata_lstm-main \
      --lang grc \
      --training_text ./langdata_lstm-main/migne/migne.training_text \
      --wordlist ./langdata_lstm-main/migne/migne.wordlist \
      --maxpages 2000 \
      --exposures -1 0 1 \
      --ptsize $pts \
      --save_box_tiff --linedata_only --distort_image --output_dir "$sub"
    # gerar gt
    for b in "$sub"/*.box; do
      python3 generate_gt_from_box.py -t "${b%.box}.gt.txt" -b "$b"
    done
  done
done
```

Observação: para datasets muito grandes, gere os arquivos em subdiretórios por volume/hash para evitar limites de FS e lentidão.

## 5) Melhorias práticas detectadas no código (sugestões de implementação)

1. Flag `--output_structure` ou `--group-by`
   - Permitir especificar `--group-by=font,ptsize` e o wrapper cria subdiretórios automaticamente ao invés de jogar tudo num único `output_dir`.

2. Flag `--fontlist-file` / `--fonts-from-dir`
   - Aceitar um arquivo com lista de fontes (uma por linha) para grandes listas, evitando invocar a CLI com muitos args.

3. Flags para combinações automáticas `--ptsizes 10,12,14` e `--exposures -1..1` ou `--exposures "-1,0,1"`
   - Fazer o wrapper iterar internamente e gerar subdirs por combinação.

4. `--phase` para controlar até onde executar
   - Ex.: `--phase I` apenas text2image, `--phase IUP` includes UP, `--phase IUP+E` full pipeline. Útil para só gerar `.box`/`.tif` sem extrair features.

5. `--generate-gt` boolean
   - Se passado, gerar `.gt.txt` automaticamente após a text2image com a mesma lógica do `generate_gt_from_box.py`.

6. `--convert-to-png` e `--png-quality/--png-dpi`
   - Um flag que automaticamente roda conversão `.tif`→`.png` usando Pillow ou imagemagick, se o usuário preferir PNGs no ground truth.

7. Paralelização e throttling
   - Adicionar `--workers N` para paralelizar `text2image` por fontes/pags (o generate.py já usa ThreadPoolExecutor em Phase I mas um nível mais alto que itera combinações seria útil).

8. Dry-run e `--list-output-plan`
   - Gerar plano e estimativa de espaço/arquivo count antes de executar.

9. Progress indicators mais granulares e logs explícitos de output_dir

10. Opção para agrupar por fonte/ptsize e gerar um manifest central (CSV/TSV) com colunas: file, font, ptsize, exposure, gt_path — facilita criação do `all-lstmf` e treino.

## 6) Finetuning a partir de `grc` usando os dados gerados

Fluxo resumido (Makefile):

1. Gere `data/migne-ground-truth/` com `.tif` + `.gt.txt` (como acima).
2. Rode `make MODEL_NAME=migne lists` (ou `make START_MODEL=grc MODEL_NAME=migne lists`) — o Makefile chamará `generate_eval_train.py` juntando `all-lstmf` e criando `list.train` e `list.eval`.
3. Rode `make START_MODEL=grc MODEL_NAME=migne training` para iniciar `lstmtraining --continue_from ...` e salvar checkpoints em `data/migne/checkpoints`.

Notas sobre parâmetros:
- Ajuste `MAX_ITERATIONS` ou `EPOCHS` via variáveis de ambiente/Makefile.
- `START_MODEL=grc` ativa um caminho no Makefile que extrai o `lstm-unicharset` do `grc.traineddata` e chama `merge_unicharsets` antes do treinamento.

## 7) Ferramentas auxiliares que já adicionei no repositório

- `scripts/generate_wordlist.py` — gera `wordlist` ordenado por frequência a partir de `training_text`

## 8) Checklist final para executar a geração completa

1. Verificar espaço disponível e estrutura de saída prevista.
2. Decidir estrutura de saída (flat vs por fonte/ptsize). Recomendo por fonte/ptsize.
3. Gerar wordlist (se ainda não tiver): `python3 scripts/generate_wordlist.py ...`
4. Rodar o wrapper com `--output_dir` apontando para raiz final (ou subdir) — testar com `--maxpages 10`.
5. Gerar `.gt.txt` dos `.box` (ou usar `--generate-gt` caso implemente a melhoria).
6. Rodar `make ... lists` e `make ... training` com `START_MODEL=grc` para finetuning.

## 9) Próximos passos que posso executar para você

- aplicar um patch que adiciona `--generate-gt` e `--group-by` ao wrapper e ao argumento parser, ou
- criar um script de orchestration (bash/python) pronto para gerar N fontes × M ptsizes com output organizado, ou
- executar a geração completa para um conjunto definido de fontes/ptsizes (se você confirmar `--maxpages` e houver espaço).

Escolha uma das ações acima (ou diga que prefere apenas o documento) e eu executo em seguida.

## 10) Mapeamento exato: onde os arquivos langdata são consumidos no código

- `*.wordlist` (ex.: `migne.wordlist` / `lat.wordlist`)
   - Usado por: `src/tesstrain/generate.py` → função `make_lstmdata()` quando chama `combine_lang_model --words <lang_prefix>.wordlist`.
   - Local: `make_lstmdata(ctx)` — linhas que constroem `lang_prefix = f'{ctx.langdata_dir}/{ctx.lang_code}/{ctx.lang_code}'` e passam `--words`.

- `*.unicharset` (ex.: `lat.unicharset`)
   - Produzido/consumido por: `src/tesstrain/generate.py` → `phase_UP_generate_unicharset()` executa `unicharset_extractor` e escreve `ctx.unicharset_file` (`{lang}.unicharset`).
   - Também empregado como entrada em `combine_lang_model --input_unicharset` dentro de `make_lstmdata()`.

- `*.xheights` (ex.: `Latin.xheights`)
   - Usado por: `src/tesstrain/generate.py` → `phase_UP_generate_unicharset()` chama `set_unicharset_properties -X <ctx.xheights_file> --script_dir=<ctx.langdata_dir>`.
   - O arquivo xheights final é escrito em `ctx.training_dir/{lang}.xheights` e é verificado no fluxo.

- `okfonts.txt` (per‑language file listing fonts)
   - Estado atual: presente em `langdata` (ex.: `langdata_lstm-main/<lang>/okfonts.txt`) mas _não_ é automaticamente carregado pelo wrapper.
   - Onde agir: `src/tesstrain/arguments.py` → `verify_parameters_and_handle_defaults(ctx)` ou `src/tesstrain/language_specific.py` → `set_lang_specific_parameters(ctx, lang)` são pontos ideais para implementar auto‑carregamento.

## 11) Sugestões de implementação (baixa complexidade, alto impacto)

1) Auto‑carregar `okfonts.txt` quando `--fontlist` não for fornecido

Pseudocódigo (implementar em `verify_parameters_and_handle_defaults`):

```
okfonts_paths = [
   f'{ctx.langdata_dir}/{ctx.lang_code}/{ctx.lang_code}.okfonts.txt',
   f'{ctx.langdata_dir}/{ctx.lang_code}/okfonts.txt',
]
for p in okfonts_paths:
   if Path(p).exists():
      fonts = [line.strip() for line in Path(p).read_text(encoding='utf-8').splitlines() if line.strip()]
      if fonts:
         ctx.fonts = fonts
         break
# Fallback continua sendo o comportamento atual (language_specific defaults)
```

Motivo: evita passar manualmente listas longas via CLI e centraliza fontes oficiais por linguagem.

2) `--fontlist-file` (aceitar arquivo com uma fonte por linha)

- Leitura simples no início do parse de argumentos; aceita caminhos locais ou dentro de `langdata_dir/<lang>/`.

3) `--ptsizes` e `--exposures` como listas/intervalos

- Ex.: `--ptsizes 10,12,14` ou `--exposures -2..2` — o wrapper expande internamente e itera combinações.

4) `--group-by` / `--output-structure` para organização automática

- Ex.: `--group-by font,ptsize` cria subpastas `output_dir/<font>/<ptsize>/...` antes de executar a geração para aquela combinação.

5) `--phase` granular (I, UP, E, train)

- Permitir `--phase I` gerar só .tif/.box; `--phase IUP` inclui unicharset; `--phase IUP+E` completa geração de `.lstmf`.

6) `--generate-gt` (boolean)

- Se passado, ao final de Phase I gerar `.gt.txt` para cada `.box` usando a lógica de `generate_gt_from_box.py` (padrão já existente).

7) Manifest CSV/TSV e `--manifest` flag

- Gerar um arquivo `manifest.csv` com colunas: filepath,font,ptsize,exposure,gt_path — útil para treinos/curadoria/external pipelines.

8) Workers / Throttling

- Adicionar `--workers N` para controlar o número global de threads/processos ao gerar muitas combinações; `phase_I_generate_image` já usa ThreadPoolExecutor por fontes, mas o wrapper pode paralelizar por combinação externa.

## 12) Exemplo de alteração pontual (onde tocar no código)

- `src/tesstrain/arguments.py`
   - Adicionar argumentos: `--fontlist-file`, `--ptsizes`, `--group-by`, `--phase`, `--generate-gt`, `--workers`, `--manifest`.
   - Dentro de `verify_parameters_and_handle_defaults(ctx)`, implementar leitura de `fontlist-file` e auto‑carregar `okfonts.txt` como mostrado acima.

- `src/tesstrain/wrapper.py` (função `run_from_context`)
   - Expandir as combinações quando `ptsizes`/`fonts`/`exposures` são listas, criar subdirs conforme `--group-by`, e então chamar `phase_I_generate_image` por combinação (mantendo `par_factor`/`workers`).

## 13) Pequeno roteiro de implementação (ordinado, com nível de esforço)

1) Low effort (minutes): Add `--fontlist-file` and implement reading into `ctx.fonts`.
2) Low‑Medium (30–90m): Auto‑load `okfonts.txt` fallback in `verify_parameters_and_handle_defaults`.
3) Medium (1–3h): Implement `--generate-gt` to call `generate_gt_from_box.py` internally after Phase I (reuse script logic as library function or invoke subprocess).
4) Medium (1–3h): Add `--ptsizes`/`--exposures` expansion and `--group-by` folder creation in `wrapper.run`.
5) Larger (few hours): Add `--manifest` generation and `--workers` orchestration across combinations; add unit tests for argument parsing and small smoke runs that do not require external Tesseract binaries (mock run_command).

## 14) Verificação rápida — sanity checklist (após implementar mudanças)

- Lint/flake8 on edited files.
- Run static unit test for argument parsing (create tests for `--fontlist-file` and `okfonts` auto load).
- Minimal smoke test (no Tesseract): run `python -m tesstrain` with `--maxpages 0` or mock `text2image` (or set `PTSIZE=0`) to check code paths that expand combinations and create directories.

## 15) Conclusão e próxima ação

Escolha o próximo passo:

- (A) Quero que você apenas mantenha este `docs/cli_training_guidelines.md` (já salvo) e implante um patch mínimo que implemente `--fontlist-file` e `okfonts.txt` auto‑load. (eu farei o patch e rodarei checagens locais)
- (B) Quero que você implemente também `--generate-gt` e `--group-by` junto com o `--ptsizes` expansion. (maior mudança, farei em etapas com checkpoints)
- (C) Apenas gere um script pronto em bash/python que invoque a CLI para N fontes × M ptsizes usando a estrutura recomendada (sem editar o repositório).

Diga qual opção prefere e eu procedo.
