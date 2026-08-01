# Análise de contexto de caracteres e diacríticos

Este conjunto de scripts mede a exposição textual relevante para o treinamento
LSTM sem alterar o corpus. Por padrão, cada entrada é normalizada **em memória**
para NFD e cada linha física é tratada como uma sequência independente. Isso é
importante para arquivos `*.gt.txt` e `*.training_text`: um n-grama não deve
atravessar a fronteira entre duas amostras de treino.

Os scripts usam apenas a biblioteca padrão do Python.

## 1. Frequência de n-gramas de caracteres

```bash
python3 scripts/char_ngram_frequencies.py \
  data/migne-ground-truth.old/training_data \
  --pattern '*.gt.txt' \
  --orders 2 3 4 \
  --rare-threshold 100 \
  --marks-only \
  --output reports/unicode/ngrams_with_marks.tsv
```

O TSV contém contagem, o denominador `total_ngrams_for_n`, frequência por milhão
(com denominador separado para cada ordem `n`), sequência visível, escapes
Unicode, nomes dos code points e o padrão de classes. As abreviações são:

- `B`: base/letra;
- `M`: combining mark;
- `W`: espaço;
- `N`, `P`, `S`, `C`, `O`: número, pontuação, símbolo, controle e outro.

Para obter apenas a cauda até 100 ocorrências, acrescente `--max-count 100`.
Para guardar todos os n-gramas e apenas marcá-los como raros, omita esse filtro.
`--marks-only` é recomendável para investigar diacríticos sem produzir uma
tabela dominada por combinações ordinárias de letras.

Exemplos de padrões diretamente relevantes:

- `BM`: base → primeiro diacrítico;
- `MM`: diacrítico → segundo/terceiro diacrítico;
- `MW`: último diacrítico → espaço;
- `MB`: último diacrítico → letra seguinte sem espaço.

## 2. Entropia condicional das transições

```bash
python3 scripts/conditional_transition_entropy.py \
  data/migne-ground-truth.old/training_data \
  --pattern '*.gt.txt' \
  --rare-threshold 100 \
  --high-entropy-threshold 1.0 \
  --output-dir reports/unicode/entropy
```

São produzidos:

- `transition_entropy_summary.tsv`: resumo por tipo (`base->mark`,
  `mark->mark`, `mark->space` etc.);
- `transition_entropy_contexts.tsv`: resultado para cada caractere anterior,
  com os próximos caracteres mais frequentes.

Para cada estrato `T`, o resumo calcula

```text
H(Y | X, T) = Σx p(x | T) H(Y | X=x, T)
```

em bits. A perplexidade é `2 ** H`. Na tabela de contextos, a coluna
`rare_context` indica menos amostras que o limiar e `high_variability` indica
entropia acima do limiar. A interseção das duas é o melhor ponto de partida
para procurar contextos escassos e ambíguos.

Entropia alta não é automaticamente erro: depois de uma letra grega podem ser
legítimos vários diacríticos. Ela vira um sinal de risco quando combinada com
baixa contagem, desequilíbrio entre variantes ou ausência em partes do corpus.

## 3. Cobertura de empilhamentos do grego politônico

```bash
python3 scripts/greek_diacritic_coverage.py \
  data/migne-ground-truth.old/training_data \
  --pattern '*.gt.txt' \
  --rare-threshold 100 \
  --unicharset data/migne/unicharset \
  --output-dir reports/unicode/greek-coverage
```

São produzidos:

- `greek_base_stack_coverage.tsv`: cobertura exata de base + pilha;
- `greek_stack_signatures.tsv`: a mesma análise colapsada por assinatura de
  marcas, independentemente da base.

Há três conjuntos distintos no relatório:

- `observed`: apareceu no corpus depois de NFD;
- `core_candidate`: pertence ao inventário combinatório diagnóstico;
- `unicode_precomposed`: existe como decomposição canônica de algum único
  caractere pré-composto na versão Unicode usada pelo Python.

O inventário `core_candidate` impõe as restrições estruturais centrais:

- um único slot de acento: grave, agudo ou perispomeni;
- espírito e diérese são mutuamente exclusivos;
- iota subscrito (`ypogegrammeni`) apenas em alfa, eta e ômega;
- epsilon e omicron, vogais breves, não recebem perispomeni;
- rho recebe apenas espírito neste inventário.

Ele é deliberadamente um inventário **candidato**, não um validador gramatical
de palavras. Posição na palavra, dialeto, quantidade vocálica e capitalização
podem restringir mais o conjunto. Macron, breve e convenções editoriais fora
do núcleo também podem aparecer no corpus; nesses casos a linha fica como
`not_in_core_candidate_inventory`, e não como “inválida”.

O conjunto `unicode_precomposed` também não deve ser tratado como a teoria
completa: o próprio Unicode informa que Greek Extended não cobre todas as
combinações em uso. A versão do banco Unicode é impressa por cada execução.

Referências normativas:

- [Unicode, Chapter 7.2 — Greek](https://www.unicode.org/versions/Unicode17.0.0/core-spec/chapter-7/)
- [Unicode Normalization FAQ](https://www.unicode.org/faq/normalization.html)
- [UAX #15 — Unicode Normalization Forms](https://www.unicode.org/reports/tr15/)

## 4. Auditoria do unicharset e do recoder

O relatório de cobertura aceita `--unicharset` e acrescenta três verificações:

- há uma entrada que é exatamente a sequência NFD;
- há uma entrada NFC canonicamente equivalente;
- todos os componentes NFD existem como entradas individuais.

Para auditar todos os rótulos separadamente:

```bash
python3 scripts/inspect_unicharset_normalization.py \
  data/migne/unicharset \
  --output reports/unicode/unicharset_normalization.tsv
```

Se a origem for um `traineddata`, extraia primeiro seus componentes:

```bash
combine_tessdata -u migne.traineddata reports/unicode/migne
python3 scripts/inspect_unicharset_normalization.py \
  reports/unicode/migne.lstm-unicharset \
  --output reports/unicode/lstm_unicharset_normalization.tsv
```

Uma entrada NFC para `ἄ`, por exemplo, significa que o unicharset tem esse
rótulo pré-composto. A mera presença simultânea de `α`, U+0313 e U+0301 como
entradas individuais **não prova** que o recoder represente `ἄ` como esses três
rótulos. O recoder binário pode atribuir códigos internos próprios. Por isso as
métricas NFD devem ser interpretadas como exposição linguística/canônica do
corpus; a auditoria do unicharset informa se ela coincide ou não com a
granularidade explícita dos rótulos de treino.

No Makefile deste repositório, `--pass_through_recoder` só é usado para
`LANG_TYPE=Indic` ou `LANG_TYPE=RTL`; o caso padrão constrói o recoder do
Tesseract. Consulte também a [documentação oficial de treinamento do
Tesseract](https://tesseract-ocr.github.io/tessdoc/tess4/TrainingTesseract-4.00.html).

## Opções de fronteira e normalização

- O padrão é `--normalization NFD`. `NFKD` também decompõe por compatibilidade
  e tende a misturar distinções tipográficas; use-o apenas de forma consciente.
- `--normalization none` mede os code points exatamente como armazenados.
- O padrão reinicia o contexto em cada linha e arquivo.
- `--cross-lines` inclui quebras de linha e permite transições entre linhas do
  mesmo arquivo. Isso costuma ser inadequado para ground truth de LSTM, mas é
  útil para analisar um documento contínuo.
- UTF-8 inválido aborta a execução. `--encoding-errors replace` permite uma
  auditoria exploratória, mas introduz U+FFFD no resultado.

## Leitura conjunta recomendada

1. Filtre n-gramas `BM`, `MM`, `MW` e `MB` com menos de 50–100 ocorrências.
2. Na entropia por contexto, priorize `rare_context=True` e
   `high_variability=True`.
3. Cruze esses resultados com `observed_rare` e `candidate_absent` na cobertura
   grega.
4. Verifique no unicharset se a unidade rara é um rótulo pré-composto ou uma
   sequência explicitamente representável por marcas.
5. Antes de gerar mais texto sintético, confirme que a combinação é adequada
   ao período, à ortografia e à distribuição real do material-alvo.

## Limpeza conservadora de mistura de alfabetos

O limpador preserva texto grego, latino e bilíngue. Apenas um token individual
que misture a família grego/copta com letras latinas é considerado suspeito.
Letras Unicode com nomes `GREEK` e `COPTIC` pertencem à mesma família para esta
auditoria, evitando falsos positivos em material copta que compartilha letras
gregas. `C/c` latino dentro de um token grego/copta também é aceito como a
convenção de sigma lunado encontrada em inscrições como `ΠΑCΧΑ`, `ΙΗCΟΥC` e
`ⲦⲢⲒⲀⲢⲬC`.

```bash
python3 scripts/clean_mixed_script_training_text.py \
  tagged_text.training_text \
  tagged_text.cleaned.training_text
```

Por padrão, o script:

- descarta a linha inteira quando encontra uma mistura não-numérica como
  `xριστοῦ` ou `μεταχειρισάμεvοι`;
- normaliza numerais romanos mistos, por exemplo `Χvi` para `Xvi`;
- preserva linhas bilíngues como `λόγος est verbum`;
- não faz checagem lexical e não penaliza palavras terminadas em hífen;
- garante saída em NFC, mesmo quando a entrada contém sequências NFD;
- remove soft hyphen, BOM e caracteres invisíveis de largura zero que não
  devem virar rótulos do modelo;
- cria `tagged_text.cleaned.training_text.audit.tsv` com texto, número da linha,
  ação e tokens envolvidos;
- recusa sobrescrever a entrada ou saídas existentes sem `--force`.

As opções `--roman-policy keep` e `--roman-policy drop-line` permitem manter
ou descartar numerais mistos em vez de normalizá-los. Um arquivo passado por
`--allowlist` pode listar tokens mistos excepcionais que devem ser preservados.

## Seleção de subconjunto com preservação de cobertura

`select_training_subset.py` deve ser executado **depois da limpeza e antes do
chunking/renderização**. Ele reduz redundância sem tornar uniforme um corpus
que naturalmente usa certas construções com muito mais frequência que outras.

```bash
python3 scripts/select_training_subset.py \
  teste2.cleaned.training_text \
  teste2.selected-25pct.training_text \
  --unicharset data/migne/migne.unicharset \
  --keep-fraction 0.25 \
  --rare-threshold 100 \
  --alpha 0.8 \
  --seed 20260731 \
  --feature-report reports/unicode/teste2/selection-features.tsv \
  --index-output reports/unicode/teste2/selection-index.tsv
```

Também é possível pedir um tamanho exato com `--target-lines N`. A seleção usa
três passagens de leitura e mantém a ordem original das linhas escolhidas:

1. valida cada unidade NFC contra o `unicharset` e conta caracteres NFC,
   pilhas canônicas em NFD e n-gramas NFD;
2. protege todas as linhas que contêm uma unidade, pilha ou n-grama com marca
   de ordem 2–4 cuja frequência global seja no máximo `--rare-threshold`;
3. completa o tamanho por amostragem ponderada determinística, separadamente
   nos estratos latino, grego/copta, bilíngue e outros.

N-gramas sem marcas de ordem 2 e 3 participam do peso de amostragem, mas não
são obrigatórios. O peso raro usa retornos decrescentes (`--alpha`, padrão
0,8): material frequente continua com mais ocorrências absolutas, enquanto
uma ocorrência rara recebe maior probabilidade relativa de retenção. O
resultado não tenta transformar a distribuição real em uma distribuição
uniforme.

Por padrão, linhas com unidades que não podem ser representadas pelo
`unicharset` são excluídas e relacionadas no JSON. U+0020 é aceito como o
espaço implícito do Tesseract; outros espaços e controles continuam sujeitos à
validação. Use `--unknown-policy error` para abortar na primeira auditoria ou
`keep` apenas se a incompatibilidade for intencional. Toda linha emitida é NFC.

As garantias e limitações são deliberadamente explícitas:

- todas as ocorrências de cada recurso protegido com frequência até o limiar
  permanecem, pois todas as linhas que o contêm são obrigatórias;
- o tamanho de saída é exato; se a cobertura obrigatória já exceder esse
  tamanho, o script aborta e pede aumento do alvo ou redução do limiar;
- o JSON compara tipos e ocorrências antes/depois e o TSV opcional compara uma
  meta côncava de exposição com a contagem realmente selecionada;
- metas de recursos acima do limiar são objetivos diagnósticos, não uma
  promessa simultânea: n-gramas sobrepostos competem pelas mesmas linhas;
- a seleção é reprodutível para o mesmo arquivo, ordem de linhas e `--seed`.

O `chunk_manager.py` pode receber a saída selecionada, mas não substitui este
passo: ele apenas particiona todas as linhas que recebe e não faz enxugamento
de cobertura.
