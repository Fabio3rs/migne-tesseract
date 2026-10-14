# Plano para empacotar N linhas reais em um único `.lstmf`

## Objetivo

Construir uma pipeline reproduzível e configurável que leia imagens reais de linha e seus textos diretamente do banco de dados, componha páginas TIFF com várias linhas e entregue exatamente `N` amostras de linha dentro de cada `.lstmf` publicado.

O objetivo operacional é substituir a granularidade atual:

```text
1 linha real -> 1 PNG + 1 .gt.txt + 1 .box + 1 .lstmf
```

por:

```text
N linhas reais no banco
    -> P páginas em 1 TIFF multipágina + 1 BOX multipágina
    -> 1 LSTMF contendo N objetos ImageData
```

O TIFF é **multipágina**, não “multicamadas”: cada página é um IFD do TIFF. Uma página física pode conter dezenas de linhas; dentro do `.lstmf`, porém, cada linha volta a ser uma amostra independente.

O valor inicial sugerido para o ensaio de escala é `N=5000`, porque se aproxima da granularidade já usada no material sintético de `data/migne-ground-truth_chunks/rendered`. Ele deve permanecer configurável e só deve se tornar o padrão depois dos testes de memória, tempo e taxa de rejeição.

## Escopo e hierarquia das fontes

Este plano distingue explicitamente três categorias de código:

1. **Pipeline real do tesstrain/Tesseract**: o `Makefile`, `src/tesstrain/` e o código em `tesseract/src/`. Eles definem o contrato verdadeiro de `.box`, TIFF e `.lstmf`.
2. **Fonte dos dados reais**: a tabela `lines` de `/homessddata/Projects/pdfocr/ocr.db` e as regras de seleção de `export_training.py`.
3. **Proposta nova**: o compositor e empacotador descritos neste documento.

Scripts experimentais ou provas de conceito existentes em `pdfocr`, como geradores alternativos de BOX, não são usados como autoridade sobre o formato. Eles podem ajudar a identificar o problema atual, mas não definem o comportamento do Tesseract.

Os detalhes de engenharia reversa estão documentados em [tesstrain_box_lstmf_internals.md](tesstrain_box_lstmf_internals.md). Este arquivo é o plano de implementação.

## O que a pipeline real faz hoje

### Pares de uma única linha no `Makefile`

O fluxo real do `Makefile` para um par `.png + .gt.txt` é:

```text
linha.png + linha.gt.txt
        |
        | generate_line_box.py
        v
linha.box
        |
        | tesseract linha.png linha --psm 13 lstm.train
        v
linha.lstmf
```

As regras estão no [Makefile](../Makefile), e o gerador está em [generate_line_box.py](../generate_line_box.py).

`generate_line_box.py` lê a largura e a altura do PNG e atribui a imagem inteira a todas as unidades da transcrição:

```text
<unidade> 0 0 largura altura 0
...
<TAB_LITERAL> 0 0 largura altura 0
```

Portanto, a bbox é descoberta automaticamente **pela pipeline**, sem anotação manual anterior. A responsabilidade concreta, no entanto, é dividida assim:

- o helper do tesstrain deduz a bbox porque “imagem inteira = uma linha”;
- o Tesseract segmenta a página e exige que exista um bloco de texto sobreposto;
- o Tesseract usa a bbox do BOX para recortar e serializar a amostra.

Essa distinção importa porque, após a colagem, “imagem inteira = uma linha” deixa de ser verdade. A generalização correta da automação é fazer o compositor emitir uma bbox por região colada.

### Material sintético multipágina

Em `src/tesstrain/generate.py`, o fluxo sintético é:

```text
texto -> text2image -> documento.tif + documento.box
                    -> tesseract documento.tif documento lstm.train
                    -> documento.lstmf
```

O `text2image`:

- renderiza várias linhas por página;
- acrescenta páginas ao mesmo TIFF;
- escreve no BOX as coordenadas e o número zero-based da página;
- separa as linhas no BOX;
- deixa que `tesseract ... lstm.train` transforme cada linha em um `ImageData`.

Em `tesseract/src/training/text2image.cpp`, o TIFF binário sintético é escrito com G4, usando modo `"w"` na primeira página e `"a"` nas seguintes. O BOX é escrito uma vez no final.

### O que há dentro de um `.lstmf`

No código local, `.lstmf` é a serialização de um `DocumentData`, que contém um vetor de `ImageData`.

Para cada linha delimitada no BOX, `TrainFromBoxes`:

1. concatena os rótulos até encontrar um tab literal;
2. calcula a união das bboxes desses rótulos;
3. encontra o `BLOCK` de texto de maior sobreposição;
4. recorta a região da linha com `kImagePadding=4` pixels, limitada à página;
5. armazena os pixels, a transcrição, as boxes relativas e o número da página em um `ImageData`;
6. acrescenta esse `ImageData` ao `DocumentData`.

Uma página TIFF não é uma amostra LSTM. A unidade de treinamento é cada linha delimitada no BOX.

Em TIFFs multipágina, o Tesseract carrega o `.lstmf` já acumulado, acrescenta as linhas da página atual, embaralha e regrava o documento. Isso imita exatamente o fluxo sintético, mas produz amplificação temporária de I/O quando há muitas páginas. O ensaio de desempenho precisa medir esse efeito.

## Decisão central sobre a bbox

### Estratégia A — coordenadas determinísticas da colagem, recomendada

O compositor conhece o ponto exato em que cada crop foi colado. Esse é o equivalente multipágina da regra que hoje usa as dimensões da imagem inteira.

Considere:

- página com altura `H`;
- crop colado em coordenadas Python/Pillow de topo esquerdo `(x, y)`;
- largura `w` e altura `h` do crop.

O sistema da composição tem origem no topo esquerdo. O BOX do Tesseract tem origem embaixo à esquerda. A conversão correta, com limites semiabertos, é:

```text
left   = x
bottom = H - (y + h)
right  = x + w
top    = H - y
page   = índice zero-based da página
```

Não se deve usar `right = x + w - 1` nem `top = H - y - 1`. O próprio helper oficial usa `right=width` e `top=height` para a imagem completa.

Propriedades que devem ser verificadas por teste:

```text
right - left == w
top - bottom == h
0 <= left < right <= W
0 <= bottom < top <= H
```

Como o Tesseract acrescenta 4 pixels ao recorte, o gap vertical entre duas linhas deve impedir que o padding de uma capture pixels da vizinha. O mínimo estrutural é `2 * 4 = 8` pixels; o padrão deve incluir margem de segurança, por exemplo 12 ou 16 pixels.

Vantagens:

- não depende da qualidade do OCR nem da segmentação para localizar a linha;
- não perde diacríticos, sinais marginais ou caracteres que o detector não encontrou;
- permite provar por aritmética que cada bbox corresponde a exatamente um crop;
- mantém a associação entre `line.id`, pixels e ground truth.

### Estratégia B — bboxes detectadas pelo Tesseract, opcional

É viável pedir ao layout do Tesseract que encontre as linhas da página composta. Essa opção deve ser configurada como auditoria ou modo alternativo, não como fonte silenciosa de verdade.

Algoritmo:

1. compor a página e manter os retângulos esperados;
2. executar análise de layout com o mesmo PSM candidato;
3. extrair bboxes `RIL_TEXTLINE`, por API, ou registros de nível de linha do TSV;
4. ordenar por página e posição vertical;
5. fazer matching bipartido entre detecções e retângulos esperados;
6. aceitar somente se houver correspondência um-para-um, sem ambiguidade;
7. manter sempre o texto do banco como rótulo; nunca substituir o ground truth pelo OCR.

Critérios mínimos de aceitação por página:

- quantidade detectada igual à quantidade colada;
- centro de cada bbox detectada contido em uma única região esperada;
- IoU ou sobreposição vertical acima do limiar configurado;
- ordem monotônica;
- nenhuma detecção cobre duas linhas planejadas.

Se a intenção for realmente usar a bbox detectada, ela deve ser expandida por uma margem configurável e limitada à célula da colagem, para evitar cortar acentos. Se qualquer condição falhar, a página deve ser rejeitada ou deve voltar à bbox determinística, conforme uma política explícita. Nunca deve haver fallback silencioso.

Essa estratégia explica e aproveita a capacidade de layout do Tesseract, mas não é igual ao fluxo atual de `.old`: no fluxo de uma linha, o helper já consegue usar a imagem inteira e não precisa inferir uma bbox interna.

## Formato do BOX proposto

### Opção padrão: generalizar `generate_line_box.py`

Para Latin/Greek, a opção mais próxima da pipeline real do `Makefile` é escrever uma entrada por unidade textual, usando a mesma bbox de linha em todas, seguida de um tab literal.

Exemplo conceitual para a linha `λόγος`, na página 3:

```text
λ L B R T 3
ό L B R T 3
γ L B R T 3
ο L B R T 3
ς L B R T 3
	 L B R T 3
```

O último registro começa com o byte `0x09`, e não com os dois caracteres `\` e `t`.

O Tesseract une as boxes até esse registro e concatena os rótulos para formar a transcrição. Como todas as unidades usam o mesmo retângulo, a união continua sendo a bbox exata da linha.

As unidades devem ser clusters de grafema Unicode, obtidos com `regex` e `\X`, depois de normalização NFC. Isso lida melhor com múltiplas marcas combinantes que uma iteração ingênua por code point. Um modo `compat_makefile` pode reproduzir estritamente o algoritmo atual para comparação A/B.

Espaço dentro da transcrição também é um rótulo válido no BOX. A função de escrita precisa tratá-lo explicitamente e possuir testes de round-trip.

### Opção compacta: `WordStr`

Também é possível emitir:

```text
WordStr L B R T pagina #texto integral da linha
	 L B R T pagina
```

O parser local copia tudo depois de `#`, incluindo espaços. Ele usa, porém, um buffer de 1024 bytes. A linha completa do BOX — prefixo, coordenadas e texto UTF-8 — deve caber nesse limite. Uma linha de 300 caracteres não garante isso se houver caracteres de três ou quatro bytes.

Por isso:

- `char_boxes`/`grapheme_boxes` deve ser o padrão conservador para Latin/Greek;
- `wordstr` pode ser habilitado para reduzir o tamanho do BOX;
- antes de escrever `WordStr`, validar o tamanho exato em UTF-8;
- uma linha acima do limite deve voltar explicitamente para `grapheme_boxes` ou ser rejeitada, nunca truncada.

Não se deve inserir espaços entre todos os caracteres do texto. Tudo depois de `#` vira a transcrição literal.

## Arquitetura de destino

```text
SQLite em modo somente leitura
        |
        | consulta de metadados, sem BLOB
        v
seleção determinística + split por grupo
        |
        | IDs ordenados por bundle
        v
busca dos BLOBs em lotes pequenos
        |
        | decode, validação e normalização controlada
        v
planejador de páginas (shelf vertical)
        |
        +----> bundle.tmp.tif   (P páginas, escrita incremental)
        |
        +----> bundle.tmp.box   (todas as páginas)
        |
        +----> manifest.jsonl   (proveniência e coordenadas)
        |
        v
tesseract bundle.tmp.tif bundle.tmp --psm PSM lstm.train
        |
        v
bundle.tmp.lstmf
        |
        | inspeção: exatamente N amostras, textos e imagens válidos
        v
os.replace -> bundle.lstmf
```

O pipeline não deve criar PNG, `.gt.txt`, `.box` ou `.lstmf` por linha. Os BLOBs PNG são decodificados em memória e colados diretamente na página corrente.

## Componentes propostos

Uma organização possível, mantendo o núcleo reutilizável por outra pipeline:

```text
src/real_lstmf/
    records.py          # LineRecord, PlacedLine, PagePlan, BundlePlan
    providers.py        # interface de fonte + SQLiteProvider + DirectoryProvider
    selection.py        # filtros, balanceamento, seed e split por grupo
    text.py             # texto canônico, NFC e clusters de grafema
    packing.py          # composição e cálculo das posições
    box.py              # serialização e parser de validação do BOX
    tiff.py             # escrita incremental do TIFF
    tesseract.py        # execução versionada e captura de log
    inspect_lstmf.py    # chamada ao inspetor e contrato de validação
    manifest.py         # plano, checksums, estado e retomada

scripts/export_real_lstmf_bundles.py
```

Interfaces principais:

```python
class LineProvider(Protocol):
    def select_metadata(self, query: SelectionQuery) -> Iterable[LineMeta]: ...
    def fetch_images(self, ids: Sequence[int]) -> Iterable[LineRecord]: ...

@dataclass(frozen=True)
class LineRecord:
    id: int
    page_id: str
    volume: str
    corpus: str
    text: str
    png_bytes: bytes

@dataclass(frozen=True)
class PlacedLine:
    record: LineRecord
    tiff_page: int
    x: int
    y: int
    width: int
    height: int
    box_left: int
    box_bottom: int
    box_right: int
    box_top: int
```

O `DirectoryProvider` permitiria empacotar o conteúdo já materializado em `.old`; o `SQLiteProvider` é o destino recomendado porque elimina a criação inicial de dezenas de milhares de arquivos.

## Bibliotecas Python

### Núcleo necessário

| Biblioteca | Uso |
|---|---|
| `sqlite3` | conexão URI `mode=ro`, consultas de metadados e busca de BLOBs em lotes |
| `Pillow` | decodificar os PNGs do banco, validar modo/tamanho e colar crops |
| `numpy` | canvas `uint8`, estatísticas de pixels e interface com o escritor TIFF |
| `tifffile` | `TiffWriter` incremental, uma chamada `write` por página |
| `regex` | clusters de grafema Unicode com `\X` |
| `unicodedata` | normalização NFC e verificações Unicode básicas |
| `subprocess` | executar um binário Tesseract explicitamente selecionado |
| `argparse` | CLI estável e documentável |
| `dataclasses` | contratos imutáveis entre seleção, packing e escrita |
| `pathlib` | caminhos sem concatenação frágil de strings |
| `hashlib` | checksum dos BLOBs, seleção e artefatos |
| `json` | manifest JSONL e relatório final |
| `tempfile` e `os.replace` | publicação atômica dos bundles |
| `logging` | log estruturado por bundle/página/linha |

### Testes e ferramentas opcionais

| Biblioteca/ferramenta | Uso |
|---|---|
| `pytest` | testes unitários e integração |
| `hypothesis` | propriedades de conversão de coordenadas e empacotamento |
| `psutil` | métricas de memória/RSS no ensaio de escala |
| `tiffinfo` ou `tifffile.TiffFile` | auditoria de número e dimensões das páginas |
| pequeno utilitário C++ `lstmf_info` | abrir `DocumentData` com o mesmo código local e informar contagem/transcrições |

`tifffile` é preferível a guardar uma lista de todas as páginas no Pillow porque permite escrever página por página e liberar o canvas. Pillow permanece suficiente para um protótipo pequeno com `save_all=True` e `append_images`, mas não deve exigir `P` páginas simultâneas em RAM.

O `tifffile` usa `imagecodecs` para vários codecs. Para o primeiro ensaio, usar Deflate sem perda, cuja compatibilidade deve ser validada contra a Leptonica local. `imagecodecs` pode ser adicionado se um codec escolhido exigir. Documentação das bibliotecas: [tifffile](https://iridescent.ink/tifffile/tifffile.html) e [Pillow TIFF](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html#tiff).

## Algoritmo detalhado

### 1. Fixar a versão dos executáveis

Não confiar no primeiro `tesseract` do `PATH`. A análise foi feita contra:

```text
/homessddata/Projects/tesstrain/tesseract/build/bin/tesseract
versão 5.5.2-28-g8fb94
```

O manifesto deve guardar:

- caminho absoluto;
- saída de `tesseract --version`;
- hash ou commit da árvore `tesseract/`;
- caminho de `TESSDATA_PREFIX`;
- hash do config `lstm.train`;
- PSM usado.

### 2. Selecionar metadados antes de carregar imagens

O `export_training.py` atual faz `SELECT * ... fetchall()`, incluindo todos os BLOBs, e só depois amostra. A nova pipeline deve consultar primeiro apenas:

```text
id, page_id, volume, line_index,
agreement_score, detected_lang, status,
reviewed_text, qwen_text,
length(line_image)
```

Filtros iniciais configuráveis, preservando o comportamento atual como perfil:

- `agreement_score >= min_score`;
- `status = 'inferred'`;
- `detected_lang IN ('Latin', 'Greek', 'unknown')`;
- `line_image IS NOT NULL`;
- corpus derivado do prefixo de `volume`;
- texto canônico: `reviewed_text` não vazio, senão `qwen_text`;
- comprimento e filtros editoriais atuais.

Melhorias necessárias:

- normalizar NFC antes de contar unidades;
- registrar o motivo de cada rejeição;
- não usar `ORDER BY RANDOM()` sobre a tabela grande;
- usar seed explícito e seleção determinística;
- não manter BLOBs de todo o corpus em memória;
- abrir SQLite em modo somente leitura;
- não alterar journal/WAL do banco de produção.

Para amostragem limitada por volume, usar uma destas opções:

1. carregar somente os metadados elegíveis e aplicar `random.Random(seed).sample` por volume;
2. reservoir sampling por volume se até os metadados forem grandes;
3. uma tabela/arquivo de seleção materializada com apenas IDs, para repetibilidade perfeita.

### 3. Fazer o split antes dos bundles

Train/eval deve ser decidido antes de agrupar as linhas em `.lstmf`.

Unidade mínima recomendada de isolamento: `page_id`. Se houver variantes ou crops correlacionados que atravessem páginas, usar `(volume, page_id)` ou até `volume`, conforme o objetivo de avaliação.

Algoritmo de split estável:

```text
bucket = hash(seed + group_key) / 2^256
bucket < ratio_train -> train
senão                -> eval
```

Depois, formar bundles somente com membros do mesmo split. Isso evita vazamento e torna o split independente da ordem do banco.

Não delegar esse split ao `generate_eval_train.py` depois do empacotamento, porque ele divide nomes de `.lstmf`, não conhece as relações entre linhas e não consegue corrigir um bundle já misturado.

### 4. Formar bundles exatos

Agrupar os IDs selecionados em `BundlePlan` com exatamente `N` registros.

Política recomendada para o resto menor que `N`:

- `defer`: registrar os IDs restantes e não publicar bundle incompleto;
- `drop`: permitido apenas com relatório explícito;
- `partial`: somente para treino round-robin e com aceitação consciente do peso diferente;
- nunca duplicar linhas apenas para completar N.

Bundles uniformes são importantes. O `lstmtraining` usa round-robin por padrão, que tende a reutilizar mais amostras de arquivos menores. Com `--sequential_training`, o código assume que todos os arquivos têm a quantidade do primeiro; arquivos menores podem ser repetidos e arquivos maiores podem ter amostras ignoradas. A avaliação usa leitura sequencial. Portanto, “exatamente N” deve ser uma condição de publicação, não apenas uma meta aproximada.

### 5. Buscar e validar BLOBs em lotes

Para cada bundle planejado:

1. buscar `line_image` somente para um lote de IDs;
2. decodificar com `Image.open(io.BytesIO(blob))`;
3. chamar `load()` antes de fechar o `BytesIO`;
4. validar largura, altura, modo, integridade e limites configurados;
5. converter para `L` somente de forma documentada;
6. preservar os valores em escala de cinza, salvo se o perfil solicitar binarização;
7. calcular SHA-256 do BLOB original;
8. liberar o BLOB assim que a página correspondente for escrita.

Uma amostra limitada de 100 registros do banco atual mostrou PNGs modo `L` com níveis de cinza, não imagens estritamente binárias. Portanto, o perfil inicial deve preservar `uint8` e usar compressão sem perda. G4 exige imagem bilevel e não deve ser imposto sem uma decisão explícita de pré-processamento.

### 6. Normalizar o texto sem alterar seu conteúdo editorial

Pipeline textual recomendada:

```text
reviewed_text ou qwen_text
    -> remoção apenas de CR/LF estruturais indevidos
    -> strip das bordas, conforme política atual
    -> NFC
    -> validação UTF-8
    -> clusters de grafema
```

Não aplicar automaticamente:

- bidi visual para texto Latin/Greek LTR;
- colapso indiscriminado de espaços internos;
- inserção de espaços entre caracteres;
- texto reconhecido pelo Tesseract no lugar do texto revisado;
- normalização editorial não versionada.

Cada transformação habilitada deve aparecer no manifesto com nome e versão.

### 7. Planejar as páginas com shelf packing vertical

Usar uma linha por faixa horizontal. Um bin packing 2D que coloca linhas lado a lado economizaria área, mas torna a ordem de leitura e a segmentação mais frágeis. O shelf vertical é simples e auditável.

Parâmetros:

```text
page_width
page_height
margin_left
margin_right
margin_top
margin_bottom
line_gap
horizontal_alignment = left | center
oversize_policy = wider_page | reject | dedicated_page
background = 255
```

Algoritmo:

```python
page = new_white_canvas(W, H)
y = margin_top

for line in bundle:
    if line.width > W - margin_left - margin_right:
        handle_oversize(line)

    if y + line.height > H - margin_bottom:
        flush_page()
        page = new_white_canvas(W, H)
        y = margin_top

    x = choose_x(line.width)
    page.paste(line.image, (x, y))
    placed = make_placed_line(line, page_index, x, y, H)
    emit_box_records(placed)
    y += line.height + line_gap

flush_page()
```

Não redimensionar crops para fazê-los caber. Redimensionamento muda a escala do material real e o sinal de treinamento. Para outliers de largura, preferir uma página dedicada mais larga ou um bucket de largura.

Para reduzir espaços desperdiçados sem mudar a ordem global de seleção, é possível formar buckets por largura/altura antes dos bundles, mantendo seed e regras reproduzíveis. O manifesto deve guardar a ordem final.

### 8. Escrever o TIFF incrementalmente

Manter apenas uma página `uint8` em memória.

Configuração inicial sugerida:

```text
photometric = minisblack
dtype       = uint8
compression = deflate
metadata    = None
resolution  = resolução conhecida do material, se confiável
```

Antes de fixar esses parâmetros, criar um canário e confirmar que a Leptonica da versão local:

- lê todas as páginas;
- preserva largura/altura;
- interpreta preto como 0 e branco como 255;
- não inverte a imagem;
- não confunde as páginas como uma pilha volumétrica.

Evitar BigTIFF no primeiro desenho. Estimar o tamanho e dividir o bundle antes de se aproximar do limite clássico de 4 GiB. O `.lstmf` contém os crops recompactados como PNG/PNM, então o tamanho do TIFF intermediário não determina sozinho o tamanho final.

Um backend alternativo `leptonica_g4` pode reproduzir exatamente a escrita `pixWriteTiff(..., IFF_TIFF_G4, "w"/"a")` do `text2image`, mas exige binarização ou confirmação de que a entrada já é bilevel. Ele deve ser uma opção posterior, não uma transformação implícita do material real.

### 9. Gerar o BOX em paralelo ao plano, não por OCR

O BOX pode ser escrito depois que o `PagePlan` estiver fechado, sem precisar manter a imagem em memória. Para cada `PlacedLine`:

1. converter `(x, y, w, h)` para Tesseract;
2. escrever os clusters/labels na ordem do ground truth;
3. escrever um registro de tab literal;
4. usar o mesmo índice zero-based do IFD TIFF;
5. registrar no manifesto as coordenadas nos dois sistemas.

O basename é obrigatório:

```text
bundle.tmp.tif
bundle.tmp.box
```

O Tesseract deriva o nome do BOX do nome da imagem de entrada, não do output basename.

### 10. Escolher e validar o PSM

`PSM=13` é adequado ao fluxo atual porque cada PNG é uma única linha crua. Ele não deve ser reutilizado sem teste numa página com várias linhas.

O fluxo sintético de `src/tesstrain/generate.py` chama `tesseract` sem `--psm`, usando o modo padrão. Para as páginas regulares produzidas pelo compositor, dois candidatos devem ser comparados no canário:

- `PSM 3`: aproxima o comportamento do fluxo sintético atual;
- `PSM 6`: assume um único bloco uniforme de texto e combina com o shelf vertical controlado.

A documentação oficial descreve o [PSM 6 como bloco uniforme](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html#using-different-page-segmentation-modes). A escolha final deve ser empírica, usando taxa de `No block overlapping textline`, contagem final e inspeção dos crops. O PSM vencedor vira parte do perfil versionado.

### 11. Executar o Tesseract

Forma conceitual:

```bash
/homessddata/Projects/tesstrain/tesseract/build/bin/tesseract \
  bundle.tmp.tif bundle.tmp \
  --psm 6 \
  lstm.train
```

Na implementação, passar uma lista de argumentos ao `subprocess.run`, sem `shell=True`, com:

- ambiente controlado e `TESSDATA_PREFIX` explícito;
- `cwd` temporário do bundle;
- captura conjunta de stdout/stderr;
- timeout por bundle;
- retorno diferente de zero como falha;
- log integral preservado até a validação.

O config real está em `tesseract/tessdata/configs/lstm.train` e ativa `tessedit_train_line_recognizer`. Ele não recebe `.gt.txt`: lê `bundle.tmp.box` pelo basename do TIFF.

### 12. Validar exatamente N antes de publicar

Existir um arquivo `.lstmf` não basta. O Tesseract pode pular uma linha quando não encontra bloco sobreposto.

Criar um pequeno `lstmf_info` contra a mesma árvore local do Tesseract, usando `DocumentData::LoadDocument`, para emitir JSON:

```json
{
  "samples": 5000,
  "items": [
    {"index": 0, "text": "...", "width": 950, "height": 58}
  ]
}
```

Esse utilitário deve ser considerado parte de validação da pipeline real, não um novo escritor do formato. Ele evita reimplementar em Python uma serialização interna e não documentada.

Condições de publicação:

- `samples == N`;
- todas as transcrições esperadas aparecem com a multiplicidade correta;
- nenhuma transcrição contém tab delimitador;
- nenhuma imagem tem largura/altura zero;
- nenhuma mensagem `No block overlapping textline`, erro de BOX ou UTF-8 no log;
- checksums e manifesto finalizados;
- leitura de fumaça pelo `lstmtraining`/`lstmeval` funciona.

O número da página TIFF é escrito inicialmente no `ImageData`, mas não deve ser usado como chave de proveniência após `DocumentData::LoadDocument`. Nesse caminho, quando `imagefilename_` está vazio, o carregador substitui `page_number_` pelo índice interno da amostra. A relação confiável `line.id -> página TIFF` deve vir do manifesto congelado antes da execução.

Como `DocumentData::Shuffle()` muda a ordem interna, a validação não deve comparar posições. Comparar um multiconjunto de chaves. Textos podem repetir; portanto, para uma auditoria perfeita, texto sozinho não identifica `line.id`. Há três níveis possíveis:

1. contagem + multiconjunto de transcrições, sem alterar o formato;
2. contagem + dimensões/checksum perceptual dos crops, tolerando o padding;
3. estender o inspetor para calcular hash dos pixels de cada `ImageData` e relacioná-lo ao crop esperado com padding.

O nível 1 é obrigatório. O nível 3 é recomendado antes da produção em escala.

### 13. Publicar atomicamente e limpar intermediários

Estado por bundle:

```text
PLANNED -> TIFF_BOX_WRITTEN -> TESSERACT_DONE -> VALIDATED -> PUBLISHED
```

Todos os intermediários usam um diretório temporário no mesmo filesystem do destino. Após validação:

1. `fsync` quando exigido pelo perfil;
2. `os.replace(bundle.tmp.lstmf, bundle.lstmf)`;
3. publicar/atualizar o manifesto;
4. apagar TIFF e BOX apenas se `keep_intermediates=false`;
5. manter logs de falha e o plano suficiente para reproduzir o bundle.

Nunca apagar os artefatos de diagnóstico de um bundle inválido antes de gerar o relatório. Uma política de quota pode movê-los para uma área de quarentena consolidada.

Resultado físico desejado por 5000 linhas:

```text
1 bundle.lstmf
1 entrada em manifest.jsonl, ou um pequeno manifesto do bundle
0 PNGs individuais novos
0 GTs individuais novos
0 BOXes individuais novos
```

## Manifesto e retomada

Campos mínimos por linha:

```json
{
  "bundle": "real-train-000017",
  "split": "train",
  "line_id": 123456,
  "page_id": "PG001-155",
  "volume": "PG001",
  "corpus": "PG",
  "text": "...",
  "text_normalization": "NFC",
  "source_png_sha256": "...",
  "source_width": 945,
  "source_height": 49,
  "tiff_page": 12,
  "paste_xywh": [20, 630, 945, 49],
  "box_lbrt": [20, 4121, 965, 4170]
}
```

Campos mínimos por bundle:

- hash da lista ordenada de IDs;
- seed e filtros de seleção;
- versão do schema/config;
- dimensões e quantidade de páginas TIFF;
- quantidade planejada, aceita e publicada;
- backend TIFF e compressão;
- estratégia de bbox;
- formato de BOX;
- binário/versão Tesseract;
- PSM;
- SHA-256 do `.lstmf` final;
- tempos, pico de RSS e bytes temporários;
- estado e erro, se houver.

Na retomada, um bundle `PUBLISHED` com hashes correspondentes é ignorado. Qualquer mudança de seleção, texto, pixel, binário, PSM ou configuração invalida o cache daquele bundle.

## Integração com o `Makefile`

A nova pipeline não se encaixa diretamente na regra atual `%.gt.txt -> %.lstmf`, porque ela deliberadamente elimina os `.gt.txt` individuais. A integração deve ser explícita.

Proposta:

```make
REAL_BUNDLE_DIR ?= data/migne-real-bundles
REAL_BUNDLE_N   ?= 5000

.PHONY: real-lstmf real-lists
real-lstmf:
	python3 scripts/export_real_lstmf_bundles.py ...

real-lists: real-lstmf
	# usar as listas train/eval já produzidas pelo split agrupado
```

O gerador deve produzir:

```text
real.list.train
real.list.eval
real.all-gt
```

`real.all-gt` é necessário para construir/validar o unicharset sem recriar um `.gt.txt` por linha. Ele contém uma transcrição por linha e deve ser derivado da mesma seleção congelada.

Há duas maneiras seguras de integrar ao treino:

1. adicionar variáveis no Makefile para apontar `ALL_GT`, `list.train` e `list.eval` aos artefatos consolidados;
2. criar um target de treino real separado que reutiliza as receitas de `lstmtraining`.

Não colocar um `.gt.txt` multilinha com o mesmo stem do TIFF e deixar a regra atual gerar o BOX: `generate_line_box.py` exige exatamente uma linha e usaria a página inteira como uma única amostra.

## Paralelismo e controle de recursos

Paralelizar por bundle, não por linha.

Configuração inicial conservadora:

- um processo compositor/Tesseract por vez;
- leitura SQLite em modo read-only;
- um canvas por worker;
- fila limitada de BLOBs decodificados;
- aumentar para 2–4 bundles concorrentes somente após medir RSS e I/O.

Cada worker pode abrir sua própria conexão read-only. Não compartilhar uma conexão SQLite entre processos. Se o armazenamento for o gargalo, separar as fases:

1. planejar todos os IDs sem BLOB;
2. construir e validar um bundle por vez;
3. publicar e liberar temporários;
4. avançar ao próximo.

Essa sequência já reduz drasticamente inodes sem aumentar excessivamente a pressão de memória.

## Plano de testes

### Testes unitários

1. conversão top-left -> bottom-left com dimensões aleatórias;
2. invariantes de largura/altura da bbox;
3. mudanças de página no limite exato de altura;
4. gap mínimo considerando `kImagePadding=4`;
5. serialização de espaço, tab literal e caracteres multibyte;
6. clusters com múltiplas marcas combinantes;
7. round-trip do BOX com um parser Python de validação;
8. limite de 1024 bytes no modo `WordStr`;
9. seleção determinística por seed;
10. split por `page_id` sem vazamento;
11. bundle exato e política de resto;
12. retomada e invalidação por hash.

### Canário de integração

Construir um bundle de 12–30 linhas distribuído em pelo menos duas páginas.

Matriz mínima:

| Dimensão | Valores |
|---|---|
| bbox | determinística; detectada/auditada |
| BOX | grapheme boxes; WordStr para linhas curtas |
| PSM | 3; 6 |
| TIFF | grayscale Deflate; backend binário somente se explicitamente testado |

Verificar:

- número de páginas do TIFF;
- leitura de todas as páginas pela Leptonica/Tesseract;
- exatamente uma amostra por linha;
- transcrições idênticas ao banco;
- crops sem pixels da linha vizinha;
- ausência de inversão;
- logs sem rejeições.

### Inspeção visual

Gerar apenas para o canário:

- preview das páginas com bboxes sobrepostas;
- contato dos crops extraídos do `.lstmf`;
- tabela `line.id -> bbox -> texto`.

Esses previews são artefatos de teste, não parte da saída de produção.

### Escala progressiva

Executar na ordem:

```text
30 -> 500 -> 1000 -> 5000 linhas por bundle
```

Medir:

- linhas aceitas/planejadas;
- páginas por bundle;
- tempo de composição;
- tempo do Tesseract;
- bytes lidos/escritos;
- pico de RSS;
- tamanho do TIFF temporário;
- tamanho do LSTMF;
- quantidade final de arquivos;
- tempo de carregamento pelo `lstmtraining` e `lstmeval`.

## Fases de implementação

### Fase 0 — prova do contrato, sem escala

- implementar o compositor mínimo em `/tmp` ou diretório de ensaio;
- usar 12–30 linhas reais do banco;
- confirmar a fórmula de bbox;
- comparar PSM 3 e 6;
- criar `lstmf_info` e provar a contagem/transcrição;
- escolher backend TIFF e perfil de pixel.

Saída: decisão registrada sobre PSM, TIFF e bbox.

### Fase 1 — núcleo reutilizável

- implementar dataclasses e `LineProvider`;
- implementar `SQLiteProvider` read-only;
- implementar normalização, shelf packing, BOX e TIFF incremental;
- implementar manifesto e publicação atômica;
- cobrir com testes unitários.

Saída: CLI capaz de criar e validar um bundle exato.

### Fase 2 — seleção e integração

- portar os filtros válidos de `export_training.py`;
- corrigir o balanceamento configurável na CLI;
- fazer split agrupado antes dos bundles;
- emitir `real.all-gt`, `real.list.train` e `real.list.eval`;
- adicionar targets explícitos ao Makefile.

Saída: pipeline ponta a ponta, sem arquivos por linha.

### Fase 3 — escala e operação

- executar progressão até `N=5000`;
- ajustar dimensões de página e concorrência;
- implementar retomada, quarentena e relatório;
- comparar filesystem/I/O com `.old`;
- congelar o perfil de produção.

Saída: bundles reais publicáveis e métricas de aceite.

### Fase 4 — otimização opcional

Se a regravação do `.lstmf` por página dominar o custo, avaliar um escritor C++ estreito que use diretamente `ImageData` e `DocumentData::SaveDocument`, escrevendo o documento uma única vez. Essa alternativa elimina TIFF/BOX intermediários, mas depende de APIs internas do Tesseract e deve ser tratada como otimização posterior, com o caminho TIFF/BOX preservado como referência verificável.

## Critérios de aceite

A pipeline está pronta para produção quando:

- gera exatamente `N` amostras válidas em cada `.lstmf` publicado;
- usa somente pixels reais selecionados do banco, sem redimensionamento implícito;
- preserva exatamente o ground truth canônico registrado;
- não cria PNG/GT/BOX/LSTMF por linha;
- mantém train/eval isolados pelo grupo escolhido;
- reproduz o mesmo conjunto com mesma seed/config/snapshot;
- detecta qualquer linha descartada pelo Tesseract;
- permite relacionar cada amostra ao `lines.id` de origem;
- funciona com o binário local versionado;
- é carregada com sucesso por `lstmtraining` e `lstmeval`;
- possui métricas documentadas para `N=5000`;
- reduz a contagem de arquivos aproximadamente de `O(linhas)` para `O(linhas/N)`.

## Decisões recomendadas para o primeiro canário

```text
input_provider        = sqlite_read_only
bundle_size           = 30, depois 500/1000/5000
bbox_strategy         = paste_coordinates
bbox_audit            = tesseract_layout
box_format            = grapheme_boxes
unicode_normalization = NFC
packing               = vertical_shelf
line_gap              = 16
pixel_mode             = preserve_grayscale_L
tiff_backend           = tifffile
tiff_compression       = deflate
psm_candidates         = [3, 6]
remainder_policy       = defer
keep_intermediates     = false após validação
publish_condition      = lstmf_samples == bundle_size
```

Essas decisões são pontos de partida testáveis, não suposições escondidas. Em especial, PSM, dimensões da página e backend TIFF devem ser fixados apenas depois do canário contra a cópia local do Tesseract.
