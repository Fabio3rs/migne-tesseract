# Como os arquivos `.box` ligam imagens ao treinamento LSTM

## Escopo e versão analisada

Este documento descreve o comportamento observado no código local de:

- `src/tesstrain/`, que orquestra a geração dos dados;
- `tesseract/`, que renderiza o texto, lê os boxes, recorta linhas e serializa o `.lstmf`;
- os geradores de box para imagens de linha existentes na raiz deste repositório.

A cópia local de `tesseract/` estava em `8fb9439c449736697a0624d506bd28a86607f44a`, descrita pelo Git como `5.5.2-28-g8fb9439c-dirty`, durante esta análise. As conclusões abaixo se referem a essa implementação. Há executáveis locais compatíveis em `tesseract/build/bin/tesseract` e `tesseract/build/bin/text2image`, ambos 5.5.2-28. O executável `tesseract` encontrado primeiro no `PATH` era 5.3.4; uma pipeline baseada nos achados específicos da árvore local deve chamar explicitamente os binários de `tesseract/build/bin` ou instalar essa versão.

## Resumo executivo

O `.box` não é apenas um arquivo de coordenadas de caracteres. No fluxo LSTM ele cumpre três funções:

1. associa cada anotação a uma página zero-based do TIFF;
2. fornece a transcrição UTF-8 na ordem em que será concatenada;
3. delimita as linhas com um registro cujo rótulo é um tab literal (`U+0009`).

O fluxo completo é:

```text
texto de treino
    │
    ▼
text2image
    ├── documento.tif   (uma ou mais páginas, várias linhas por página)
    └── documento.box   (rótulos, coordenadas, página e fins de linha)
              │
              ▼
tesseract documento.tif documento lstm.train
              │
              ├── lê somente os boxes da página corrente
              ├── agrupa-os em linhas usando o tab
              ├── recorta uma imagem para cada linha
              └── concatena os rótulos para formar o ground truth
              │
              ▼
documento.lstmf = DocumentData([ImageData_linha_1, ImageData_linha_2, ...])
```

Consequentemente:

- uma página TIFF não equivale a uma amostra LSTM;
- uma linha delimitada no `.box` equivale, em condições normais, a uma amostra no `.lstmf`;
- um único `.lstmf` pode conter centenas ou milhares de imagens de linha;
- boxes por caractere com geometria perfeita não são obrigatórios para treinamento LSTM;
- a geometria precisa ser suficiente para localizar e recortar corretamente cada linha.

## Requisito arquitetural: evitar filesystem bloat

A pipeline de destino já possui imagens individuais de linha, mas não deve criar também um `.box` e um `.lstmf` para cada uma. Isso multiplicaria o número de inodes, operações de `stat/open/close`, entradas de diretório, tempo de backup e custo para montar as listas de treino.

Há dois tipos diferentes de bloat:

1. **bloat de arquivos/inodes**: muitos arquivos pequenos ou médios;
2. **bloat de bytes**: volume total ocupado pelos pixels e pelas imagens PNG embutidas no `.lstmf`.

O batching multilinha resolve principalmente o primeiro. Ele não elimina o custo dos pixels: cada amostra de linha continua codificada dentro do `.lstmf`.

No estado observado deste workspace existem dois conjuntos com proveniências diferentes:

- `data/migne-ground-truth.old` continha 35.561 PNGs e 35.561 `.gt.txt`, ou pelo menos 71.122 arquivos, ocupando aproximadamente 913 MiB. Cada PNG é **exatamente uma linha real**, recortada do material real por outra pipeline do projeto Bibliotheca Patristica. A conversão atualmente aplicada a esse conjunto produz **um `.lstmf` por linha**, portanto aproximadamente mais 35.561 arquivos `.lstmf` — além de eventuais `.box` intermediários. Esse é o caso concreto de filesystem bloat que a pipeline multilinha deve corrigir. O sufixo `.old` não significa que sejam uma versão anterior do material sintético descrito abaixo;
- `data/migne-ground-truth_chunks/rendered` continha 869 `.lstmf`, aproximadamente 15,0 GiB no total, com média de 17,6 MiB por arquivo. Esse diretório é **material sintético montado por `make_train_v2.sh`** a partir de chunks de texto. A configuração do script usa `CHUNK_LINES=5000`, e cada `.lstmf` produzido contém cerca de 5.000 amostras de linha, sujeito a paginação, wrapping, limite de páginas, caracteres não renderizáveis e linhas eventualmente rejeitadas pelo Tesseract.

Os dois números não formam uma comparação antes/depois do mesmo dataset: um conjunto contém recortes reais individuais e o outro contém variações sintéticas empacotadas por fonte/exposição. Eles ilustram perfis de armazenamento diferentes. O contraste relevante é a granularidade física:

```text
material real (.old):       1 imagem de linha -> 1 .lstmf com 1 amostra
material sintético:     ~5000 linhas         -> 1 .lstmf com ~5000 amostras
objetivo da nova pipeline: muitas linhas reais -> 1 .lstmf multilinha
```

Assim, a nova pipeline não transforma as linhas reais em dados sintéticos; apenas muda o contêiner físico usado para armazenar suas amostras LSTM.

A arquitetura recomendada neste documento é, portanto:

```text
muitas imagens individuais + manifest de GT
                │
                ▼
         agregador por bundle
                │
                ├── bundle_N.tif  (poucas páginas densas)
                └── bundle_N.box  (muitas linhas/páginas)
                            │
                            ▼
                    bundle_N.lstmf
                   (muitas amostras)
```

Os TIFF/BOX são intermediários por bundle e podem ter um ciclo de vida curto. Depois de validar o `.lstmf`, uma política configurável pode descartá-los ou movê-los para armazenamento de artefatos. A remoção só deve ocorrer depois da validação e somente se a pipeline for proprietária desses intermediários.

## 1. Responsabilidade de `src/tesstrain`

O pacote Python não implementa o formato `.box` nem o serializador `.lstmf`. Ele apenas coordena programas do Tesseract.

### 1.1 Geração do par TIFF/BOX

Em `src/tesstrain/generate.py`, `generate_font_image` constrói um basename:

```text
<training_dir>/<lang>.<font>.exp<exposure>
```

e chama, em essência:

```bash
text2image \
  --fontconfig_tmpdir=... \
  --fonts_dir=... \
  --strip_unrenderable_words \
  --leading=... \
  --char_spacing=... \
  --exposure=... \
  --outputbase=<basename> \
  --max_pages=... \
  --font=... \
  --text=<training_text> \
  --ptsize=...
```

O resultado esperado é:

```text
<basename>.tif
<basename>.box
```

O `tesstrain` usa um `text2image` independente para cada combinação fonte/exposição. `max_pages` limita páginas em cada uma dessas execuções, e não o número total de linhas.

Os pontos principais estão em:

- `src/tesstrain/generate.py`: `make_outbase`, `generate_font_image` e `phase_I_generate_image`;
- `src/tesstrain/language_specific.py`: `set_lang_specific_parameters`, que define, entre outras coisas, `leading`, exposições, direção e normalização;
- `src/tesstrain/wrapper.py`: `run_from_context`, que ordena as fases.

### 1.2 Extração do unicharset

`phase_UP_generate_unicharset` passa todos os `.box` sintéticos para:

```bash
unicharset_extractor --norm_mode <modo> .../*.box
```

O extrator usa o mesmo parser de boxes do restante do Tesseract, ignora labels de espaço e tab e normaliza/segmenta os demais textos. Na pipeline baseada em imagens individuais deste repositório, o Makefile também permite extrair o unicharset diretamente dos `.gt.txt`, sem depender do `.box`.

### 1.3 Conversão para `.lstmf`

`phase_E_extract_features` procura `*.exp*.tif` e executa:

```bash
tesseract <imagem.tif> <basename-sem-extensão> lstm.train [config-da-língua]
```

O config `tesseract/tessdata/configs/lstm.train` ativa:

```text
tessedit_train_line_recognizer T
tessedit_init_config_only T
```

É essa configuração que desvia o processamento normal de OCR para `TrainLineRecognizer` e produz `<basename>.lstmf`.

## 2. Como o Tesseract encontra o `.box`

A associação é feita pelo basename, em `tesseract/src/ccstruct/boxread.cpp`, função `BoxFileName`.

Exemplos:

```text
entrada.tif      -> entrada.box
entrada.png      -> entrada.box
entrada.bin.png  -> entrada.box
entrada.nrm.png  -> entrada.box
entrada.raw.png  -> entrada.box
```

Os sufixos especiais `.bin.png`, `.nrm.png` e `.raw.png` são removidos por inteiro. Portanto, os pares esperados são, por exemplo:

```text
linha_001.bin.png
linha_001.box
```

e não `linha_001.bin.box`.

## 3. Gramática realmente aceita pelo parser

O parser central é `ParseBoxFileStr`, em `tesseract/src/ccstruct/boxread.cpp`.

### 3.1 Forma comum

```text
<label> <left> <bottom> <right> <top> [page]
```

Exemplo:

```text
ἄ 109 4666 135 4703 0
```

Significado:

| Campo | Significado |
|---|---|
| `label` | Uma unidade UTF-8, não necessariamente um único code point |
| `left` | X da borda esquerda |
| `bottom` | Y da borda inferior |
| `right` | X da borda direita |
| `top` | Y da borda superior |
| `page` | Página zero-based; se ausente, permanece 0 |

O label é lido até o primeiro espaço ASCII ou tab. Ele pode conter vários bytes UTF-8 e vários code points, desde que não contenha um espaço ou tab literal. Isso permite representar, por exemplo, uma letra precomposta, um grapheme cluster decomposed ou uma ligatura textual.

### 3.2 Label de espaço

Um único espaço pode ser o label. Por isso uma linha de box de espaço começa visualmente com dois espaços: o primeiro é o label e o segundo separa os campos.

```text
  229 4655 246 4687 0
```

O parser começa consumindo obrigatoriamente ao menos um byte antes de testar o delimitador, o que torna esse caso possível.

### 3.3 Marcador de fim de linha

O fim de uma linha de texto é representado por um label que é um tab real (`U+0009`):

```text
<TAB> 455 4665 456 4666 0
```

Uma representação segura ao gerar programaticamente é:

```python
record = f"\t {left} {bottom} {right} {top} {page}\n"
```

Não se deve escrever os dois caracteres `\\` e `t`. O primeiro byte do registro deve ser `0x09`.

As coordenadas do tab não entram na união do box da linha, porque `TrainFromBoxes` encerra o grupo antes dele. Elas ainda precisam formar um registro sintaticamente válido. Os renderizadores do Tesseract costumam usar um box pequeno imediatamente depois da linha; os scripts locais usam o box da imagem inteira. Ambos funcionam no caminho LSTM.

### 3.4 Forma `WordStr`

```text
WordStr <left> <bottom> <right> <top> <page> #<texto completo>
```

Exemplo:

```text
WordStr 0 0 1250 74 0 #ἄνδρα μοι ἔννεπε
```

Quando o primeiro token é exatamente `WordStr`, o parser procura o primeiro `#` na parte posterior do registro. Se o encontra, substitui o label `WordStr` por tudo que vem depois de `#`. Apenas `CR`/`LF` finais são removidos; espaços no conteúdo não são removidos pelo parser.

No fluxo LSTM, portanto, o vetor de textos recebe diretamente:

```text
ἄνδρα μοι ἔννεπε
```

O `WordStr` é a maneira mais simples de associar uma transcrição inteira a um box de linha, sem dividir espaços, combiners ou clusters manualmente.

Há comentários em `applybox.cpp` que descrevem o conteúdo posterior a `#` como unidades separadas por espaços. Eles pertencem ao caminho legado de resegmentação/classificação de words. No caminho `lstm.train` analisado aqui, a sequência efetiva é `ParseBoxFileStr -> ReadAllBoxes -> TrainFromBoxes`: o texto posterior a `#` é entregue como uma única string e vira diretamente parte da transcrição da linha. Para a pipeline multilinha, o comportamento do parser e de `TrainFromBoxes` é o contrato relevante.

Como `chomp_string` remove apenas `CR` e `LF`, um espaço antes da terminação é preservado no GT. O renderer `wordstrbox` do próprio Tesseract acrescenta espaços entre palavras e pode deixar um espaço final; um gerador customizado deve emitir exatamente a política de whitespace desejada, sem copiar esse detalhe acidentalmente.

### 3.5 Limite de tamanho

`kBoxReadBufSize` vale 1024 bytes. O parser guarda o label e o conteúdo posterior a `#` nesse buffer fixo. Consequências:

- um `WordStr` muito longo é truncado para no máximo 1023 bytes de conteúdo;
- o limite é em bytes UTF-8, não em caracteres;
- uma linha grega com muitos caracteres multibyte atinge o limite antes de uma linha ASCII;
- para transcrições próximas desse limite, é preferível rejeitar/dividir a linha ou usar registros menores por grapheme cluster.

O escritor de `BoxChar` também usa um buffer de linha de 1024 bytes. Isso raramente afeta os boxes por cluster, mas reforça que registros individuais não foram projetados para transcrições arbitrariamente longas.

### 3.6 Validações e tolerâncias do leitor

O leitor:

- aceita e ignora BOM UTF-8 no começo;
- valida o UTF-8 do label;
- aceita `page` ausente como página 0;
- rejeita `right < left` ou `top < bottom`;
- aceita coordenadas iguais, embora possam produzir um `TBOX` vazio e falhar depois;
- não verifica, no parser, se as coordenadas estão dentro da imagem;
- filtra registros por página quando `target_page >= 0`;
- em `ReadAllBoxes`, continua após registros inválidos e retorna sucesso se encontrou pelo menos um válido;
- pode omitir labels de espaço e tab quando chamado com `skip_blanks=true`.

Para criação de `.lstmf`, `TrainLineRecognizer` chama `ReadAllBoxes` com `skip_blanks=false`: espaços e tabs são essenciais e são preservados.

## 4. Sistema de coordenadas

### 4.1 Coordenadas externas do `.box`

O `.box` usa origem no canto inferior esquerdo:

```text
                 (W,H)
   +---------------+
   |               |
   |      box      |
   |               |
   +---------------+
(0,0)
```

Isso é diferente de Pillow, OpenCV, Cairo e Leptonica, que normalmente expressam posições de imagem a partir do canto superior esquerdo.

Para uma linha colada num canvas de altura `H`, com posição top-left `(x, y)`, largura `w` e altura `h`:

```text
left   = x
bottom = H - (y + h)
right  = x + w
top    = H - y
```

Conversão inversa usada para recortar com Leptonica:

```text
x_top_left = left
y_top_left = image_height - top
width      = right - left
height     = top - bottom
```

Essa conversão aparece em:

- `BoxChar::GetTesseractBoxStr`, ao escrever o `.box`;
- `Tesseract::GetRectImage`, ao voltar de `TBOX` para `boxCreate` da Leptonica.

### 4.2 Página

O último campo é zero-based:

```text
0 = primeira página TIFF
1 = segunda página TIFF
2 = terceira página TIFF
```

Ao processar o TIFF, `ProcessPagesMultipageTiff`, em `tesseract/src/api/baseapi.cpp`, incrementa o índice e define `applybox_page`. Todas as leituras subsequentes selecionam somente os registros desse índice.

## 5. Como `text2image` produz os boxes

### 5.1 Layout de página

`text2image` cria um `StringRenderer` com Pango/Cairo. Por padrão:

```text
xsize       = 3600
ysize       = 4800
resolution  = 300 dpi
margin      = 100
leading     = 12 no text2image; o tesstrain local usa 32 se não houver override
wrap        = PANGO_WRAP_WORD_CHAR
```

A largura de layout é:

```text
page_width - 2 * horizontal_margin
```

O Pango respeita newlines do texto e também quebra linhas automaticamente por palavra, com fallback por caractere.

`StringRenderer::FindFirstPageBreakOffset`:

1. envia ao Pango até 15000 caracteres Unicode do texto restante;
2. percorre as linhas do layout;
3. mede o retângulo de tinta de cada linha;
4. para antes da primeira linha cuja borda inferior excederia a altura útil;
5. devolve o offset em bytes UTF-8 onde começa a próxima página.

`text2image.cpp` repete esse processo até consumir o texto ou alcançar `max_pages`.

### 5.2 Unidade geométrica: cluster do Pango

`StringRenderer::ComputeClusterBoxes` não itera simplesmente sobre code points Python. Ele itera sobre clusters do layout do Pango.

Para cada cluster:

1. obtém os índices inicial/final em bytes UTF-8;
2. obtém o `PangoRectangle` de tinta;
3. associa o substring UTF-8 correspondente;
4. cria um `BoxChar` com texto, retângulo e página;
5. mantém os objetos ordenados pelo offset lógico no texto.

Isso é importante para:

- letras com diacríticos combinantes;
- shaping complexo;
- ligaturas;
- scripts em que um cluster visual contém vários code points.

Há ainda uma segunda leitura via `PangoGlyphItemIter` para corrigir o texto de clusters em casos de ligaturas como Lam-Alif.

### 5.3 Espaços e newlines ainda não têm box

Clusters de whitespace ou de dimensão zero geram inicialmente um `BoxChar(" ")` sem geometria. Newlines explícitos são ignorados como clusters desenháveis.

Antes de escrever o arquivo, `BoxChar::PrepareToWrite` transforma essa representação intermediária:

1. detecta se o conteúdo é majoritariamente RTL;
2. detecta se o layout é majoritariamente vertical;
3. identifica mudanças de linha pela mudança brusca da posição dos boxes;
4. insere `BoxChar("\t")` nos fins de linha;
5. converte whitespaces sem box em espaços com geometria interpolada entre vizinhos;
6. reordena boxes RTL segundo as regras internas;
7. converte as coordenadas top-left para bottom-left ao escrever.

### 5.4 Como a mudança de linha é inferida

`InsertNewlines` observa o deslocamento entre boxes consecutivos. Em texto horizontal LTR, um grande retorno de X indica que o próximo cluster começou em outra linha. Em RTL o sinal é invertido. Em texto vertical, o teste usa Y.

O algoritmo mantém o maior avanço observado e considera newline quando o retorno na direção principal supera esse avanço. O tab criado normalmente recebe um box 1×1 perto do último cluster da linha.

Portanto, no `.box` sintético final, o tab não vem diretamente do caractere newline original: ele é reconstruído a partir da geometria do layout.

### 5.5 Boxes de espaço

`InsertSpaces` interpola o espaço entre o box anterior e o próximo. Para itálico e formas estilizadas, os limites podem se cruzar; o código força largura e altura mínimas de um pixel.

Para RTL, a interpolação considera os extremos dos boxes do trecho anterior e posterior, porque a ordem lógica e a ordem geométrica podem divergir.

### 5.6 Rotação e distorção

Quando `DegradeImage` gira a página, `text2image` chama também `RotatePageBoxes` com o mesmo ângulo. Assim, a anotação acompanha a imagem degradada.

Depois:

1. a imagem é convertida para 8 bits;
2. aplica-se threshold fixo 128;
3. o resultado 1-bit é gravado em TIFF Group 4;
4. primeira página usa modo `w`, páginas seguintes usam modo `a`.

O `.box` só é escrito depois de todas as páginas, reunindo todos os `BoxChar` acumulados.

## 6. Três representações de box compatíveis com o treino LSTM

### 6.1 Boxes geométricos por cluster, produzidos por `text2image`

```text
ἄ 109 4666 135 4703 0
ν 135 4666 156 4688 0
δ 157 4666 178 4703 0
ρ 178 4655 203 4688 0
α 206 4666 229 4687 0
  229 4655 246 4687 0
μ 246 4655 273 4687 0
...
<TAB> 455 4665 456 4666 0
```

Vantagens:

- representa clusters reais;
- fornece o box apertado da linha pela união dos clusters;
- acompanha rotações e layout complexo.

Desvantagem: é difícil reconstruir corretamente se a pipeline só conhece imagem e transcrição da linha.

### 6.2 Formato `lstmbox`: cada unidade recebe o box da linha inteira

O renderer `tesseract/src/api/lstmboxrenderer.cpp` emite cada símbolo com as mesmas coordenadas da linha completa:

```text
ἄ 0 0 1250 74 0
ν 0 0 1250 74 0
δ 0 0 1250 74 0
ρ 0 0 1250 74 0
α 0 0 1250 74 0
  0 0 1250 74 0
...
<TAB> 0 0 1250 74 0
```

Isso funciona porque `TrainFromBoxes`:

- concatena os labels para criar a transcrição;
- calcula a união dos boxes para achar o box da linha;
- não exige uma geometria distinta por símbolo.

Os scripts `generate_line_box.py` e `generate_line_syllable_box.py` seguem essa ideia.

### 6.3 Formato `WordStr`: um registro contém a linha toda

```text
WordStr 0 0 1250 74 0 #ἄνδρα μοι ἔννεπε
<TAB> 0 0 1250 74 0
```

O renderer correspondente está em `tesseract/src/api/wordstrboxrenderer.cpp`. Para LSTM, o conteúdo posterior a `#` vira um único elemento de `texts`; como há um tab logo depois, esse elemento já é a transcrição integral da amostra.

Vantagens:

- evita segmentar grapheme clusters;
- preserva espaços internos naturalmente;
- reduz muito o tamanho do `.box`.

Limitação principal: o conteúdo precisa caber no buffer de 1024 bytes.

## 7. Como os boxes viram linhas no `.lstmf`

O caminho central está em `tesseract/src/ccmain/linerec.cpp`.

### 7.1 Uma passagem por página TIFF

Para cada página:

1. `ProcessPagesMultipageTiff` define `applybox_page`;
2. a página é submetida à segmentação (`FindLines`);
3. `TrainLineRecognizer` abre o `.box` pelo nome da imagem;
4. `ReadAllBoxes(applybox_page, false, ...)` seleciona os registros da página;
5. os registros são passados a `TrainFromBoxes`.

No programa de linha de comando, se não houver `--psm`, o default efetivo é `PSM_AUTO` (3). O Makefile para imagens individuais usa explicitamente `PSM_RAW_LINE` (13).

### 7.2 Agrupamento por tab

`TrainFromBoxes` ignora tabs iniciais e então repete:

```text
start_box = primeiro registro não-tab
end_box   = primeiro tab posterior ou fim do vetor
linha     = registros [start_box, end_box)
```

Para esse grupo:

```text
line_str = concatenação dos labels, sem separador
line_box = união geométrica de todos os boxes do grupo
```

Exemplos:

```text
["ἄ", "ν", "δ", "ρ", "α"] -> "ἄνδρα"
["WordStr convertido para texto completo"] -> texto completo
```

O tab não entra nem na transcrição nem na união geométrica.

Sem tab entre duas linhas anotadas, seus labels são concatenados e a união cobre ambas, produzindo uma amostra incorreta.

### 7.3 Associação com a segmentação da página

Os boxes não substituem completamente a segmentação. O Tesseract já executou `FindLines` e possui uma lista de blocos detectados.

Para cada `line_box`, `TrainFromBoxes` procura o bloco textual com maior área de interseção, mas só considera um bloco se `block_box.major_overlap(line_box)` for verdadeiro.

`major_overlap` exige, separadamente em X e Y, sobreposição de pelo menos metade da menor dimensão entre os dois boxes. Entre os candidatos válidos, ganha o de maior área de interseção.

Observe que o código escolhe um `BLOCK`, não tenta casar o box do GT com uma `ROW` detectada individual. Um único bloco uniforme pode conter todas as linhas empilhadas da página, e cada anotação ainda será recortada separadamente a partir de seu próprio `line_box`. Isso torna `--psm 6` particularmente coerente para canvases sintéticos multilinha.

Se nenhum bloco satisfizer a condição:

```text
No block overlapping textline: <transcrição>
```

e a linha não entra no `.lstmf`.

Isso explica por que boxes line-level podem cobrir a imagem inteira quando a imagem contém uma única linha (`--psm 13`), mas precisam cobrir somente sua região real em páginas com várias linhas. Não é necessário que o segmentador encontre exatamente a mesma fronteira de linha; é necessário que exista um bloco textual suficientemente sobreposto.

### 7.4 Recorte

`GetLineData` chama `GetRectImage`:

1. expande o `line_box` em `kImagePadding = 4` pixels em todos os lados;
2. corrige o box conforme a rotação do bloco;
3. limita-o às bordas da imagem;
4. converte bottom-left para top-left;
5. recorta com `pixClipRectangle`;
6. desfaz rotações ortogonais do bloco;
7. converte imagens abaixo de 8 bits para grayscale 8-bit;
8. marca texto vertical quando aplicável.

Não há normalização geométrica adicional nesse momento. O redimensionamento para a altura esperada pela rede ocorre mais tarde, durante a preparação da entrada LSTM.

### 7.5 Remapeamento dos boxes

Os boxes do grupo são:

- rotacionados como o bloco;
- deslocados para se tornarem relativos ao recorte;
- anexados ao `ImageData` junto com os labels.

`ImageData::AddBoxes` constrói sua `transcription_` concatenando novamente os labels cuja página corresponde à amostra.

## 8. Conteúdo e persistência do `.lstmf`

### 8.1 Estrutura

`DocumentData::SaveDocument` serializa um vetor de ponteiros para `ImageData`.

Cada `ImageData` serializa, nesta ordem:

1. `imagefilename_`;
2. `page_number_`, inicialmente preenchido com a página TIFF de origem;
3. `image_data_`;
4. `language_`;
5. `transcription_`;
6. `boxes_`;
7. `box_texts_`;
8. `vertical_text_`.

O recorte de linha é codificado em memória como PNG; se o suporte PNG da Leptonica não estiver disponível, o fallback é PNM.

Há uma ressalva importante para inspeção posterior. `GetLineData` não preenche `imagefilename_`. Quando `DocumentData::LoadDocument` desserializa uma amostra cujo `imagefilename_` está vazio, ele atribui o nome do `.lstmf` e substitui `page_number_` pelo índice interno da amostra no documento. Portanto, embora a página TIFF seja serializada durante a geração, a API normal de carga não a preserva como proveniência observável. Uma pipeline que precise relacionar a amostra à página TIFF e ao registro de origem deve guardar essa relação em manifesto externo.

### 8.2 Uma “page” interna é uma linha

A nomenclatura de `DocumentData` é histórica. No `.lstmf` criado por `lstm.train`, cada elemento de `pages_` é um recorte de linha, não a página TIFF original.

Assim:

```text
1 TIFF multipágina
  × várias páginas físicas
  × várias linhas por página
  -> 1 lstmf
  -> N ImageData internos, normalmente um por linha válida
```

### 8.3 Append entre páginas e embaralhamento

Na primeira página (`applybox_page == 0`), um `DocumentData` novo é criado. Nas páginas seguintes:

1. o `.lstmf` já salvo é carregado por inteiro;
2. as linhas da página atual são anexadas;
3. todo o vetor é embaralhado;
4. o arquivo completo é salvo novamente.

O seed do shuffle deriva do nome do documento. A ordem final não deve ser interpretada como ordem de leitura do TIFF.

Esse desenho também significa que criar um TIFF com uma única linha por página é funcional, mas pode ser caro: para cada página o `.lstmf` crescente é relido e regravado. Se houver batching, é melhor colocar várias linhas em cada página.

### 8.4 O que o treinador realmente usa

Em `LSTMTrainer::PrepareForBackward`, o ground truth é obtido de:

```cpp
trainingdata->transcription()
```

e codificado pelo recoder/unicharset para criar os alvos CTC. Na árvore analisada, os boxes serializados não são usados para posicionar targets por caractere. A presença ou ausência de boxes influencia a heurística de inversão da imagem:

```cpp
bool invert = trainingdata->boxes().empty();
```

Logo:

- a transcrição exata é indispensável;
- os boxes são indispensáveis antes da serialização para separar/localizar as linhas;
- boxes de caractere exatos não são necessários para o alinhamento CTC;
- é preferível um box de linha correto a boxes de caracteres inventados e inconsistentes.

## 9. Imagens separadas por linha: contrato de entrada, não formato de saída

Entrada conceitual:

```text
Sample {
    id
    image_path
    transcription
}
```

### 9.1 Conversão um-a-um como referência, não como arquitetura de produção

Para entender o contrato mínimo, uma única amostra poderia ser convertida assim:

1. ler a imagem e obter `W × H`;
2. validar que a transcrição contém uma única linha lógica e não é vazia;
3. aplicar a política Unicode desejada, normalmente NFC para este projeto;
4. garantir que imagem, `.box` e outputbase compartilham o mesmo stem;
5. gerar um box line-level;
6. executar Tesseract com `--psm 13`;
7. validar exit code, existência e tamanho não zero do `.lstmf`.

Com `WordStr`:

```text
WordStr 0 0 W H 0 #<transcrição>
<TAB> 0 0 W H 0
```

Com labels menores no estilo `lstmbox`:

```text
<cluster-1> 0 0 W H 0
<cluster-2> 0 0 W H 0
...
<TAB> 0 0 W H 0
```

Comando:

```bash
tesseract linha_000001.png linha_000001 --psm 13 lstm.train
```

O Makefile local implementa precisamente a conversão por linha nas regras `%.lstmf`. Esse caminho é útil para testes, depuração e pequenos conjuntos, mas não é recomendado para o dataset grande em questão: para `N` linhas ele acrescenta aproximadamente `N` arquivos `.box` e `N` arquivos `.lstmf` aos `N` arquivos de imagem e `N` arquivos de GT já existentes.

Na arquitetura multilinha, a mesma representação line-level é usada, mas seus registros são anexados ao `.box` do bundle, e a imagem é colada diretamente num canvas de página mantido em memória. Não se cria nenhum `.box` por linha.

### 9.2 Escolha entre `WordStr` e registros por cluster

Use `WordStr` quando:

- a transcrição UTF-8 completa fica confortavelmente abaixo de 1024 bytes;
- não é necessário inspecionar boxes por unidade;
- quer evitar erros de segmentação Unicode na pipeline externa.

Use registros por cluster quando:

- a linha pode exceder o buffer de `WordStr`;
- quer que o `.box` seja também inspecionável por unidade;
- já dispõe de uma implementação confiável de extended grapheme clusters;
- precisa seguir uma política específica de unidades reconhecíveis.

Não é necessário conhecer a geometria de cada cluster: todos podem usar `0 0 W H` para uma imagem que contém somente uma linha.

### 9.3 Observação sobre os scripts locais

`generate_line_box.py`:

- lê exatamente uma linha;
- usa `.strip()` e portanto remove whitespace nas extremidades;
- normaliza para NFC;
- tenta anexar combining marks ao caractere anterior;
- atribui o box da imagem inteira a cada unidade;
- termina com tab.

Essa lógica não implementa por completo Unicode extended grapheme clusters. Sequências com vários combining marks consecutivos podem ser divididas de maneira inesperada. Para grego politônico, `WordStr` ou uma biblioteca que implemente `\X`/UAX #29 é mais seguro.

`generate_wordstr_box.py` também normaliza NFC e usa o box integral, mas aplica `bidi.algorithm.get_display` para Indic/RTL. Isso é uma política específica do script, não uma transformação feita pelo parser `WordStr`. Uma nova pipeline deve decidir explicitamente se o ground truth será lógico ou visual conforme o modelo e a língua, em vez de aplicar BiDi indiscriminadamente.

### 9.4 Não remover informação do GT por acidente

Evite:

```python
text = file.read().strip()
```

se espaços nas extremidades fizerem parte da política de transcrição. Prefira remover somente uma terminação de linha conhecida:

```python
text = file.read()
if text.endswith("\r\n"):
    text = text[:-2]
elif text.endswith("\n"):
    text = text[:-1]
```

Depois valide se não restaram `CR`/`LF` internos.

## 10. Pipeline recomendada: bundles TIFF multipágina e `.lstmf` multilinha

Esta é a opção principal quando filesystem bloat é uma restrição. O objetivo é transformar `N` pares linha/GT em `B` bundles, com `B << N`.

Aplicado ao corpus real de `data/migne-ground-truth.old`, o agregador deve ler cada PNG de uma única linha e seu `.gt.txt`, colar várias dessas linhas em páginas virtuais e gerar `.lstmf` multilinha. A identidade, os pixels e o GT de cada linha continuam reais; somente deixam de estar serializados em um arquivo `.lstmf` exclusivo.

Se cada bundle contiver aproximadamente `L` linhas:

```text
B = ceil(N / L)
```

Arquivos adicionais persistentes:

```text
B arquivos .lstmf
+ 1 ou poucas listas de treino/eval
+ opcionalmente B manifests de auditoria
```

Arquivos intermediários simultâneos podem ser limitados aos bundles atualmente processados:

```text
até jobs_paralelos × (.tif + .box + .lstmf temporário)
```

### 10.1 Parâmetros úteis

```text
canvas_width
canvas_height
margin_left/right/top/bottom
line_gap
max_lines_per_page
horizontal_alignment ou jitter_x
background
bit_depth e compressão TIFF
page_segmentation_mode
target_lines_per_bundle
target_bytes_per_bundle
max_pages_per_bundle
worker_count
keep_tiff_box
```

Há dois níveis de agregação:

- **página física TIFF**: canvas que contém muitas linhas empilhadas;
- **bundle/documento**: TIFF multipágina que produz exatamente um `.lstmf`.

Não confundir `lines_per_page` com `lines_per_bundle`:

```text
lines_per_bundle ≈ lines_per_page × pages_per_bundle
```

### 10.2 Empacotamento

Para cada linha individual:

1. verificar se cabe na largura útil;
2. redimensionar, rejeitar ou criar um canvas maior segundo uma política explícita;
3. se não houver espaço vertical, finalizar a página atual;
4. colar a imagem em `(x, y)` no sistema top-left;
5. calcular o box bottom-left;
6. escrever um `WordStr` ou uma sequência de labels;
7. escrever o tab de fim de linha;
8. continuar na próxima posição vertical.

As páginas devem ser densas porque o custo da conversão multipágina não depende somente da quantidade de linhas. A cada página posterior, `TrainLineRecognizer` carrega o `.lstmf` já existente, acrescenta linhas, embaralha e regrava o documento. Muitas páginas pouco ocupadas geram amplificação de I/O. O melhor compromisso é:

- várias linhas por página;
- poucas páginas razoavelmente cheias por bundle;
- bundles grandes o bastante para reduzir inodes, mas pequenos o bastante para reprocessamento e memória previsíveis.

Pseudocódigo:

```python
pages = []
records = []
page_index = 0
canvas = new_canvas(CANVAS_W, CANVAS_H)
y = MARGIN_TOP

for image, text in samples:
    image, text = validate_and_normalize(image, text)

    if image.width > CANVAS_W - MARGIN_LEFT - MARGIN_RIGHT:
        image = apply_oversize_policy(image)

    if y + image.height > CANVAS_H - MARGIN_BOTTOM:
        pages.append(canvas)
        canvas = new_canvas(CANVAS_W, CANVAS_H)
        page_index += 1
        y = MARGIN_TOP

    x = choose_x(image.width)
    canvas.paste(image, (x, y))

    left = x
    bottom = CANVAS_H - (y + image.height)
    right = x + image.width
    top = CANVAS_H - y

    records.append(
        f"WordStr {left} {bottom} {right} {top} "
        f"{page_index} #{text}\n"
    )
    records.append(
        f"\t {left} {bottom} {right} {top} {page_index}\n"
    )

    y += image.height + LINE_GAP

pages.append(canvas)
write_multipage_tiff(pages, "bundle.tif")
write_utf8(records, "bundle.box")
run(["tesseract", "bundle.tif", "bundle", "lstm.train"])
```

O pseudocódigo acima mostra um bundle. A pipeline externa deve fechar o bundle também quando alcançar `target_lines_per_bundle`, `target_bytes_per_bundle` ou `max_pages_per_bundle`, gerar o próximo basename e continuar.

### 10.3 Algoritmo de bundling completo

```text
entrada:
    manifest ordenado de Sample(id, image_path, transcription)
    configuração de canvas, páginas e tamanho de bundle

para bundle_index = 0, 1, ...:
    criar bundle temporário
    criar primeira página em memória
    abrir um único writer de bundle.box

    enquanto houver samples e o limite do bundle não foi atingido:
        carregar uma imagem individual
        validar/normalizar o GT

        se a linha não cabe na largura útil:
            aplicar política configurada: rejeitar, reduzir ou canvas especial

        se a linha não cabe verticalmente na página atual:
            anexar a página ao TIFF multipágina
            liberar o canvas
            iniciar nova página

        colar a linha no canvas
        calcular box no sistema bottom-left
        anexar WordStr/labels ao bundle.box
        anexar tab ao bundle.box
        registrar sample no manifest de auditoria do bundle

    anexar a última página ao TIFF
    fechar e fsync/flush dos intermediários
    executar tesseract bundle.tif bundle.tmp lstm.train
    validar bundle.tmp.lstmf
    publicar atomicamente como bundle.lstmf
    registrar bundle.lstmf na lista de treino/eval
    opcionalmente remover/mover bundle.tif e bundle.box
```

O canvas deve ser mantido em memória. Não é necessário gerar um PNG temporário por página: um writer TIFF multipágina pode receber cada canvas finalizado e anexá-lo diretamente.

### 10.4 Critérios para encerrar um bundle

Um único número fixo de linhas funciona, mas uma política combinada é mais segura:

```text
fechar bundle quando qualquer condição for verdadeira:
    lines_in_bundle >= target_lines
    pages_in_bundle >= max_pages
    estimated_uncompressed_pixels >= pixel_budget
    estimated_output_bytes >= byte_budget
```

O número de linhas é o principal controle de uniformidade. O orçamento de pixels/bytes impede que linhas excepcionalmente largas ou altas produzam bundles desproporcionais.

Não existe um tamanho universal ótimo no código. Ele deve ser medido no ambiente real usando:

- tempo de geração por bundle;
- pico de RSS do processo `tesseract`;
- tamanho médio do `.lstmf`;
- tempo de restart após falha;
- throughput do filesystem durante `lstmtraining`;
- quantidade total de inodes.

Como ponto de partida operacional, escolha um alvo de linhas que produza dezenas ou centenas de `.lstmf`, não dezenas de milhares, e ajuste por medição. A pipeline sintética `make_train_v2.sh` já oferece uma referência local de aproximadamente 5.000 linhas por `.lstmf`. Esse valor não deve ser transferido automaticamente aos recortes reais: dimensões, profundidade, ruído e compressibilidade das linhas reais podem alterar bastante memória, tempo e tamanho final. Ainda assim, 5.000 linhas por bundle é um ponto de partida concreto a ser medido para a nova pipeline multilinha.

### 10.5 Uniformidade dos bundles e `DocumentCache`

Cada `.lstmf` é um `DocumentData`, e cada linha interna é uma “page” para o cache do treinador.

O `lstmtraining` possui duas estratégias:

- `CS_ROUND_ROBIN`, usada por padrão quando `--sequential_training` está ausente;
- `CS_SEQUENTIAL`, usada quando `--sequential_training` está ativo.

No modo round-robin, o cache alterna uma linha de cada `.lstmf`. Ele não exige contagens iguais, mas é descrito pelo próprio código como intensivo em acesso a disco.

No modo sequential, o código usa a quantidade de linhas do primeiro `.lstmf` como se fosse a quantidade de todos. Se bundles posteriores forem menores, algumas linhas são reutilizadas; se forem maiores, algumas podem não ser visitadas naquele mapeamento. O `LSTMTester` também carrega avaliação com `CS_SEQUENTIAL`.

Por isso, a pipeline deve:

- manter todos os bundles, exceto talvez o último, com a mesma quantidade de linhas válidas;
- não colocar um bundle parcial como primeiro item da lista;
- preferencialmente redistribuir o resto entre os últimos bundles;
- separar train/eval antes ou durante o bundling e uniformizar cada conjunto;
- registrar a contagem efetivamente aceita, não apenas a quantidade tentada.

Uma estratégia para evitar um último bundle muito pequeno é, dado `N` e um alvo `L`:

```text
B = ceil(N / L)
base = floor(N / B)
resto = N mod B

primeiros 'resto' bundles: base + 1 linhas
demais bundles:            base linhas
```

Isso pressupõe que todas as linhas sejam aceitas. Como algumas podem ser descartadas por segmentação, a validação pós-geração ainda é necessária.

### 10.6 Separação train/eval

Para impedir vazamento entre treino e avaliação, a divisão deve ocorrer por identificador lógico antes do empacotamento. Depois, crie bundles separados:

```text
train/bundle_00000.lstmf
train/bundle_00001.lstmf
...
eval/bundle_00000.lstmf
eval/bundle_00001.lstmf
```

Não divida simplesmente a lista de `.lstmf` depois de misturar linhas correlacionadas se várias variantes da mesma origem puderem acabar em conjuntos diferentes. O manifest deve carregar a chave de agrupamento necessária para a política de split.

### 10.7 Publicação atômica e retomada

Para não confundir um arquivo parcial com bundle concluído:

1. gere em diretório temporário no mesmo filesystem do destino;
2. use um outputbase temporário;
3. valide o `.lstmf` e as contagens;
4. renomeie atomicamente para o nome definitivo;
5. só então atualize a lista/manifest;
6. em restart, pule apenas bundles publicados e validados.

Um manifest por bundle pode conter poucas dezenas de bytes por linha em um único arquivo, por exemplo:

```text
sample_id<TAB>page<TAB>left<TAB>bottom<TAB>right<TAB>top<TAB>sha256_gt
```

Isso preserva auditabilidade sem recriar um sidecar por linha.

### 10.8 PSM

- Sem `--psm`, o programa Tesseract usa `PSM_AUTO` (3), reproduzindo o caminho do `src/tesstrain`.
- Para um canvas conhecido como bloco vertical uniforme, `--psm 6` pode reduzir ambiguidades.
- Para uma única linha por imagem/página, use `--psm 13` como no Makefile local.

O box define onde está a verdade, mas não elimina a necessidade de um bloco detectado sobreposto. Portanto, `line_gap`, margens, contraste e PSM devem ser validados empiricamente.

### 10.9 TIFF

O `text2image` produz páginas 1-bit com compressão Group 4, mas `lstm.train` aceita outras profundidades suportadas pela Leptonica. Para linhas reais ou antialiasing valioso, não é necessário reproduzir o threshold 128. Pode-se usar TIFF grayscale lossless, desde que todas as páginas sejam legíveis e mantenham as coordenadas esperadas.

### 10.10 Ciclo de vida dos arquivos

Uma política adequada para minimizar bloat é:

| Artefato | Persistência sugerida |
|---|---|
| Imagens de linha originais | Fonte canônica ou arquivadas em shard/tar conforme a pipeline proprietária |
| GT individual | Preferencialmente consolidado num manifest; preservar sidecars se forem a fonte canônica |
| `bundle.tif` | Temporário ou artefato opcional de depuração |
| `bundle.box` | Temporário ou artefato opcional de auditoria |
| `bundle.lstmf` | Persistente para treino |
| manifest do bundle | Persistente e pequeno |
| lista train/eval | Persistente |

Não remova os arquivos de linha originais automaticamente só porque um `.lstmf` foi produzido. Isso é uma decisão de retenção independente e potencialmente destrutiva. Se a pipeline for dona dos originais, uma alternativa recuperável é agrupá-los em shards TAR antes de remover os arquivos soltos.

## 11. Falhas típicas e sua causa no código

| Sintoma | Causa provável |
|---|---|
| `Cannot read box data` | Basename diferente, `.box` ausente ou regra especial de `.bin/.nrm/.raw.png` ignorada |
| `Failed to read boxes` | Nenhum registro válido para a página atual |
| `Bad box coordinates` | Ordem de coordenadas inválida ou campos não numéricos |
| `No block overlapping textline` | Box não se sobrepõe suficientemente a um bloco encontrado por `FindLines` |
| Menos amostras no `.lstmf` que linhas anotadas | Linhas sem bloco correspondente ou recortes nulos foram descartados |
| Duas linhas viram uma amostra | Tab ausente entre seus registros |
| Texto perde espaços | Registros de espaço omitidos no formato por cluster, ou uso indevido de `.strip()` |
| Texto `WordStr` truncado | Conteúdo UTF-8 ultrapassou o buffer de 1024 bytes |
| GT grego diverge apesar de parecer igual | Diferença NFC/NFD ou divisão incorreta de combining marks |
| Página posterior usa GT da página errada | Campo `page` incorreto; ele é zero-based |
| Box aparece invertido verticalmente | Coordenadas top-left foram escritas diretamente sem converter Y |
| `.lstmf` fica muito caro de gerar | Muitas páginas TIFF, porque o arquivo crescente é carregado e regravado por página |

## 12. Invariantes para validação automática

Antes de chamar Tesseract, uma pipeline deveria verificar:

1. imagem e `.box` resolvem para o mesmo basename;
2. cada amostra tem transcrição não vazia e sem newline interno;
3. cada linha anotada termina com um tab literal;
4. `0 <= left < right <= page_width`;
5. `0 <= bottom < top <= page_height`;
6. todo `page` está entre `0` e `num_tiff_pages - 1`;
7. registros de uma linha usam o mesmo índice de página;
8. todo `WordStr` possui `#`;
9. o conteúdo UTF-8 de `WordStr` cabe com folga em 1024 bytes;
10. a concatenação dos labels antes de cada tab é exatamente o GT esperado;
11. o box de cada linha cobre tinta suficiente e não cobre linhas vizinhas;
12. o processo Tesseract retorna zero e cria `.lstmf` não vazio;
13. logs não contêm uma quantidade anormal de `No block overlapping textline`;
14. o número de amostras internas corresponde ao número de linhas aceitas.

## 13. Caminho alternativo sem `.box`/`.lstmf`

A árvore local possui um atalho em `DocumentData::ReCachePages`: quando um item da lista de treino termina em `.png`, a implementação procura um `.gt.txt` de mesmo stem, carrega a primeira linha e constrói diretamente um `ImageData`.

Esse caminho:

- é condicionado à forma como o Tesseract foi compilado;
- aparece na árvore 5.5.2 analisada, mas não deve ser presumido no executável 5.3.4 instalado;
- aceita especificamente `.png` nesse ramo;
- evita a criação de `.box` e `.lstmf`.

Para compatibilidade entre versões e ferramentas, a geração explícita de `.lstmf` continua sendo a opção mais previsível.

## 14. Mapa do código consultado

| Arquivo | Responsabilidade relevante |
|---|---|
| `src/tesstrain/wrapper.py` | Ordem das fases |
| `src/tesstrain/generate.py` | Chamada a `text2image`, `unicharset_extractor` e `tesseract ... lstm.train` |
| `src/tesstrain/language_specific.py` | Leading, normalização, RTL, exposições e argumentos extras |
| `tesseract/src/training/text2image.cpp` | Loop de páginas, degradação, binarização e escrita TIFF |
| `tesseract/src/training/pango/stringrenderer.cpp` | Paginação Pango, renderização e boxes de cluster |
| `tesseract/src/training/pango/boxchar.cpp` | Espaços, tabs, RTL/vertical, rotação e serialização textual do `.box` |
| `tesseract/src/ccstruct/boxread.cpp` | Descoberta do basename, parser comum e `WordStr` |
| `tesseract/src/api/lstmboxrenderer.cpp` | Formato em que cada símbolo recebe o box da linha inteira |
| `tesseract/src/api/wordstrboxrenderer.cpp` | Formato `WordStr` por linha |
| `tesseract/src/api/baseapi.cpp` | Iteração de TIFF multipágina e `applybox_page` |
| `tesseract/src/ccmain/linerec.cpp` | Agrupamento por tab, associação a bloco e recorte de linhas |
| `tesseract/src/ccstruct/rect.h` | Regra de `major_overlap` |
| `tesseract/src/ccstruct/imagedata.cpp` | Conteúdo de `ImageData`, PNG interno e `DocumentData` |
| `tesseract/src/training/unicharset/lstmtrainer.cpp` | Uso da transcrição como target e heurística baseada na presença de boxes |
| `tesseract/tessdata/configs/lstm.train` | Ativação do modo de treino de reconhecedor de linha |
| `generate_line_box.py` | Boxes line-level repetidos por unidade |
| `generate_wordstr_box.py` | `WordStr` para Indic/RTL |
| `generate_line_syllable_box.py` | Agrupamento simplificado para Devanagari |
| `Makefile` | Pipeline prática de imagem de linha + `.gt.txt` para `.lstmf` com PSM 13 |

## Conclusão

Para uma pipeline que já possui linhas renderizadas individualmente e sofre com filesystem bloat, o contrato mínimo de cada linha continua sendo:

```text
imagem de uma linha
+ transcrição UTF-8 exata
+ box que cobre a linha
+ tab de fim de linha
-> um registro line-level dentro do bundle.box
-> um recorte ImageData dentro do bundle.lstmf
```

O formato mais simples é `WordStr`, desde que a linha caiba no limite de 1024 bytes. Para textos maiores ou quando se deseja maior transparência Unicode, use registros por grapheme cluster.

A saída recomendada não é um `.lstmf` por linha. O agregador deve colar muitas linhas em cada canvas, agrupar várias páginas densas num TIFF e produzir um `.lstmf` por bundle. Dessa forma, a unidade lógica de treino continua sendo a linha, enquanto a unidade física de armazenamento passa a ser um bundle grande, uniforme, auditável e retomável.
