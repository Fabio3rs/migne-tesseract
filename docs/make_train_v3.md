# V3 em C++23 para Migne512

Execute na raiz de tesstrain. Os scripts `make_train_v3.sh` e `compare_v3.sh` chamam os programas em [tools/train_v3](../tools/train_v3). A geração, o inspetor e a auditoria rodam sem Python. O gerador usa o módulo local [pdfocr.ocr.noise](../tools/ocr/modules/pdfocr.ocr.noise.cppm).

O ambiente Linux precisa de `cxx_execute`, dos módulos `opencv4`, `argparse`, `pangocairo`, `openssl` e `icu_uc`, de Pango/Cairo, GLib, ICU, libtiff, OpenSSL, nlohmann/json e do Tesseract compilado em `tesseract/build`. O script compila o inspetor com g++ e a biblioteca estática local. A primeira execução prepara os binários em `work/.tools`. As fontes padrão são New Athena Unicode, Old Standard TT e GFS Didot.

Nas novas execuções, `-l migne512` é o padrão e carrega `./migne512.traineddata` para gerar o LSTMF. O arquivo da raiz contém a camada Lfx512. O arquivo de mesmo nome em `data/migne512/` é outro modelo, usado pelo `train512.sh`. A opção `--traineddata` extrai o alfabeto para conferir as transcrições antes da geração. É independente de `-l` e pode ser substituída por `--unicharset`.

```bash
./make_train_v3.sh -o work/amostra-v3 --limit 360 -c 200 \
  --preview 12 --keep-pages --traineddata migne512.traineddata
./make_train_v3.sh -o work/treino-v3-cpp --jobs 20 \
  --clean-prob 0.10 --light-prob 0.20 --stack-prob 0.15
```

Os testes de integração usam `pytest` e Pillow. Execute `.venv/bin/pytest -q tests/test_train_v3.py` para conferir os recortes, as transcrições e a retomada.

Escolha um diretório novo para a primeira execução. Sem limite, a entrada padrão tem cerca de 4,34 milhões de linhas. Use primeiro uma amostra. A V2 continua disponível.

Para retomar uma geração interrompida, repita o comando com `--resume` depois que os processos anteriores terminarem. Por exemplo,

```bash
./make_train_v3.sh -o work/treino-v3 --clean-prob 0.10 --light-prob 0.20 \
  --stack-prob 0.15 --jobs 20 --resume
```

É possível mudar `--jobs`. Mantenha o corpus e as opções de geração. A retomada exige `config.json` e a ausência de `list.train`. Para cada LSTMF existente, o gerador confere o SHA-256 e compara as linhas e transcrições do manifesto com a entrada. Uma divergência interrompe a execução. Os chunks ausentes são refeitos por inteiro. Os arquivos já validados conservam a renderização original.

Em saídas da V3 Python, a retomada lê o idioma de `config.json` e procura o modelo em `$PDFOCR_ROOT` (padrão `../pdfocr`). Os lotes pendentes usam C++ e registram `generator: v3-cpp-1` no manifesto. Os geradores aleatórios e a esqueletização mudaram. A semente reproduz os resultados no mesmo ambiente C++ independentemente de `--jobs`. Para obter um conjunto inteiramente nativo com o modelo da raiz, use um diretório novo.

Cada linha física não vazia vira uma transcrição NFC com espaços normalizados. A V3 usa Pango/Cairo a 2×, seleciona fonte e ruído por linha com semente reproduzível e agrupa as linhas inteiras por modo de cor. O gerador mantém os recortes em memória como matrizes OpenCV e os copia diretamente para o TIFF. Só grava PNGs de prévia com `--preview`. O planejador local monta páginas TIFF de até 3600 × 4096 a 300 dpi, reserva páginas maiores para linhas largas e remove o espaço em branco excedente nas bordas direita e inferior antes de gravar. O BOX contém grafemas e uma tabulação final. O Tesseract local usa PSM 6 e lstm.train, embaralha os recortes e produz um LSTMF por lote. O inspetor verifica quantidades e transcrições incluindo duplicatas antes de publicar list.train. As coordenadas no JSON usam a origem superior esquerda do TIFF. A ordem no JSON é a da entrada.

## Processamento paralelo e progresso

```bash
./make_train_v3.sh -j 8 -o work/migne-v3 --traineddata migne512.traineddata
```

Cada processo cuida de um chunk por vez, desde a renderização até a validação. Durante a conversão o processo espera pelo executável do Tesseract. OpenCV, compressão TIFF, BLAS e OpenMP ficam limitados a uma thread de cálculo. O sistema operacional escolhe em qual CPU executar cada processo.

O padrão é até quatro processos, limitado às CPUs disponíveis e ao número de chunks. Use `-j 1` para execução serial. Com um único chunk, aumentar `-j` não reduz o tempo de geração. Para experimentar com quatro processos em uma amostra, use `--limit 800 -c 200 -j 4`. O consumo de memória e de espaço temporário cresce com a quantidade de chunks simultâneos.

O terminal mostra PID, etapa e progresso a cada 500 linhas por chunk. A cada LSTMF validado, atualiza o percentual global, a vazão e a previsão de tempo restante. A previsão é aproximada e conta apenas o trabalho concluído desde o início da geração. Os logs do Tesseract ficam em `synth_*.log`. A lista final segue a ordem dos chunks, independentemente da ordem de conclusão. Se um processo falhar, os arquivos já validados permanecem no diretório e a execução termina sem publicar `list.train`.

## Categorias por LSTMF

[Ver as quatro categorias com o mesmo texto e fonte](v3-noise/categories.png)

| Categoria no manifesto | Opção | Padrão em mixed | Linhas em 5.000 |
|---|---|---:|---:|
| clean | --clean-prob | 10% | 500 |
| light | --light-prob | 20% | 1.000 |
| realistic | restante | 55% | 2.750 |
| stacked | --stack-prob | 15% | 750 |

Cada lote recebe cotas inteiras pelo método dos maiores restos, inclusive o último lote parcial. A semente embaralha as categorias. O JSON registra `category` por linha e `config.json` guarda as frações efetivas em `shares`. Esses valores são experimentais.

As linhas limpas mantêm o desenho original da fonte, espaçamento natural, antialiasing e fundo branco. As leves têm desfoque suave, fundo claro irregular e granulação discreta. Ambas usam cinza de 8 bits e ficam fora dos perfis de captura e das sobreposições extras. O parâmetro `--profiles` seleciona as famílias para as linhas realistas e combinadas.

Use `--clean-prob 1` para gerar somente linhas limpas. As frações explícitas têm prioridade e devem somar no máximo 1. Quando necessário, as frações implícitas são reduzidas proporcionalmente. Ao fixar uma variante com `--noise` diferente de `mixed`, as três frações opcionais começam em zero.

Se a distorção vertical eliminar a tinta ou invadir a margem de segurança, a captura usa a cobertura original e mantém o efeito sorteado. Nos perfis binary e fax com o modelo de Baird, o filtro remove pontos de ruído distantes dos glifos, inclusive na variante classic.

## Perfis

- binary simula a captura em dois níveis a 600 dpi, com desfoque, desgaste, pressão e sensibilidade variáveis. A redução por área preserva cinzas. Não há substituição de glifos JBIG2, que poderia alterar acentos e invalidar o rótulo.
- fax aproxima a baixa resolução de CCITT. gray simula desfoque e reamostragem em escala de cinza.
- PO002, PO009 e PO023 usam os perfis de `pdfocr.ocr.noise` e mantêm RGB. Para comparar, repita a mesma semente e texto em outro diretório com `--profiles PO002 PO009 PO023 --po-mode adaptive`. O cinza adaptativo estima o fundo por fechamento morfológico e suavização e ajusta o contraste continuamente.
- A mistura experimental atribui peso 13 a binary e 1 a cada outro perfil. Repita nomes em `--profiles` para alterar os pesos. O inventário page_class.csv tem 265.778 registros jbig2 em 289.515 registros. Esse inventário, a amostra de linhas e a mistura de treino têm distribuições diferentes.

## Variação por linha e sobreposição de defeitos

[Comparação com os scans](v3-noise/native/originals.png) · [Ruídos combinados](v3-noise/native/stacked.png) · [Métricas dos exemplos](v3-noise/native/metrics.csv) · [Erros em outras 135 linhas](v3-noise/native/errors.csv)

A opção padrão `--noise mixed` sorteia uma variante compatível com a família de captura. Cada ocorrência na lista tem o mesmo peso.

| Perfil | Variantes |
|---|---|
| binary | classic (2×), worn (desgaste), rough (bordas irregulares), pressed (pressão alta) |
| fax | classic, stepped (amostragem binária ampliada) |
| gray | classic, screen (trama), faded (tinta clara) |
| PO002, PO009, PO023 | classic, fine (2×, traço fino), showthrough (verso simulado) |

As linhas da categoria stacked recebem mais dois ou três defeitos distintos, sorteados entre poeira, risco, sombra, arrasto e manchas. Essa etapa aceita combinações improváveis. O manifesto registra a variante em `effect` e os acréscimos em `extra_noise`. O sorteio extra usa uma sequência independente. Com uma variante fixa, os acréscimos ficam desligados até informar `--stack-prob`. Use `--noise classic` para selecionar a variante clássica e `--profiles binary --noise worn --stack-prob 1` para forçar desgaste com combinações em todas as linhas.

Para repetir a comparação, o programa usa os módulos `sqlite3` e `xml2`, o banco `ocr.db` em modo de leitura, os PNGs e os XMLs sob `$PDFOCR_ROOT/teste`. Os IDs das 90 linhas dos seis volumes PG/PL foram fixados a partir da seleção original em `noise/lines.parquet`. As 45 linhas de PO são selecionadas nos XMLs. A geração de treino dispensa esses dados de referência.

```bash
./compare_v3.sh work/comparacao-nova --audit
./make_train_v3.sh --render-text "Ἀρχὴ τοῦ λόγου" --profiles binary \
  --noise worn --fonts "GFS Didot" -o work/exemplo-v3.png
```

As montagens mostram os primeiros 480 px da linha após redimensionamento proporcional para altura 48. As métricas usam a linha inteira. A coluna V3 anterior usa a variante `classic` do gerador nativo. A ajustada usa a mesma fonte, transcrição e semente com um efeito escolhido por volume. Nas 135 linhas de auditoria, o erro absoluto médio de espessura passou de 1,119 para 0,758 px e o de fração de tinta de 6,150 para 3,522 pontos percentuais. Os números medem a aproximação visual dessas variantes. A qualidade de reconhecimento exige avaliação separada em volumes inéditos.

## Medições do piloto anterior

Referência histórica da V3 Python com noise/lines.parquet e piloto com 360 linhas, semente 42. A espessura é a área da tinta dividida pelo comprimento do esqueleto. A estimativa a 48 px multiplica cada espessura por 48 e divide pela altura da linha antes de calcular a mediana. A razão de cinza conta pixels entre 40 e 215, excluídos os extremos, por pixel abaixo de 128.

| Mediana | JBIG2 real (7.250) | binary (261) |
|---|---:|---:|
| Altura em px | 41 | 43 |
| Espessura em px | 5,35 | 5,32 |
| Espessura estimada a 48 px | 6,11 | 5,92 |
| Fração de tinta | 0,230 | 0,253 |
| Razão de cinza | 0,283 | 0,255 |

Os perfis fax e gray ainda têm traços mais finos que as referências em pixels nativos (4,83 e 4,41 contra 5,96 e 5,38). Há só 50 e 75 linhas reais nesses grupos. A razão de cinza confunde papel escuro da PO com borda de tinta. Compare a PO separadamente. A V3 não reproduz o codec completo, a composição tipográfica da página ou intrusões de linhas vizinhas.

## Tamanho dos lotes na V2

Na execução registrada em work/migne-splits/chunks/metadata.json, a estratégia balanced produziu 868 lotes de 5.000 linhas e um de 4.300. Nas listas de Migne512 (782 arquivos de treino e 87 de avaliação), os cabeçalhos dos 869 LSTMF somam 4.344.111 amostras. São 691 arquivos com exatamente 5.000, outros 177 entre 4.992 e 5.003 e o último lote com 4.299. O inspetor confirmou os extremos e um arquivo de 5.000. A diferença líquida de 189 em relação à entrada não identifica quais textos mudaram.

Por padrão, a V3 grava 5.000 linhas válidas por LSTMF e deixa a sobra no último arquivo. Com 4.344.300 linhas válidas, são 868 arquivos de 5.000 e um de 4.300. A opção `-c` permite alterar o tamanho. O inspetor valida as transcrições após o recorte.

## Pontos críticos do treino local

- Em ccmain/linerec.cpp o recorte expande o BOX em 4 px por lado. A V3 compensa essa expansão. Os testes comparam os PNGs armazenados no LSTMF com as linhas antes da montagem.
- Migne e Migne512 usam altura 48 e um canal. lstm/input.cpp converte RGB para 8 bits nessa configuração. lstm/networkio.cpp estima preto e branco pelos percentis 25 dos mínimos e 75 dos máximos locais na linha horizontal central. Margens, manchas e desalinhamento vertical afetam a normalização. Evite binarizar a saída.
- lstm/lstmrecognizer.cpp recusa largura superior a 128 vezes a altura no treino. A V3 verifica essa proporção. A cobertura do alfabeto é uma triagem opcional. EncodeString, recoder e alinhamento CTC ainda podem falhar. Verifique os logs e o skip ratio. O arquivo avulso data/migne512/migne512.lstm-unicharset tem 1.371 entradas e difere das 1.008 do modelo em train512.sh. Prefira --traineddata.
- ccstruct/imagedata.cpp alterna documentos e usa índice modular. Um último lote curto pode se repetir com mais frequência. Em training/lstmtraining.cpp, --max_iterations negativo multiplica o número de arquivos, o que subestima uma época com várias linhas por arquivo.
- O checkpoint do prefixo de saída tem prioridade sobre --continue_from. Use um prefixo novo em experimentos. O perfect_sample_delay é serializado e o argumento é aplicado na inicialização da rede. Amostras perfeitas podem contar como iteração sem atualização de pesos.
- A comparação inicial em 120 linhas PO sintéticas com migne.traineddata obteve BCER de 0,350% em RGB e 0,275% em cinza adaptativo usando gravação direta experimental. Não demonstra ganho em páginas reais. Reserve volumes reais por coleção, sem sobreposição de textos entre treino e avaliação, e compare CER e erros de diacríticos com a V2 antes de ampliar a geração.
