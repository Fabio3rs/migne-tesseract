# OSD para a Patrologia Orientalis

Treina um `osd.traineddata` com as escritas e os tipos da PO, a partir de texto sintético.
O OSD distribuído com o Tesseract não tem classes para siríaco, armênio, etíope, copta nem georgiano.

O treino LSTM do repositório não muda. O ruído de captura vem de `tools/train_v3/render.hpp`, usado sem alteração.

## Uso

```sh
make osd-check                               # fontes, módulos, repetição, treino smoke
make osd-train PROFILE=final SEED=42 JOBS=16  # só fontes; o osd-letters usa este modelo
make osd-letters                              # letras reais em build/real, cerca de 4 minutos
make osd-train PROFILE=real OUT=build/real-s42 SEED=42 JOBS=16
make osd-boxes PROFILE=real OUT=build/real-s42     # páginas sintéticas com as caixas desenhadas
make osd-evaluate PROFILE=real OUT=build/real-s42  # original e treinado, só em desenvolvimento
make osd-package PROFILE=real OUT=build/real-s42   # build/package/migne-osd.traineddata
```

O nome do arquivo precisa ser `osd.traineddata` dentro de um diretório próprio:

```sh
mkdir tessdata-migne && cp build/package/migne-osd.traineddata tessdata-migne/osd.traineddata
tesseract pagina.png - --tessdata-dir tessdata-migne -l osd --psm 0 -c min_characters_to_try=10
```

Nada aqui instala ou publica modelos.

## Dependências

`cxx_execute`, clang com módulos, OpenCV, Pango, fontconfig, ICU, `mftraining`, `cntraining`, `combine_tessdata`,
`fontTools` e o Tesseract compilado em `../tesseract/build` (o extrator usa classes internas do motor).
`fetch-fonts.sh` baixa fontes livres para `fonts/`, copia as do TeX Live e confere tudo em `fonts.sha256`.
Fontes do sistema também são usadas; a síntese para se alguma faltar ou for substituída.

## Como funciona

1. `cli/synth.cpp` compõe linhas com Pango, guarda qual letra gerou cada pixel, aplica desgaste e ruído e binariza.
   Cada componente conexo recebe como rótulo as letras que têm nele pelo menos metade da tinta. Por isso uma palavra
   árabe ligada vira uma classe só, como o OSD a verá na página.
2. `cli/classes.cpp` escolhe as classes mais frequentes por escrita e limita as amostras por fonte.
3. `native/features.cpp` extrai os atributos pelo mesmo caminho de `os_detect_blob`. O `box.train` normaliza pela linha,
   e o OSD normaliza cada componente pela própria altura; treinar com um e usar o outro desloca os atributos.
4. `train.sh` agrupa com `mftraining` e `cntraining` e monta o pacote. Exige que 98% das amostras sejam aceitas.

A mesma semente produz o mesmo arquivo, byte a byte.

## Configuração

`config/profiles.json` define os perfis: `smoke` (dois alfabetos), `clean`, `historical` (traço desgastado),
`degraded` (desgaste e ruído de captura do V3), `full` (o mesmo, com copta, georgiano, eslavônico e devanágari) e
`final`: as onze escritas com desgaste e sem o ruído do V3. O recomendado é o `real`: o `final` mais letras reais.

`config/scripts.json` define fontes, vocabulário e número máximo de classes por escrita. `wear` é a fração de linhas
desgastadas e `weight` engrossa fontes mais leves que o tipo impresso.

O que mais pesou no resultado, em ordem de descoberta:

- letras de 11 a 26 px e traços finos apagados, como nos scans da PO;
- tipos próximos dos impressos: boáirico (`cbcoptic`), armênio cursivo (`ArmTeX`), Serto, eslavônico (`Ponomar`);
- cirílico só eslavônico. O moderno tem letras idênticas às latinas e tirava acertos do latim;
- sem o ruído de captura do V3. Ele ajuda o LSTM, mas aqui custou de 5 a 7 pontos de acerto, comparando três sementes.

`corpus/cop.wordlist` e `corpus/chu.wordlist` vêm só dos volumes de desenvolvimento (PO002, PO009 e PO025).

## Letras reais

`pdfocr/tools/ocr/cli/ocr-letters.cpp` pede ao Tesseract a posição de cada símbolo e recorta a mancha de tinta
correspondente. As fontes são as linhas do `ocr.db`, as linhas classificadas em `.work/ocr-blocos` e páginas da PG e PL.
A escrita vem das letras do texto; `detected_lang` está errado na maioria das linhas gregas, hebraicas e árabes.

- Latim, grego, hebraico e a maior parte do árabe: o OCR e a transcrição da LLM concordam na letra.
- Siríaco, etíope, copta, eslavônico e parte do armênio: as transcrições antigas da PO erram muito. Elas só confirmam a
  escrita da página; a letra vem do OCR, com confiança mínima de 90 e forma parecida com as do mesmo rótulo.
- Da PO entram os seis volumes de desenvolvimento e as páginas georgianas do PO019, e nunca páginas do benchmark. O
  PO019 é volume de teste; o uso foi autorizado porque o georgiano não existe em outro lugar. O vocabulário
  `corpus/kat_po.wordlist` vem das mesmas páginas.
- `OSD_HOLDOUT="PO002 PO015"` deixa volumes fora do treino, para avaliar neles.

As letras são juntadas em páginas binárias no mesmo formato das sintéticas. Montar frases com elas não mudaria o treino,
porque o OSD vê cada mancha isolada.

Toda escrita precisa das suas letras reais: uma que só tenha fontes perde votos para as outras. Hebraico tem poucas
(PG e PL) e devanágari não tem nenhuma.

## Avaliação

O benchmark fica em `pdfocr/tools/ocr/cli/benchmark-osd.cpp` e o relatório em `pdfocr/benchmark-osd/REPORT.md`.
Os volumes de teste já foram usados três vezes. Quem ajustar o modelo com base neles precisa de outro conjunto de teste.
