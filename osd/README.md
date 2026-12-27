# OSD para a Patrologia Orientalis

Treina um `osd.traineddata` com as escritas e os tipos da PO, a partir de texto sintético.
O OSD distribuído com o Tesseract não tem classes para siríaco, armênio, etíope, copta nem georgiano.

O treino LSTM do repositório não muda. O ruído de captura vem de `tools/train_v3/render.hpp`, usado sem alteração.

## Uso

```sh
make osd-check                               # fontes, módulos, repetição, treino smoke
make osd-train PROFILE=final SEED=42 JOBS=16  # build/final/model/osd.traineddata
make osd-boxes PROFILE=final                  # páginas sintéticas com as caixas desenhadas
make osd-evaluate PROFILE=final               # original e treinado, só em desenvolvimento
make osd-package PROFILE=final                # build/package/migne-osd.traineddata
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
`final`, o recomendado: as onze escritas com desgaste e sem o ruído do V3.

`config/scripts.json` define fontes, vocabulário e número máximo de classes por escrita. `wear` é a fração de linhas
desgastadas e `weight` engrossa fontes mais leves que o tipo impresso.

O que mais pesou no resultado, em ordem de descoberta:

- letras de 11 a 26 px e traços finos apagados, como nos scans da PO;
- tipos próximos dos impressos: boáirico (`cbcoptic`), armênio cursivo (`ArmTeX`), Serto, eslavônico (`Ponomar`);
- cirílico só eslavônico. O moderno tem letras idênticas às latinas e tirava acertos do latim;
- sem o ruído de captura do V3. Ele ajuda o LSTM, mas aqui custou de 5 a 7 pontos de acerto, comparando três sementes.

`corpus/cop.wordlist` e `corpus/chu.wordlist` vêm só dos volumes de desenvolvimento (PO002, PO009 e PO025).

## Avaliação

O benchmark fica em `pdfocr/tools/ocr/cli/benchmark-osd.cpp` e o relatório em `pdfocr/benchmark-osd/REPORT.md`.
Os volumes de teste já foram usados duas vezes. Quem ajustar o modelo com base neles precisa de outro conjunto de teste.
