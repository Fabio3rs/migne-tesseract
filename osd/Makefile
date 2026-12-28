# OSD treinado para a Patrologia Orientalis. Ver README.md.
PROFILE ?= final
SEED ?= 42
JOBS ?= 16
OUT ?= build/$(PROFILE)
PDFOCR ?= ../../pdfocr
BENCH ?= .work/benchmark-osd
MIN_CHARS ?= 10

here := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
export OSD_ROOT := $(here)
model = $(OUT)/model/osd.traineddata
bench = cd $(PDFOCR) && tools/ocr/cli/benchmark-osd.cpp

# Letras reais para o perfil `real`. Só lê o ocr.db, os blocos e as páginas.
osd-letters:
	cd $(PDFOCR) && OSD_MODEL=$(here)/build/final/model tools/ocr/cli/ocr-letters.cpp $(here)/build/real $(JOBS)

.PHONY: osd-check osd-fonts osd-letters osd-train osd-boxes osd-evaluate osd-package

osd-fonts:
	./fetch-fonts.sh

osd-check: osd-fonts
	tests/modules.cpp
	tests/repeat.sh
	cd $(PDFOCR) && tools/ocr/tests/osd_benchmark.cpp
	cd $(PDFOCR) && tools/ocr/tests/letters.cpp

osd-train: osd-fonts
	./train.sh $(PROFILE) $(OUT) $(SEED) $(JOBS)

osd-boxes:
	cli/boxes.cpp $(OUT) build/boxes

# Só no conjunto de desenvolvimento. O teste já foi usado três vezes; não ajuste nada com ele.
osd-evaluate: $(model)
	mkdir -p build/evaluation
	$(bench) run $(BENCH)/dev.jsonl $(here)/build/evaluation/$(notdir $(OUT)).tsv $(JOBS) $(MIN_CHARS) 0 \
		original=$(BENCH)/models/original migne=$(abspath $(OUT))/model
	$(bench) score $(BENCH)/dev.jsonl $(BENCH)/annotations.tsv $(here)/build/evaluation/$(notdir $(OUT)).tsv

osd-package: $(model)
	./package.sh $(OUT) $(SEED) $(PROFILE)
