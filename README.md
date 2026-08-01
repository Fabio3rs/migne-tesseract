# migne

`migne` is a custom Tesseract LSTM training workspace for OCR of Migne-era patristic material. It builds on the `tesstrain` example workflow, but this repository is now tailored to the needs of the `BibliothecaPatristica` project rather than serving as a generic upstream mirror.

## Relationship to `tesstrain`

This repository started from the Tesseract `tesstrain` example project and still preserves that lineage in its structure, training targets, and local wrapper code under [`src/tesstrain`](./src/tesstrain). The difference is scope: upstream `tesstrain` is a general training toolkit, while this repository documents and adapts that toolkit for the `migne` model and the OCR requirements of the Migne Patrologia corpus.

If you are looking for generic or upstream-oriented `tesstrain` usage, keep [`src/README.md`](./src/README.md) as the reference for the bundled training package and use this top-level README as the project-specific guide.

## Scope

`migne` is intended as a bilingual Greek-Latin OCR model for Migne-era patristic printing, especially *Patrologia Latina* and *Patrologia Graeca* pages that mix both scripts, sometimes within the same line.

Its primary target is the typography and page texture of the Migne Patrologia corpus: Didot-like typefaces, nineteenth-century editorial conventions, mixed-script composition, and the scan degradation patterns typical of those volumes. It is not a general-purpose historical OCR model for arbitrary early modern or nineteenth-century prints.

## Project Context

`migne` is part of the broader `BibliothecaPatristica` effort:

- Project site: <https://fabio3rs.github.io/BibliothecaPatristica/>
- Related repository: <https://github.com/Fabio3rs/BibliothecaPatristica>

The larger goal is a reproducible OCR and text-processing workflow for patristic corpora, including *Patrologia Latina* and *Patrologia Graeca*.

Part of the engineering and documentation work around this repository has involved LLM-based agents as research and development assistants. That should be distinguished from both the historical source corpora and the separate VLM/LLM OCR pipeline referenced in the example notes.

## Why a Custom Model

Standard Tesseract models tend to degrade on Migne material because the corpus mixes several difficult conditions:

- nineteenth-century typography and page design
- degraded scans, bleed, and uneven thresholding
- historical punctuation and non-modern editorial conventions
- embedded Greek and mixed-script lines
- corpus-specific glyph distribution not well represented in generic training sets

The repository focuses on a specialized model and training process for those conditions rather than relying on stock OCR data.

## What This Repository Contains

The tracked repository currently provides:

- a customized [`Makefile`](./Makefile) for Tesseract training, unicharset generation, checkpointing, evaluation, and plotting
- `migne`-oriented helper scripts such as `make_train_v2.sh`, `generate_eval_train.py`, `chunk_manager.py`, and ground-truth conversion tools
- a Python wrapper under [`src/tesstrain`](./src/tesstrain) for synthetic data generation via the local `tesstrain` package
- technical notes in [`pipeline_bibliotheca_patristica.md`](./pipeline_bibliotheca_patristica.md) and [`docs/cli_training_guidelines.md`](./docs/cli_training_guidelines.md)

The default tracked network specification for from-scratch training is:

```text
[1,48,0,1 Ct3,3,16 Mp3,3 Lfys96 Lfx192 Lrx192 Lfx384 O1c###]
```

The repository also supports continuation and fine-tuning workflows through `START_MODEL`, depending on the training setup.

## Model Snapshot

For the current `migne.traineddata` artifact, `combine_tessdata` reports the following LSTM layout:

```text
[1,48,0,1 Ct3,3,16 Mp3,3 Lfys96 Lfx192 Lrx192 Lfx384 O1c1008]
```

That same inspection reports:

- `iteration=34798600`
- `sample_iteration=34827205`
- `recoding=1`
- `null_char=1006`
- `learning_rate=0.002`
- `momentum=0.5`
- `adam_beta=0.999`

This is an experimental model snapshot, not a stable release. It reflects one packaged `migne.traineddata` artifact at a specific point in training; future builds may differ.

## Current Training Workflow

The current workflow is split between synthetic data generation and Tesseract training:

1. Prepare or generate line-level ground truth in `data/migne-ground-truth` or a chunked variant.
2. Build file lists with `make lists MODEL_NAME=migne`.
3. Generate the proto model and unicharset with the Makefile targets.
4. Train checkpoints with `make training MODEL_NAME=migne`.
5. Package intermediate or final checkpoints with `make traineddata MODEL_NAME=migne`.
6. Evaluate and visualize progress with `make evaluation` and `make plot`.

For larger synthetic corpora, this repo includes [`make_train_v2.sh`](./make_train_v2.sh), which adds:

- chunked text splitting
- batch synthetic rendering
- font selection control
- exposure sweeps
- optional distortion
- resumable generation logs

## Who This Repo Is For

This repository is primarily for:

- developers and researchers working on OCR training for Migne-era patristic material
- contributors to the broader `BibliothecaPatristica` workflow
- technical users who want to inspect, reproduce, or adapt the `migne` training setup

If you only want to try the current model snapshot on a page image, start with the inference steps below.

## Quick Start

Prerequisites are the usual Tesseract training tools plus the Python dependencies used by this repo. A local check script is available:

```bash
./check_pipeline_requirements.sh
```

Typical Makefile-based training entrypoints:

```bash
make lists MODEL_NAME=migne
make training MODEL_NAME=migne
make traineddata MODEL_NAME=migne
make plot MODEL_NAME=migne
```

To inspect all available targets and variables:

```bash
make help
```

## If You Only Want to Test the Model

1. Copy `migne.traineddata` into a Tesseract `tessdata` directory, or point Tesseract to the correct parent directory with `--tessdata-dir`.
2. Run `tesseract input.png output -l migne`.
3. Try `--psm 6` for page or block OCR and `--psm 7` for isolated line crops.

## Install and Inference

Tesseract looks for `*.traineddata` files inside a `tessdata` directory. For a custom model such as `migne`, the simplest setup is to place `migne.traineddata` in your local Tesseract `tessdata` directory and call it with `-l migne`.

Linux:

```bash
cp migne.traineddata /usr/share/tesseract-ocr/5/tessdata/
tesseract input.png output -l migne --psm 6
```

If your installation uses a different location, either copy the file to that `tessdata` directory or point Tesseract to the parent directory with `--tessdata-dir`:

```bash
tesseract --tessdata-dir /usr/share/tesseract-ocr/5 input.png output -l migne --psm 6
```

Windows:

```powershell
copy .\migne.traineddata "C:\Program Files\Tesseract-OCR\tessdata\migne.traineddata"
tesseract input.png output -l migne --psm 6
```

If Tesseract is installed elsewhere, use the matching parent directory with `--tessdata-dir`:

```powershell
tesseract --tessdata-dir "C:\Program Files\Tesseract-OCR" input.png output -l migne --psm 6
```

For isolated line crops, `--psm 7` is often more appropriate than `--psm 6`.

For synthetic generation through the local Python wrapper or the chunked shell pipeline, see:

- [`docs/cli_training_guidelines.md`](./docs/cli_training_guidelines.md)
- [`make_train_v2.sh`](./make_train_v2.sh)
- [`docs/model_notes.md`](./docs/model_notes.md)

The [`example`](./example) directory contains a small side-by-side sample set. In that folder, files with `LLM` in the name were generated by a vision large language model rather than by the `migne` Tesseract model itself.

The OCR examples currently stored in this repository were generated with Tesseract's default page segmentation mode:

```bash
tesseract PG001-317.png PLG001-317-lat_grc-vanila -l lat+grc
tesseract PG001-317.png PLG001-317-migne -l migne
```

For a fuller comparison of the example outputs, training-data notes, and provenance links, see [`docs/model_notes.md`](./docs/model_notes.md).

## Data Provenance

This repository is a training workspace. It does not claim authorship of the external source corpora used to derive training text or OCR inputs.

Relevant external sources for the broader project include:

- `Patrologia Graeca (OCRized and analyzed texts)` on Zenodo:
  <https://zenodo.org/records/15780625?preview_file=PG.zip>
- Versioned DOI: `10.5281/zenodo.15780625`
- All-versions DOI: `10.5281/zenodo.15780624`
- Raw data / related repository: <https://github.com/calfa-co/Patrologia-Graeca>

That Zenodo dataset is described as part of the CGPG project led by Jean-Marie Auwers, with project contributors including Chahan Vidal-Gorene, Bastien Kindt, and Veronique Somers, and is published under `CC BY 4.0`.

`BibliothecaPatristica` provides the larger project context for how those external materials are incorporated into OCR, normalization, and downstream text workflows.

The current `migne` training approach is largely based on semi-synthetic material plus a smaller set of real line examples cropped from the original source material. Additional notes and related links are collected in [`docs/model_notes.md`](./docs/model_notes.md).

## Status and Limitations

The current tracked repository reflects an active research and engineering workspace, not a finalized public OCR release.

Current limitations:

- training paths in the repo support both from-scratch and continuation workflows
- the versioned `migne.traineddata` in this repository should be treated as an experimental snapshot
- Greek-aware assets and mixed-script handling exist in the codebase, but corpus handling is still specialized and incomplete
- local worktrees may accumulate large untracked artifacts such as checkpoints, rendered data, and experiments
- evaluation methodology and release-grade benchmark reporting are still better documented in project notes than in a stable public model card

## Documentation Map

- [`README.md`](./README.md): project overview, scope, installation, and basic inference
- [`docs/model_notes.md`](./docs/model_notes.md): qualitative example comparison, training-data notes, and provenance links
- [`docs/cli_training_guidelines.md`](./docs/cli_training_guidelines.md): wrapper-level generation notes and operational CLI details
- [`docs/unicode_character_context_analysis.md`](./docs/unicode_character_context_analysis.md): NFD character n-grams, conditional transition entropy, polytonic Greek stack coverage, and unicharset-label auditing
- [`pipeline_bibliotheca_patristica.md`](./pipeline_bibliotheca_patristica.md): broader technical pipeline context from the main project
- [`src/README.md`](./src/README.md): bundled upstream-style `tesstrain` usage reference

## Repository Notes

Important tracked files:

- [`Makefile`](./Makefile)
- [`train.sh`](./train.sh)
- [`make_train_v2.sh`](./make_train_v2.sh)
- [`pipeline_bibliotheca_patristica.md`](./pipeline_bibliotheca_patristica.md)
- [`docs/cli_training_guidelines.md`](./docs/cli_training_guidelines.md)
- [`docs/model_notes.md`](./docs/model_notes.md)

If you are looking for the generic `tesstrain` package entrypoints, they remain available under [`src/README.md`](./src/README.md) and [`src/tesstrain`](./src/tesstrain), but they are secondary here to the `migne` workflow documented in this repository.

## License

This repository's tracked code remains under the `Apache 2.0` license; see [`LICENSE`](./LICENSE).

External resources referenced by this README have their own licenses:

- the Zenodo `Patrologia Graeca` dataset is published under `CC BY 4.0`
- the related `BibliothecaPatristica` project has its own repository and license terms, which should be checked there directly

License terms for trained weights, derived datasets, or packaged releases should be documented with the specific artifact when those artifacts are published.
