# Model Notes

This document collects supporting notes that are useful for the `migne` model but too detailed for the top-level README.

## Example Comparison

The [`example`](../example) directory includes a real source page plus three text outputs for side-by-side inspection:

- [`PG001-317.png`](../example/PG001-317.png): source page image
- [`PLG001-317-migne.txt`](../example/PLG001-317-migne.txt): output from the `migne` model
- [`PLG001-317-lat_grc-vanila.txt`](../example/PLG001-317-lat_grc-vanila.txt): baseline mixed Latin/Greek OCR output
- [`PG001-317-LLM.txt`](../example/PG001-317-LLM.txt): output produced by a vision large language model

In this sample, `migne` is the strongest option for OCR that stays close to the printed page. It preserves the bilingual page structure well, keeps much of the polytonic Greek and Latin readable, and introduces fewer layout-level distortions than the baseline OCR.

The `lat_grc-vanila` output is weaker as a literal transcription. It shows more visual confusions in both scripts, degrades more heavily in noisy regions, and introduces more character-level substitutions in headings, notes, and worn lines.

The `LLM` output is the strongest at high-level page understanding rather than strict diplomatic transcription. It segments the page into logical blocks and produces a cleaner, more usable structured result, but it also normalizes, expands, and editorializes parts of the content. That makes it useful for assisted review and downstream structuring, but less suitable as OCR ground truth.

The two OCR outputs committed in this repository were generated with Tesseract's default page segmentation mode:

```bash
tesseract PG001-317.png PLG001-317-lat_grc-vanila -l lat+grc
tesseract PG001-317.png PLG001-317-migne -l migne
```

The LLM/VLM OCR pipeline itself is not implemented in this repository. It belongs to the main `BibliothecaPatristica` project:

- <https://github.com/Fabio3rs/BibliothecaPatristica/tree/codex>

In short:

- use `migne` when fidelity to the printed page matters most
- use the VLM/LLM output when structure recovery and assisted interpretation matter most
- treat the baseline OCR as a useful reference point, but not the strongest result for this page

## Training Data Notes

The current `migne` training approach is largely based on semi-synthetic material:

- real historical text rendered again with modern fonts
- synthetic degradation and noise added during rendering
- a smaller set of real line examples cropped from the original source material

This makes the current packaged `migne.traineddata` best understood as an experimental snapshot rather than a final release model.

## External Provenance Links

Relevant external sources for the broader project include:

- `Patrologia Graeca (OCRized and analyzed texts)` on Zenodo:
  <https://zenodo.org/records/15780625?preview_file=PG.zip>
- Versioned DOI: `10.5281/zenodo.15780625`
- All-versions DOI: `10.5281/zenodo.15780624`
- Raw data / related repository: <https://github.com/calfa-co/Patrologia-Graeca>
- Related `BibliothecaPatristica` download context:
  <https://github.com/Fabio3rs/BibliothecaPatristica/tree/codex/download>
- Main `BibliothecaPatristica` project:
  <https://github.com/Fabio3rs/BibliothecaPatristica/tree/codex>

The Zenodo dataset is described as part of the CGPG project led by Jean-Marie Auwers, with project contributors including Chahan Vidal-Gorene, Bastien Kindt, and Veronique Somers, and is published under `CC BY 4.0`.
