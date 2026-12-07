# Shark Tooth Digitization Toolkit

Prof. Clapham's paleontology lab uses elliptic Fourier analysis to quantify and compare fossil shark tooth shapes. Preparing specimens for analysis requires locating images in published papers, cropping individual teeth, orienting and tracing them, and recording their associated metadata. These steps were previously performed manually.

I developed a semi-automated pipeline that extracts tooth images and metadata from PDFs and converts their outlines into elliptic Fourier descriptors (EFDs) in the `.nef` format used by the SHAPE morphometrics software. A central design requirement was to automate digitization while preserving human control over the lab's research data. Each specimen enters a local review queue, where a reviewer can approve, edit or reject it before it is added to the master spreadsheet. Uncertain taxonomic identifications are retained and flagged for review.

**Interactive demonstration:** [Fourier reconstruction of shark tooth outlines](https://alexandermprofumo-rgb.github.io/research-demos/shark-teeth/)

![Synthetic tooth outline and its elliptic Fourier fits at 3, 8 and 20 harmonics](docs/efd_synthetic.png)

The figure uses a synthetic tooth to demonstrate the pipeline's contour extraction and Kuhl–Giardina elliptic Fourier coefficients, with reconstructions at 3, 8 and 20 harmonics. No lab data are used. Regenerate the figure with `PYTHONPATH=src python docs/make_figure.py`.

Developed June–July 2026.

## Pipeline

```text
paper PDF
  -> pdf_ingestion       text layer or OCR; figure captions; candidate images
  -> metadata_extractor Gemini Flash-Lite identifies tooth captions;
                        Gemini Flash extracts metadata fields
  -> plate_cropper      OpenCV detects candidate regions; Gemini locates
                        the target label; the region is matched and refined
  -> image_processing   thresholding, contour extraction, principal-axis
                        orientation, crown-up and mirroring rules
  -> efd / nef_io       longest-radius-normalized EFDs in SHAPE .nef format
  -> review app         human approval, edits and PBDB occurrence candidates
  -> sheet_committer    approved rows only; IDs assigned at commit time
```

| Module | Function |
|---|---|
| `pdf_ingestion` | Extracts draft specimen records from PDFs, using pytesseract OCR for scanned papers. |
| `metadata_extractor` | Detects captions and extracts structured metadata. |
| `image_prescreen` | Ranks candidate figures by completeness, contrast and view. |
| `plate_cropper` | Isolates individual teeth from multi-specimen figures. |
| `image_processing` | Orients specimens and extracts outlines. |
| `efd`, `nef_io` | Computes SHAPE-compatible elliptic Fourier descriptors and writes `.nef` files. |
| `occurrence_matcher`, `enrich_pbdb` | Ranks Paleobiology Database occurrence candidates for human selection. |
| `queue_db`, `review_queue` | Maintains a SQLite review queue with an accompanying CSV file. |
| `review_app` | Provides a FastAPI review interface at `127.0.0.1:8001`. |
| `worker` | Ingests new PDFs from a monitored directory. |
| `vision_cache`, `gemini_client` | Manages Gemini API quotas, caching and resumption. |
| `sheet_committer` | Adds approved records to the master Google Sheet. |
| `file_handler` | Assigns sequential IDs, names `.bmp` files and uploads to Drive (naming convention not final). |
| `validate/` | Validation tools for source fingerprinting, corpus invariants, gold-standard comparisons, NEF parity and crop-to-outline fidelity. |

### Taxonomic review rules

Records whose `Species` field contains any of the following qualifiers are added to the review queue with `meta_excluded=True` and an associated reason rather than discarded:

- `cf.` / `aff.` / `ex gr.`: uncertain identification
- `sp.` / `indet.`: genus-only or indeterminate identification
- Leading `?` on the genus: uncertain genus
- `sensu`: taxonomic qualifier

Numeric fields (`PBDB_occurrence`, `Body_length`) are always marked `needs_review`.

## Running the toolkit

Python 3.11 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # or: pip install -r requirements.txt
cp .env.example .env               # then add GEMINI_API_KEY to .env
```

**Tests**

```bash
python -m pytest
```

Without the lab's data, tests requiring its sample images and SHAPE files are skipped and synthetic tests run instead (304 passed, 44 skipped). To run the full suite with authorized access to the lab data, set `SHARK_LAB_DATA` to the directory containing `34.bmp`, `49.bmp`, `135.bmp`, `nef_16.nef` and `nef_73.nef`.

**Ingestion and review**

```bash
python run_ingest.py path/to/paper.pdf   # add one paper to the review queue
make start                               # background worker + review app
```

Scanned PDFs also require Tesseract (`brew install tesseract`, then `pip install -e ".[ocr]"`). The `validate/` toolkit requires `pip install -e ".[validate]"` and the lab's ground-truth data.

## Materials not included

- Published paper PDFs, specimen crops and page images.
- Lab sample images, ground-truth data and SHAPE files.
- Review database and occurrence spreadsheet.

These materials belong to the lab or the papers' publishers. Validation results obtained using the lab's data are not reported here.

## AI use disclosure

Anthropic’s Claude was used to audit the code for errors and suggest corrections. Gemini models are also used within the pipeline, as described above.

An earlier draft of this README was written with Claude; the current text was written by me.

## License

Code: MIT (`LICENSE`). Documentation and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
