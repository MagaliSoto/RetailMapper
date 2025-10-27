# RetailMapper

**Automated shelf layout → navigable data structure**

RetailMapper is an automated tool that translates the visual arrangement of a retail shelf into a navigable data structure. It assigns coordinates (row, column, subrow) to each detected product, helping to optimize inventory management, stock monitoring, and planogram validation.

---

## Table of Contents

- [About](#about)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Dependencies](#dependencies)
- [Project structure](#project-structure)
- [Examples](#examples)
- [Example JSON output](#example-json-output)
- [Contact](#contact)
- [License](#license)

---

## About

RetailMapper detects shelves and products in input images, assigns each product to a logical position (row / column / subrow) and produces both visual results and a machine-readable JSON output for downstream systems.

The system is designed to be lightweight to run locally and to be customizable via `config.py`.
It now integrates directly with Hugging Face Hub, allowing automatic model download when missing.

## Quick Start

**Requirements**

- Python 3.11
- A working camera or input images placed in the `input_images/` folder.

**Install dependencies**

```bash
pip install opencv-python ultralytics huggingface_hub
```

> Note: `ultralytics` typically depends on PyTorch. If `pip` does not automatically install a suitable `torch` build for your platform/GPU, install it manually (for example `pip install torch`) following the instructions at the PyTorch website.

**Run the pipeline**

```bash
python main.py
```

Outputs (JSON and annotated images) are written to the folder specified by `OUTPUT_FOLDER` in `config.py` (default: `output`).

If you want to change detection thresholds, model paths or input/output folders, edit `config.py` — the main entrypoint (`main.py`) reads the configuration from there.

Models are automatically downloaded from the Hugging Face repository:

[MagaliSoto/RetailMapper](https://huggingface.co/MagaliSoto/RetailMapper)

Here’s the updated **README** section in English, integrating the `api.py` module and its role clearly:

---

### **Run the pipeline**

```bash
python main.py
```

Outputs (JSON and annotated images) are written to the folder specified by `OUTPUT_FOLDER` in `config.py` (default: `output`).

If you want to change detection thresholds, model paths, or input/output folders, edit `config.py` — the main entry point (`main.py`) reads the configuration from there.

Models are automatically downloaded from the Hugging Face repository:

👉 [MagaliSoto/RetailMapper](https://huggingface.co/MagaliSoto/RetailMapper)

---

### **API usage**

In addition to the command-line pipeline (`main.py`), the project also provides a REST API (`api.py`) built with **FastAPI**.

This API exposes the same end-to-end pipeline — including shelf detection, product detection, and planogram comparison — via HTTP endpoints.

#### **Run the API server**

```bash
python api.py
```

The API will start at:

```
http://0.0.0.0:8001
```

#### **Endpoints**

* **`GET /`** → Returns a health message confirming the API is running.
* **`POST /process`** → Accepts a planogram file name and one or more uploaded images, then runs the full pipeline:

  * Loads or converts the planogram (`.xlsx` or `.json`).
  * Downloads and loads YOLO-based detection models for shelves and products.
  * Runs detection, assigns rows/columns/subrows, and compares with the planogram.
  * Saves JSON outputs and annotated images.
  * Returns a structured JSON response with detection results.

## Configuration

Main configuration values (defaults are shown):

```python
INPUT_FOLDER = "input_images"
OUTPUT_FOLDER = "output"
SHELF_MODEL_PATH = "models/shelf-model.pt"
PRODUCT_MODEL_PATH = "models/product-model.pt"
CONF_THRESHOLD = 0.4
COLOR_SHELF = (255, 0, 0)  # Red
COLOR_PRODUCT = (0, 255, 0)  # Green
DEBUG = False
```

- `INPUT_FOLDER` — place images to process here.
- `OUTPUT_FOLDER` — annotated images and JSON files will be saved here.
- `SHELF_MODEL_PATH` / `PRODUCT_MODEL_PATH` — paths to the detection models used by the detectors.
- `CONF_THRESHOLD` — confidence threshold for detections.
- `DEBUG` — enable extra logging / visualization if needed.

## Dependencies

The codebase directly depends on:

- `opencv-python` (image I/O and drawing)
- `ultralytics` (YOLO-based detectors)
- `huggingface_hub` (model download and authentication utilities)

Suggested install command:

```bash
pip install opencv-python ultralytics huggingface_hub
```

(If you plan to run on GPU, make sure you have a CUDA-compatible PyTorch build installed.)

## Project structure

```
├─ main.py                # Main pipeline entrypoint
├─ config.py              # Global configuration
├─ detectors/             # Shelf & product detection modules
├─ localization/          # Row/column/subrow assignment logic
├─ models/                # Local model weights (auto-downloaded)
├─ utils/
│   ├─ io_utils.py        # File I/O utilities
│   ├─ draw.py            # Visualization helpers
│   ├─ json_utils.py      # JSON output utilities
│   └─ hf_utils.py        # Hugging Face download helper
├─ input_images/          # Input images
├─ output/                # Output (created at runtime)
└─ Resultados/           # Example visual results
```

Key files:

- `main.py` — orchestrates the pipeline: load images, run detectors, assign row/column/subrow, save JSON and annotated images.
- `hf_utils.py` — safely downloads models from Hugging Face.
- `config.py` — central configuration used by `main.py`.
- `utils/json_utils.py` — helper that writes product lists to a JSON file.

## Tests

Unit and integration tests ensure the stability of the detection pipeline and API.
They cover the following areas:

* Shelf and product detection consistency
* JSON output structure validation
* Planogram loading and comparison
* API `/process` endpoint response integrity

To run all tests:

```bash
pytest tests/ -v
```

Or, to run a specific test module:

```bash
pytest tests/test_product_detection.py -v
```

Before running, ensure you have installed the development dependencies:

```bash
pip install -r requirements.txt
```

The test suite assumes:

* Default configuration values from `config.py`.
* Example images available in `input_images/` or mock test images within `tests/data/`.
* Network access (for model download via Hugging Face) unless cached locally.

## Examples

Visual example outputs are included in the repository under `Resultados/`.

Shelf detection example:

![shelf-lines example](Resultados/resultados_gondolas/linea_img3.jpeg)

Product detection example:

![product-detection example](Resultados/resultados_productos/deteccion_img3.jpeg)

Additional frames and RTSP example frames are available under `Resultados/resultados_rtsp_gondola/`.

## Example JSON output

The pipeline saves product placement as a JSON file per image. Each product entry contains the following fields:

- `id` — sequential unique identifier for the product in that image
- `label` — detected class/label (e.g., `product`)
- `row` — assigned shelf row (integer or `null` if not assigned)
- `col` — assigned column (integer or `null`)
- `subrow` — assigned subrow (integer or `null`)

Example:

```json
[
    {
        "id": 1,
        "label": "product",
        "row": 1,
        "col": 3,
        "subrow": 1
    },
    {
        "id": 2,
        "label": "product",
        "row": 1,
        "col": 3,
        "subrow": 2
    }
]
```

JSON files are written to `OUTPUT_FOLDER` with the same basename as the input image (e.g. `img1.json`).

## Contact

**Magali Soto** — sotomagali265@gmail.com

## License

No license specified — all rights reserved.

---