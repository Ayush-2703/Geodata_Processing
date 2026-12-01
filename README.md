<div align="center">

![Geodata Processing Using AI](https://capsule-render.vercel.app/api?type=waving&color=0:022C22,100:059669&height=250&section=header&text=🛰️%20Geodata%20Processing%20Using%20AI&fontSize=52&fontColor=FDE68A&fontAlignY=36&animation=fadeIn&desc=Satellite%20imagery%20%7C%20Land-cover%20mapping%20%7C%20Water%20detection%20%7C%20Change%20analysis&descSize=16&descAlignY=58)

[![Python](https://img.shields.io/badge/Python-3.8%E2%80%933.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://github.com/Ayush-2703/Geodata_Processing/actions/workflows/ci.yml/badge.svg)](https://github.com/Ayush-2703/Geodata_Processing/actions/workflows/ci.yml)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-optional%20DL%20pipeline-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)
[![Data](https://img.shields.io/badge/Data-ResourceSat--2%20%7C%20ISRO-E53935?style=flat-square)](data/README_data.md)

<br />

**An end-to-end geospatial machine-learning project**<br />
From satellite-band GeoTIFFs to classified maps, change indicators, and reproducible reports.

<br />

[Quick start](#-quick-start) · [Data setup](#-data-and-inputs) · [Run the pipeline](#-run-the-pipeline) · [Outputs](#-outputs) · [Tests and CI](#-tests-and-continuous-integration)

</div>

---

## Overview

Geodata Processing Using Artificial Intelligence is a Python pipeline for working with multispectral satellite imagery and labeled spectral samples. It ingests raster and tabular data, preprocesses bands, trains classifiers, creates pixel-level predictions, performs change analysis, and writes maps and figures.

The repository offers two model runners. Both use the same ingestion, preprocessing, harmonization, change-detection, and visualization stages; they differ in the model stage.

| Runner | Model stage | Dependencies | Use it when |
|---|---|---|---|
| <code>run_pipeline.py</code> | Random Forest and MLP classifiers | scikit-learn | You want the lighter baseline workflow |
| <code>run_pipeline_dl.py</code> | CNN, recurrent, and Transformer model experiments | PyTorch in addition to the base requirements | You want to run the deep-learning workflow |

> **Data note:** the satellite GeoTIFF scenes are not included in the repository. The CSV sample datasets are included. Download the required rasters before running either end-to-end pipeline.

## What the pipeline does

1. **Ingests inputs** — four Haridwar ResourceSat-2 LISS-III bands, a reference water map, and two labeled CSV datasets.
2. **Preprocesses the image** — scales digital numbers to reflectance, smooths bands, builds QA masks, and computes spectral indices.
3. **Prepares training features** — checks class balance, splits train/test data, balances the training partition when needed, and scales features.
4. **Trains and evaluates models** — fits water and land-cover classifiers and predicts raster maps.
5. **Analyzes change** — computes index-based change indicators and writes a change raster and summary statistics.
6. **Creates outputs** — writes GeoTIFFs, a text report, logs, and (unless disabled) visualization figures.

~~~mermaid
flowchart LR
    A[Satellite GeoTIFF bands] --> B[Ingestion and preprocessing]
    C[Reference water map] --> B
    D[Water and land-cover CSVs] --> E[Train/test preparation]
    B --> F[Raster features]
    E --> G[Model training and evaluation]
    F --> G
    G --> H[Predicted maps]
    H --> I[Change analysis]
    B --> J[Figures and report]
    G --> J
    I --> J
~~~

## Quick start

### 1. Clone the repository

~~~bash
git clone https://github.com/Ayush-2703/Geodata_Processing.git
cd Geodata_Processing
~~~

### 2. Create an environment and install dependencies

**Windows PowerShell**

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

**Linux or macOS**

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

To use the deep-learning runner, install PyTorch for your platform after the base requirements:

~~~bash
python -m pip install torch
~~~

For CUDA-enabled installations, choose the matching command from the [official PyTorch install selector](https://pytorch.org/get-started/locally/).

### 3. Download the satellite rasters

Place these files directly in <code>data/</code>:

| File | Role |
|---|---|
| <code>haridwarBand2.tif</code> | Green band |
| <code>haridwarBand3.tif</code> | Red band |
| <code>haridwarBand4.tif</code> | Near-infrared band |
| <code>haridwarBand5.tif</code> | Shortwave-infrared band |
| <code>Water_Map.tif</code> | Reference water mask |

See [data/README_data.md](data/README_data.md) for dataset sources and download instructions. Keep the four imagery bands on the same grid, with matching dimensions, transform, and coordinate reference system.

### 4. Run a pipeline

~~~bash
# Baseline: Random Forest + MLP
python run_pipeline.py

# Deep-learning models (requires PyTorch)
python run_pipeline_dl.py
~~~

Both commands accept <code>--no-viz</code> to skip figure generation. Each runner writes outputs under <code>outputs/</code>.

## Data and inputs

### Included sample CSVs

The defaults point to the sample files in <code>data/sample/</code>:

| File | Required columns | Purpose |
|---|---|---|
| <code>water_train.csv</code> | <code>Band2</code>, <code>Band3</code>, <code>Band4</code>, <code>Band5</code>, <code>Water</code> | Binary water / non-water training samples |
| <code>vizag_sample_data.csv</code> | <code>Blue</code>, <code>Green</code>, <code>Red</code>, <code>NIR</code>, <code>SWIR-1</code>, <code>SWIR-2</code>, <code>Landcover</code> | Eight-class land-cover training samples |

The water loader accepts CSVs with or without a saved row index. Pass your own CSVs with the <code>--csv</code> option described below. Labels and band values should be numeric and follow the same class and scale conventions as the sample data.

### Raster requirements

The default runner expects all four configured Haridwar bands and <code>Water_Map.tif</code> in <code>data/</code>. A custom band path can replace a configured band by using its key (<code>B2_Green</code>, <code>B3_Red</code>, <code>B4_NIR</code>, or <code>B5_SWIR</code>) with <code>--tif</code>; the defaults are otherwise still loaded. Supply single-band GeoTIFFs with consistent dimensions and georeferencing. Reference mask alignment should also match the scene grid.

## Run the pipeline

### Command-line options

| Option | Description |
|---|---|
| <code>--tif NAME=PATH ...</code> | Add or replace raster bands. Keys for the standard bands are <code>B2_Green</code>, <code>B3_Red</code>, <code>B4_NIR</code>, and <code>B5_SWIR</code>. |
| <code>--csv water=PATH vizag=PATH</code> | Override either or both training CSV paths. |
| <code>--before-tif NAME=PATH ...</code> | Supply earlier-date bands for a real two-date change analysis. Provide the four standard band keys. |
| <code>--no-viz</code> | Skip the visualization stage. |
| <code>--help</code> | Show the runner's command-line help. |

**Use alternate CSVs:**

~~~bash
python run_pipeline.py --csv water="data/my_water.csv" vizag="data/my_landcover.csv"
~~~

**Replace configured imagery paths:**

~~~bash
python run_pipeline.py --tif B2_Green="/path/to/green.tif" B3_Red="/path/to/red.tif" B4_NIR="/path/to/nir.tif" B5_SWIR="/path/to/swir.tif"
~~~

**Run change analysis with earlier imagery:**

~~~bash
python run_pipeline.py --before-tif B2_Green="/path/to/date1_green.tif" B3_Red="/path/to/date1_red.tif" B4_NIR="/path/to/date1_nir.tif" B5_SWIR="/path/to/date1_swir.tif"
~~~

The current scene is treated as the later date. Without <code>--before-tif</code>, the change-detection module generates a **synthetic baseline** for demonstration. Results from that mode are illustrative and should not be interpreted as measured historical change. For real change analysis, provide a co-registered earlier scene.

## Outputs

Pipeline products are written to <code>outputs/</code> (the directory is generated at runtime and is not tracked by Git).

| Output | Description |
|---|---|
| <code>preprocessed_stack.tif</code> | Preprocessed bands and spectral-index layers |
| <code>qa_confidence.tif</code> | Per-pixel QA confidence raster |
| <code>water_map_predicted.tif</code> | Predicted water-class map |
| <code>landcover_map.tif</code> | Predicted land-cover map |
| <code>change_detection_map.tif</code> | Categorical change map |
| <code>model_water_rf.pkl</code>, <code>model_landcover_rf.pkl</code> | Saved baseline model files |
| <code>pipeline_report.txt</code> | Baseline run summary |
| <code>pipeline_dl_report.txt</code> | Deep-learning run summary |
| <code>pipeline.log</code>, <code>pipeline_dl.log</code> | Runner logs |
| <code>figures/</code> | Figures from the visualization stage |

The visualization module generates twelve figures covering the input scene, spectral indices, QA, predictions, change indicators, model diagnostics, class distribution, and summary dashboard. Use <code>--no-viz</code> if you only need the raster and report outputs.

## Spectral indices

| Index | Formula | Typical use |
|---|---|---|
| NDVI | <code>(NIR - Red) / (NIR + Red)</code> | Vegetation signal |
| NDWI | <code>(Green - NIR) / (Green + NIR)</code> | Water signal |
| MNDWI | <code>(Green - SWIR) / (Green + SWIR)</code> | Water / built-up separation |
| NDBI | <code>(SWIR - NIR) / (SWIR + NIR)</code> | Built-up signal |
| NBR | <code>(NIR - SWIR) / (NIR + SWIR)</code> | Burn and surface-change signal |

Values are clamped to the implementation's supported range when calculated. Index interpretation depends on sensor calibration, scene conditions, and input alignment.

## Tests and continuous integration

Install development tools and run the test suite locally:

~~~bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -v
~~~

GitHub Actions runs fatal-error lint checks and the test suite on Python 3.8 through 3.12 for pull requests into <code>main</code> and pushes to <code>main</code> or <code>develop</code>. The test suite uses synthetic rasters and fixtures; it does not download the large satellite scenes or perform a full end-to-end run.

## Repository layout

~~~text
.github/workflows/ci.yml   GitHub Actions CI workflow
src/                       Pipeline modules and central configuration
run_pipeline.py            Baseline runner (Random Forest + MLP)
run_pipeline_dl.py         Deep-learning runner
requirements.txt           Runtime dependencies
requirements-dev.txt       Lint and test dependencies
data/sample/               Included labeled CSV samples
data/README_data.md        External imagery download notes
tests/                     Unit and integration tests
docs/                      Architecture, module, and results notes
assets/                     Example figure images
outputs/                    Generated products (git-ignored)
~~~

## Project notes

- **Cross-region transfer:** the labeled land-cover samples and the Haridwar raster scene represent different locations. Validate model behavior on representative labels before using predictions for operational decisions.
- **Change analysis:** a real earlier scene should be co-registered with the later scene and use the same band mapping and preprocessing assumptions.
- **Reproducibility:** the training/test split and class-balancing sample generation use fixed random seeds. Model metrics can still vary with dependency versions and input data.
- **Interpretation:** outputs are analytical aids. Review the input data, QA layers, training labels, and confusion matrices before drawing geographic conclusions.

## Documentation

- [Data download and placement](data/README_data.md)
- [Architecture](docs/architecture.md)
- [Module reference](docs/modules.md)
- [Results notes](docs/results.md)
- [Model design rationale](MODEL_JUSTIFICATION.txt)
- [Changelog](CHANGELOG.md)

## Acknowledgements

- **IIRS / ISRO** — satellite imagery and geospatial learning resources.
- The open-source communities behind Python, scikit-learn, PyTorch, rasterio, NumPy, SciPy, pandas, and Matplotlib.

---

## 📜 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.  
You're free to use, fork, and build on this for personal and commercial projects.

---

## 👤 Author

<div align="center">

### Ayush Kumar Singh

*Entry-level engineer in AI, ML, DL, GenAI, LLM, NLP, Adversarial ML, Geospatial AI Systems*<br>
Building practical ML systems with careful evaluation and clear, reproducible engineering.

[![GitHub](https://img.shields.io/badge/GitHub-Ayush%20Kumar%20Singh-181717?style=for-the-badge&logo=github)](https://github.com/Ayush-2703)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Ayush%20Kumar%20Singh-0A66C2?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/ayushsingh2703)
[![Email](https://img.shields.io/badge/Email-Ayush%20Kumar%20Singh-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:ab49ayush@gmail.com)

</div>

---

<div align="center">

**If this repository helped you, please consider giving it a ⭐**  
*It takes 2 seconds and helps others discover it.*

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:022C22,100:059669&height=110&section=footer" alt="Geodata Processing footer" width="100%" />

</div>
