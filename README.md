# Code Submission Package

This repository is a reproducible submission package for the analysis code of the manuscript "Childhood Maltreatment and Online Self-Presentation in Adolescents: Cross-Sectional Study of TikTok Profile Images".

The code is released under the MIT License.

## Repository structure

| Directory/File | Description |
|---|---|
| `project/` | Root directory |
| `├── README.md` | Project overview and instructions |
| `├── LICENSE` | License information |
| `├── code/` | Main code directory |
| `│   ├── run` | Shell script that runs the full pipeline |
| `│   ├── analysis.ipynb` | Analysis notebook |
| `│   ├── make_synthetic_data.py` | Regenerates the demo data |
| `│   └── haarcascade_frontalface_default.xml` | OpenCV face detector used by the notebook |
| `├── data/` | Synthetic demo data |
| `│   ├── participants.csv` | Participant table: CTQ subscale and band scores, CM status, SMFQ score, age, gender |
| `│   ├── image_coding.csv` | Image-coding table: automated and corrected descriptions, subject-type corrections, face-visibility codes of both raters |
| `│   ├── images/` | One profile image per participant, named `<ID>.png` |
| `│   └── cache/` | Pre-computed vision-language-model captions and image embeddings |
| `├── environment/` | Software environment |
| `│   ├── requirements.txt` | Python dependencies of the notebook |
| `│   └── requirements-models.txt` | Additional dependencies for recomputing the cached model outputs |
| `└── results/` | Outputs, written by the pipeline |

## Contents

- `code/run`: runs the full pipeline (installs missing packages, executes the notebook and checks the outputs).
- `code/analysis.ipynb`: main notebook (pixel statistics, content coding, face-visibility coding, hypothesis tests H1 and H2 with multiplicity correction, exploratory analyses, inter-rater reliability and all figures and tables).
- `code/make_synthetic_data.py`: regenerates the files in `data/` (optional; see "Regenerating the demo data").
- `code/haarcascade_frontalface_default.xml`: OpenCV Haar cascade, distributed under the licence included in the file.
- `environment/requirements.txt`: Python package list for the notebook.
- `environment/requirements-models.txt`: packages needed only to recompute the cached captions and embeddings.
- `data/`: synthetic demo data for review.

## How to run

Both ways start from the repository root, inside a Python 3.11 or newer environment.

**Automated.** `bash code/run` runs the full pipeline end to end with no further input. Missing packages are installed into the active environment from `environment/requirements.txt`. All outputs are written to `results/`.

**Manual.** Install the packages with `pip install -r environment/requirements.txt`, then open `code/analysis.ipynb` in Jupyter and run it from top to bottom.

The number of permutations can be reduced for a quick test, e.g. `N_PERMUTATIONS=500 bash code/run` (default 20,000, as in the manuscript).

## Demo data

All bundled data are synthetic: a randomly generated cohort of 148 participants with profile images, produced by `code/make_synthetic_data.py` with a fixed random seed. As in the manuscript, two of them have no CTQ data and are excluded, leaving an analytic sample of 146. Each variable is drawn independently within its valid range; no real data were used. IDs are random strings and the images are drawn cartoons.

Running the pipeline on these data verifies that the code executes end to end with the same methodology as the manuscript (20,000-permutation tests, Benjamini-Hochberg correction, partial Spearman correlations, PERMANOVA and PERMDISP on image embeddings, bootstrap confidence intervals). The specific numbers and figures differ from the manuscript, because the data are not real.

## Regenerating the demo data

The files in `data/` are already included and ready to use. To regenerate them, run from the repository root:

```bash
python code/make_synthetic_data.py
```

This is not part of the default run; `code/run` uses the included files as they are and regenerates them only if they are missing.

## System requirements

### Tested software versions

- Python 3.11 on macOS (Apple silicon)

### Python

The notebook uses the packages listed in `environment/requirements.txt`:

- numpy
- scipy
- pandas
- statsmodels
- scikit-learn
- scikit-image
- opencv-contrib-python-headless
- matplotlib
- pillow
- jupyter / nbconvert / ipykernel

### Non-standard hardware

None. The pipeline runs on a standard desktop computer without a GPU.

The vision-language-model captions and the image embeddings are pre-computed and read from `data/cache/`, so no model is loaded during a normal run. Recomputing them requires `environment/requirements-models.txt` and deleting `data/cache/` and `results/cache/`. Embeddings run on CUDA, Apple MPS or CPU (selected automatically); captioning uses `mlx-vlm` and therefore requires Apple silicon.

## Installation guide

### Instructions

1. Clone or download this repository.
2. Keep the folder structure exactly as shown above.
3. Create and activate a Python 3.11 or newer environment (for example with conda or venv).
4. Install the packages in `environment/requirements.txt`, or let `code/run` install them.
5. Run the analysis from the repository root, either automated or manual (see "How to run").

### Data note

The real participant-level data are sensitive and confidential and are not included. The files in `data/` are synthetic stand-ins with the same structure needed to run the code.

### Typical install time

About 2-5 minutes on a standard desktop computer, depending on network speed and package caching.

## Expected output

Written to `results/` (created automatically):

- `notebook/`: the executed notebook and its HTML rendering, with all printed statistics
- `figures/`: Figures 2-5 and Figure S1 as PNG (600 dpi); the Figure 1 pictograms with the panel c edge map and pixel statistics in `fig1_pictograms/`
- `tables/`: Tables 1 and 2 and Tables S1-S13 as CSV (Tables S8 and S9 share one file), `values_quoted_in_text.csv`, `analytic_sample.csv` and `pixel_features.csv`
- `logs/`: Python and package versions, and the run log

## Expected run time for demo

About one minute on a standard desktop computer for the full demo (146 analysed synthetic participants, 20,000 permutations per test), after installation.
