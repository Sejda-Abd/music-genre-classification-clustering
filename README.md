# Music Analysis with Supervised and Unsupervised Learning

## Description

This project investigates whether the acoustic characteristics of songs can
identify music genres, and whether groups of similar tracks can be discovered
without using genre labels.

- **Part 1 – Supervised learning:** classification of 15 genres with
  Logistic Regression, Decision Tree and Linear SVC.
- **Part 2 – Unsupervised learning:** PCA and K-Means clustering on all tracks,
  with post-hoc comparison against genre labels (ARI, NMI).

Central question: *Can acoustic features clearly separate music genres, or do
different genres show significant overlap in the feature space?*

## Deliverables

- [Report (PDF)](report.pdf) – academic report, source: [`report/report.md`](report/report.md)
- [Presentation (PDF)](presentation.pdf) – slide deck, source: [`presentation/slides.html`](presentation/slides.html)
- [Speaker notes](presentation_notes.md) – script and timings for the presentation

## Dataset

- **File used:** `data/spotify.csv` (modified version provided by the course)
- **Original source:** Spotify Tracks Dataset (Kaggle) –
  https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
- 114,000 tracks, 114 genres, 15 columns, semicolon-separated (`;`)

## Requirements

- Python 3.13 (tested with 3.13.1)
- pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Jupyter

Exact versions are listed in `requirements.txt`.

## Installation

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Dataset preparation

1. Place `spotify.csv` in the `data/` folder.
2. No manual editing is needed. The notebook automatically:
   - reads the file with `sep=";"`
   - converts decimal-comma values (e.g. `8,00E-05`) to numbers
   - converts `explicit` (VERDADEIRO/FALSO) to 1/0
   - removes exact duplicates and musically impossible values

## How to run

### Notebook

1. Activate the virtual environment.
2. Open `notebooks/music_analysis.ipynb` in VS Code or Jupyter.
3. Select the `.venv` kernel.
4. Run **Restart & Run All**. A full run takes about 2–3 minutes.

To execute it from the project root with Jupyter:

```bash
.venv\Scripts\jupyter.exe nbconvert --to notebook --execute --inplace notebooks/music_analysis.ipynb
```

### Rebuilding the report and slides

`report.pdf` and `presentation.pdf` are generated from their sources with headless
Google Chrome or Microsoft Edge. The report build also needs the `markdown` package,
listed in `report/requirements-build.txt` (kept separate from the analysis
requirements):

```bash
pip install -r report/requirements-build.txt
python report/build_report.py          # report/report.md      -> report.pdf
python presentation/build_slides.py    # presentation/slides.html -> presentation.pdf
```

### Python script

From the project root:

```bash
cd src
..\.venv\Scripts\python.exe music_analysis.py
```

Set `MPLBACKEND=Agg` before running the script if Matplotlib figure windows
should be disabled.

## Project structure

```
project/
├── README.md
├── requirements.txt
├── data/
│   └── spotify.csv
├── notebooks/
│   └── music_analysis.ipynb
├── src/
│   └── music_analysis.py
├── figures/        # all figures used in the report
├── results/        # result tables (CSV)
├── report/         # report source (Markdown) + build script
├── presentation/   # slide source (HTML)
├── report.pdf
├── presentation.pdf
└── presentation_notes.md
```

## Expected outputs

**Figures (`figures/`)**
- `01_boxplots_outliers.png` – outlier inspection
- `02_genre_distribution.png` – tracks per selected genre
- `03_confusion_matrix_*.png` – one per classifier
- `04_pca_tracks.png` – PCA representation
- `05_elbow_silhouette.png` – K-Means k selection
- `06_kmeans_clusters_pca.png` – clusters in PCA space
- `07_cluster_profiles_heatmap.png` – cluster profiles (k=9)
- `08_elbow_silhouette_acoustic_only.png` – k selection (extension)
- `09_cluster_profiles_acoustic_only.png` – cluster profiles (extension, k=7)
- `10_kmeans_acoustic_only_pca.png` – clusters in PCA space (extension)

**Tables (`results/`)**
- `supervised_metrics.csv`, `encoding_comparison.csv`, `class_weight_comparison.csv`
- `ambiguous_duplicates.csv`
- `kmeans_k_selection.csv`, `kmeans_k_selection_acoustic_only.csv`
- `cluster_profiles_k9.csv`, `cluster_profiles_acoustic_k7.csv`
- `genre_by_cluster_k9.csv`, `ari_nmi_comparison.csv`
- `pca_loadings.csv`

## Reproducibility

- `random_state=42` is used for every method that supports a seed
  (train/test split, classifiers, PCA, K-Means, silhouette sampling).
- The silhouette score is computed on a random sample of 10,000 tracks
  (`sample_size=10_000`, seed 42) for speed.

## Authors

- Sejida Ben Abdellatif (IADE – Universidade Europeia)

Course: Aprendizagem Automática Aplicada (Applied Machine Learning), Master's in Creative Computing and AI
# music-genre-classification-clustering
