# Comparative Performance of Machine Learning Algorithms for Land Cover Classification on a Heterogeneous Coastal Peri-Urban Landscape

Repository for the **UBC CPSC 540 (Machine Learning)** Fall 2026 final project: evaluating **Random Forest (RF)** and **Support Vector Machine (SVM)** on 10 m **Sentinel-2 Level-2A** imagery over Point Grey & the UBC Vancouver campus (`EPSG:32610`, 8 km × 8 km, September 16, 2026), with spatially independent 500 m block validation (50 m guard band), class-imbalance analysis, and GLCM texture / VIF ablations.

![Result Overview](Figures/FINAL_FIGURES/004_Main_Map.png "Sentinel-2 Land Cover Classification: RF vs. SVM (Point Grey / UBC)")

---

## Land Cover Classification Scheme

| Class ID | Land Cover Class | Train | Val | Test (Locked) | Total |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | Road | 140 | 30 | 30 | 200 |
| 2 | Built / Paved | 140 | 30 | 30 | 200 |
| 3 | Open Marine Water | 140 | 30 | 30 | 200 |
| 4 | Deciduous Forest | 140 | 30 | 30 | 200 |
| 5 | Coniferous Forest | 140 | 30 | 30 | 200 |
| 6 | Managed Turf / Cropland | 140 | 30 | 30 | 200 |
| 7 | Coastal Bluff / Sand / Sandy Shoreline | 140 | 30 | 30 | 200 |
| — | **Total (500 m blocks, 50 m guard band; min sep = 78.3 m)** | **980** | **210** | **210** | **1,400** |

---

## How to Run

All Python, geospatial, and machine learning dependencies (cross-platform for Windows and macOS) are listed in `Code/ubc_landcover_ml.yml`.

### 1. Create the Conda environment

Open **Anaconda Prompt** (Windows) or **Terminal** (macOS) and navigate to the `Code` folder containing `ubc_landcover_ml.yml`:

```bash
cd path/to/UBC-LC-ML/Code
```

Create the environment (the name `ubc-landcover-ml` is defined inside the `.yml`):

```bash
conda env create -f ubc_landcover_ml.yml
```

### 2. Activate the environment

Once installation finishes, activate it:

```bash
conda activate ubc-landcover-ml
```

### 3. Configure Google Earth Engine (GEE) credentials

A registered **Google Earth Engine** Cloud project is required to fetch Sentinel-2 Level-2A imagery via the Python API.

Create a `.env` file in the project root folder and add your GEE project ID:

```env
GEE_PROJECT_NAME="your-gee-project-id"
```

- **GEE_PROJECT_NAME**: Register and create a Cloud project at https://earthengine.google.com.
- On first run, `scripts/authenticate.py` will open a browser prompt to complete `ee.Authenticate()`.

> Never share your `.env` file or commit it to version control.

### 4. Launch the main workflow notebook

```bash
jupyter lab notebook/UBC_ml_main.ipynb
```

---

## Model Hyperparameter Search Space & Selected Settings

Both classifiers were tuned strictly by maximizing **validation Macro-F1** (`train = 980`, `val = 210`; locked spatial `test = 210` untouched during tuning).

| Model | Configs | Search Grid | Best (`Full + GLCM 11`) | Best (`Spectral + Indices 9`) | Best (`Spectral 7`) | Fixed Settings |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **RF** | 18 | `max_depth: [None, 12, 20]`; `min_samples_leaf: [1, 2, 4]`; `max_features: ['sqrt', 0.5]` | `max_depth=12, min_samples_leaf=2, max_features=0.5` | `max_depth=None, min_samples_leaf=2, max_features=0.5` | `max_depth=20, min_samples_leaf=1, max_features='sqrt'` | `n_estimators=300`, `criterion='gini'`, `bootstrap=True`, `random_state=42` |
| **SVM** | 16 | `C: [1.0, 10.0, 50.0, 100.0]`; `gamma: ['scale', 0.01, 0.05, 0.1]` | `C=100.0, gamma='scale'` | `C=100.0, gamma=0.1` | `C=100.0, gamma=0.1` | `StandardScaler` (train-fit), `kernel='rbf'`, `probability=True`, `random_state=42` |

*(For the automated `VIF < 10 (13)` baseline: **RF** selected `max_depth=None, min_samples_leaf=2, max_features=0.5`; **SVM** selected `C=100.0, gamma=0.01`.)*

---

## Credits

- Satellite imagery: **Copernicus Sentinel-2 MSI Level-2A** accessed via [Google Earth Engine](https://earthengine.google.com/) and [`geemap`](https://geemap.org/).
- Core geospatial and ML libraries: `scikit-learn`, `rasterio`, `geopandas`, `scikit-image`, `statsmodels`, and **QGIS**.
- Repository: https://github.com/Surv-Lukmon/UBC-LC-ML

## Copyright

&copy; 2026 Lukumon O. Lateef & Bolakale Abdulqudus Akanbi All rights reserved.