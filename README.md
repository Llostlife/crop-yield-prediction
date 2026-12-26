# 🌾 Crop Yield Prediction Under Climate Change

A machine learning project that predicts **district-level wheat yield in Pakistan** from temperature, rainfall and soil moisture, with an interactive web dashboard for exploring "what if the climate changes?" scenarios.

![Dashboard overview](screenshots/dashboard-overview.png)

## Why this project?

Climate change is shifting temperature and rainfall patterns, and wheat is sensitive to both. Reliable yield estimates help farmers and decision-makers plan for food security. This project asks: **how well can climate conditions predict wheat yield, and what happens to yield if the climate shifts?**

## Key Results

Models were trained on seasons 1981-2015 and tested on 2016-2024, years they had never seen (a time-based split, like real forecasting).

| Model | R² | RMSE (t/ha) | MAE (t/ha) |
|---|---|---|---|
| **XGBoost** | **0.689** | **0.464** | **0.364** |
| Gradient Boosting | 0.668 | 0.480 | 0.378 |
| Random Forest | 0.660 | 0.486 | 0.383 |
| Linear Regression (baseline) | 0.520 | 0.577 | 0.470 |

- XGBoost explains about **69%** of the variation in yield.
- Its predictions are off by about 18% on average, with roughly **7 in 10 predictions within ±0.5 t/ha** of the real yield.
- Province and average season temperature are the most influential inputs, followed by the year (technology trend) and soil moisture.
- K-Means groups the districts into four climate zones (used for exploration; it does not predict yield).

![Model comparison, feature importance and actual vs predicted on the test years](screenshots/model-comparison.png)

*Left: R² of each model. Middle: which inputs XGBoost relies on most. Right: average actual vs predicted yield on the test years (the model under-predicts the newest high-yield years, see Limitations).*

## Final evaluation

The most accurate forecasting model on the 2016-2024 seasons is Linear Regression that also uses each district's average yield over its previous five training seasons (R² 0.792, MAE 0.293 t/ha). The XGBoost figures above are for models without district history, and XGBoost still powers the dashboard. The dashboard's climate scenarios are model responses, not forecasts.

## Dashboard

The dashboard lets you:
- Pick a province and move sliders for **temperature, rainfall, soil moisture and year**
- Apply one-click scenarios: **+1 °C, +2 °C, ±20% rainfall**
- See the predicted yield and how much it differs from normal climate
- Compare against the province's yield history, model performance and the most important features

The XGBoost model is exported as 300 small decision trees (`docs/data/model.json`, about 197 KB) and evaluated directly in JavaScript, so the dashboard needs no server.

![Scenario example: +2 °C in Punjab](screenshots/dashboard-scenario.png)

*Example: a +2 °C warmer season in Punjab lowers the predicted yield by about 0.07 t/ha (-2.4%) compared with normal climate.*

![Yield history with the predicted value highlighted](screenshots/predicted-vs-actual.png)

*Average yield per season for the selected province, with the current prediction shown as the amber dot.*

## Climate Zones

K-Means clustering (k = 4) groups the 107 districts into: cold wet highlands, cool wet foothills, moderate semi-arid areas, and hot dry plains. Average yield differs strongly between zones, and the hot dry plains (mostly irrigated canal land) have the highest yields.

## Data Sources

| Source | What it provides | Licence note |
|---|---|---|
| District-wise crop statistics (file "crops-district-fy" from [darbar.adaad.org](https://darbar.adaad.org/datasets/crops-district-fy/); official district data published in Pakistan by the Ministry of National Food Security and Research and the Pakistan Bureau of Statistics) | District-wise wheat area, production and yield by fiscal year | Free to use with attribution |
| [ERA5-Land](https://doi.org/10.24381/cds.68d2bb30) (Copernicus Climate Data Store) | Monthly temperature, rainfall and soil moisture, 1981-2025, ~9 km grid | Free to use with attribution (see Acknowledgements) |
| [GADM 4.1](https://gadm.org) | District boundaries, used to average climate grid cells per district | Academic and non-commercial use only; redistribution not allowed, so GADM files are not in this repository |

**How the data was built:** the climate grid cells inside each district were averaged for the wheat season (November to April), then merged with that district's yield for the matching fiscal year. Districts without a matching boundary were dropped, as were rows with zero yield or a tiny wheat area (under 500 hectares). The result is **3,591 district-season rows across 107 districts (1981-2024)**.

## Method

1. **Data quality and EDA:** missing values, duplicates, outliers, coverage gaps, representativeness, relationships with yield
2. **Cleaning:** consistency checks (production = yield × area), removal of unreliable tiny-area rows
3. **Preprocessing:** province one-hot encoding, time-based train/test split, scaling for Linear Regression
4. **Exploration:** K-Means climate zones, correlation analysis
5. **Modelling:** Linear Regression, Random Forest, Gradient Boosting, XGBoost
6. **Evaluation:** R², RMSE and MAE on the unseen test years
7. **Export:** final XGBoost model (retrained on all years) saved as JSON for the dashboard

## Limitations

- Tree-based models cannot predict beyond the range they have seen, so they **under-predict the newest high-yield years** (about 0.3 t/ha in 2022-2023).
- The source data has **no records for the 2004-05 to 2008-09 seasons**, so the history chart draws a straight line across that gap.
- Climate is only part of the story: irrigation, seed varieties and farming practices also drive yield, and they are not in the data.
- Feature importance and correlations show patterns in historical data, not proven cause and effect.
- 15 districts (mostly newer ones) were left out because no matching boundary or reliable data was available.

## Future Work

- Add irrigation, soil type and fertilizer data
- Update each district's recent average every year and test this on new seasons
- Use future climate projections to test long-term scenarios
- Extend to other crops

## Project Structure

```
crop-yield-prediction/
├── notebook/
│   ├── Data_Quality_and_EDA.ipynb        data quality audit and exploratory analysis
│   └── crop_yield_prediction.ipynb       cleaning, training, evaluation, export
├── scripts/
│   ├── build_dataset.py                  merges yield, climate and boundaries
│   ├── pipeline.py                       single-validation-block pipeline
│   └── final_evaluation.py               final models, tests and figures
├── results/                              metrics and figures
├── data/
│   ├── wheat_climate_merged.csv          merged table (output of build_dataset.py)
│   └── wheat_clean.csv                   cleaned table with climate zones
├── docs/                                 the dashboard (published with GitHub Pages)
│   ├── index.html
│   ├── style.css
│   ├── app.js
│   └── data/
│       ├── model.json
│       └── history.json
├── screenshots/                          images used in this README
├── requirements.txt
├── requirements-data-build.txt
└── README.md
```

## Getting Started

### 1. Prerequisites

- **Python 3.12 or newer** ([python.org](https://www.python.org/downloads/)). Check with `python --version`.
- **Git** ([git-scm.com](https://git-scm.com)). Check with `git --version`.
- Optional: **VS Code** with the Python and Jupyter extensions.

### 2. Clone the repository

```bash
git clone https://github.com/Llostlife/crop-yield-prediction.git
cd crop-yield-prediction
```

### 3. Create a virtual environment (recommended)

A virtual environment keeps this project's packages separate from the rest of your computer.

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### 4. Install the dependencies

```bash
pip install -r requirements.txt
```

This installs pandas, numpy, scikit-learn, XGBoost, matplotlib, seaborn, pyarrow and Jupyter.

### 5. Run the final evaluation

From the repository root:

```bash
python scripts/final_evaluation.py
```

It writes `results/final/final_metrics.json` and the report figures. The committed results were produced on Linux with Python 3.13; XGBoost figures can differ slightly on other systems. `python scripts/pipeline.py` runs the earlier single-validation-block pipeline.

### 6. Run the notebooks (optional)

```bash
cd notebook
jupyter notebook
```

Run them from inside the `notebook` folder:

1. `Data_Quality_and_EDA.ipynb` (data quality and exploration). It needs `data/crops_district_fy.parquet`: download it from [darbar.adaad.org](https://darbar.adaad.org/datasets/crops-district-fy/) and place it in `data/`.
2. `crop_yield_prediction.ipynb` (modelling). It writes the dashboard files to `docs/data/`.

### 7. Run the dashboard locally

```bash
cd docs
python -m http.server 8000
```

Then open http://localhost:8000 in your browser. (Double-clicking `index.html` will not work, because browsers block loading local JSON files.)


### Optional: rebuild the merged dataset from raw files

Only needed if you want to recreate `wheat_climate_merged.csv`:

```bash
pip install -r requirements-data-build.txt
```

Then place `wheat_districts.csv` (wheat rows from the yield file), the ERA5-Land file `data_stream-moda.nc` and the GADM level-3 shapefile (`gadm41_PAK_3.*`) in one folder next to `scripts/build_dataset.py`, and run:

```bash
python scripts/build_dataset.py
```

The ERA5-Land file is about 100 MB and the GADM files cannot be redistributed, so neither is stored in this repository.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: No module named ...` | The virtual environment is not active, or dependencies are missing. Activate it and run `pip install -r requirements.txt` again. |
| `FileNotFoundError` for a CSV or parquet file | Run scripts from the repository root and notebooks from the `notebook` folder. |
| The dashboard shows empty charts | Use `python -m http.server` (step 7) instead of opening the HTML file directly. |
| `xgboost` fails to install | Update pip first: `python -m pip install --upgrade pip`. |

## Tech Stack

Python, pandas, scikit-learn, XGBoost, xarray, GeoPandas, Matplotlib, Seaborn · HTML, CSS, JavaScript, Chart.js

## Acknowledgements

- Climate data: Muñoz-Sabater, J. (2019). *ERA5-Land monthly averaged data from 1950 to present.* Copernicus Climate Change Service (C3S) Climate Data Store. doi:10.24381/cds.68d2bb30. Described in Muñoz-Sabater et al. (2021), *Earth System Science Data*, 13, 4349-4383.
- District boundaries: [GADM](https://gadm.org), version 4.1.
- Crop statistics: Government of Pakistan, Ministry of National Food Security and Research, and the Pakistan Bureau of Statistics.

## Author

**Llostlife**