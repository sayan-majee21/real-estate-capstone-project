# Gurgaon Real Estate Analytics, Valuation & Recommender System

An end-to-end Machine Learning and Data Science capstone project that analyzes real estate property listings across Gurgaon, performs exploratory data analysis, cleans and engineers domain features, builds predictive valuation models, and powers a content-based property recommender system.

---

## 📌 Project Overview

The real estate market is opaque, dynamic, and non-linear. Property prices depend heavily on multidimensional factors such as location (sector), property type (flat vs. independent house), floor level, built-up vs. carpet area, age of possession, luxury amenities, and proximity to key commercial and transit hubs.

This project delivers a complete data science pipeline to solve these challenges:
1. **Data Preprocessing & Cleaning**: Standardizes raw listing data scraped from 99acres into clean, structured flat and house records, then merges and normalizes sector names.
2. **Exploratory Data Analysis (EDA)**: Discovers price trends, spatial patterns, and feature correlations via univariate, multivariate, and automated `ydata-profiling` reports.
3. **Outlier Treatment & Missing Value Imputation**: Applies IQR and domain-informed bounds (area-per-room ratio, price-per-sqft checks) alongside area-ratio reconstruction and hierarchical group-mode imputation (`sector` + `property_type`).
4. **Feature Engineering & Selection**: Derives domain indicators (Luxury Score, Area Ratios, Floor Categories, Binary Facility Clustering) and evaluates predictors using Correlation, Random Forest, Gradient Boosting, Permutation Importance, LASSO, RFE, Linear Regression, and SHAP without train/test leakage.
5. **Predictive Modeling**: Compares 13 regression architectures across Ordinal, One-Hot, PCA, and Target Encoding pipelines (`LinearRegression`, `Ridge`, `Lasso`, `SVR`, `DecisionTree`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `AdaBoost`, `MLP`, `XGBoost`, `LightGBM`, `CatBoost`) and tunes the final model with `GridSearchCV`.
6. **Recommender Engine**: Implements a weighted multi-criteria Content-Based Filtering recommender using cosine similarity over amenities (`TF-IDF`), apartment specifications/pricing, and landmark proximity distances.
7. **Geospatial & Statistical Insights**: Maps sector-level prices using `latlong.csv` and analyzes feature price impacts via Ridge regression and `statsmodels` OLS.

---

## 🗂️ Repository Structure

```text
├── appartments.csv                                        # Apartment listings with society details
├── flats.csv                                              # Raw scraped flat records
├── flats_cleaned.csv                                      # Cleaned flat data
├── houses.csv                                             # Raw scraped house records
├── house_cleaned.csv                                      # Cleaned house data
├── gurgaon_properties.csv                                 # Consolidated flat & house dataset
├── gurgaon_properties_cleaned_v1.csv                      # Level-1 cleaned properties dataset
├── gurgaon_properties_cleaned_v2.csv                      # Level-2 feature-engineered dataset
├── gurgaon_properties_outlier_treated.csv                 # Outlier-treated property data
├── gurgaon_properties_missing_value_imputation.csv        # Imputed dataset
├── gurgaon_properties_post_feature_selection.csv          # Feature-selected dataset (ordinal-encoded)
├── gurgaon_properties_post_feature_selection_v2.csv       # Feature-selected dataset (categorical labels)
├── latlong.csv                                            # Geographic coordinates of Gurgaon sectors
├── output_report.html                                     # Automated ydata-profiling EDA report
│
├── data-preprocessing-flats.ipynb                         # Step 1: Cleaning flat records
├── data-preprocessing-houses.ipynb                        # Step 2: Cleaning house records
├── merge-flats-and-house.ipynb                            # Step 3: Merging flats and houses
├── data-preprocessing-level-2.ipynb                       # Step 4: Sector & column standardization
├── feature-engineering.ipynb                              # Step 5: Area extraction & luxury scoring
├── eda-pandas-profiling.ipynb                             # Step 6: Profiling report generation
├── eda-univariate-analysis.ipynb                          # Step 7: Single-variable distributions
├── eda-multivariate-analysis.ipynb                        # Step 8: Multi-variable & correlation analysis
├── outlier-treatment.ipynb                                # Step 9: Outlier detection & treatment
├── missing-value-imputation.ipynb                         # Step 10: Ratio & mode-based imputation
├── data-visualization.ipynb                               # Step 11: Geospatial maps & word clouds
├── feature-selection.ipynb                                # Step 12: Multi-method & SHAP feature selection
├── feature-selection-and-feature-engineering.ipynb        # Exploratory correlation check
├── baseline model.ipynb                                   # Step 13: Baseline SVR regression pipeline
├── model-selection.ipynb                                  # Step 14: Model benchmarking, tuning & export
├── insights-module.ipynb                                  # Step 15: OLS & Ridge coefficient insights
├── recommender-system.ipynb                               # Step 16: Multi-criteria property recommender
│
├── backend.py                                             # FastAPI REST backend (prediction, analytics, recommender)
├── app.py                                                 # Plain multi-view Streamlit frontend
├── tests/test_app.py                                      # Pytest unit & UI integration tests
├── requirements.txt                                       # Python dependencies
├── .gitignore                                             # Git ignore rules
└── README.md                                              # Project documentation
```

---

## ⚙️ Step-by-Step Pipeline

### 1. Data Cleaning & Integration
- Consolidated separate datasets for high-rise flats and independent houses into a unified schema.
- Parsed price units (`Cr` vs `Lakhs`), calculated consistent price-per-square-foot metrics, converted area measurements, and normalized Gurgaon sector names deterministically.

### 2. Exploratory Data Analysis & Spatial Analytics
- Analyzed price distributions, identifying right skewness and log-normal behavior (`np.log1p`).
- Joined sector names with latitude and longitude coordinates (`latlong.csv`) to map property price density across Gurgaon.
- Generated `output_report.html` using `ydata-profiling` for automated variable inspection.

### 3. Outlier Handling & Missing Value Imputation
- Applied IQR and domain bounds to eliminate erroneous entries (unrealistic built-up areas and extreme price-per-sqft anomalies).
- Reconstructed missing `built_up_area` from median `super_built_up_area` and `carpet_area` ratios, and applied hierarchical group-mode imputation (`sector` + `property_type`) for missing `agePossession` values.

### 4. Feature Engineering & Selection
- **Luxury Score**: Quantified amenity levels via weighted scoring and K-Means clustering (`Low`, `Medium`, `High`).
- **Categorical Binning**: Standardized sector groupings, possession timelines, and floor categories (`Low Floor`, `Mid Floor`, `High Floor`).
- **Feature Importance**: Evaluated features on the training split using Correlation, Random Forest, Gradient Boosting, Permutation Importance, LASSO, RFE, Linear Regression coefficients, and SHAP values.

### 5. Price Prediction Modeling
- Established an `SVR` baseline (`baseline model.ipynb`).
- Benchmarked 13 regression models (`LinearRegression`, `Ridge`, `Lasso`, `SVR`, `DecisionTree`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `AdaBoost`, `MLP`, `XGBoost`, `LightGBM`, `CatBoost`) across Ordinal, One-Hot, PCA, and Target Encoding preprocessors.
- Assessed performance using Cross-Validation **R²**, held-out Test **MAE**, and Test **RMSE**, tuning the pipeline via `GridSearchCV` before exporting `pipeline.pkl` and `df.pkl`.

### 6. Property Recommender System
- Built a multi-criteria Content-Based Filtering recommender combining cosine similarity matrices across:
  - Amenity / facility `TF-IDF` vectors (`cosine_sim1`)
  - BHK area, price, and building type vectors (`cosine_sim2`)
  - Landmark proximity distance vectors (`cosine_sim3`)

### 7. Web Application Architecture (Backend Endpoints & Frontend Views)
The application uses a decoupled two-process setup (`backend.py` + `app.py`) over HTTP, precomputing similarity matrices and summary analytics once at startup with automatic CSV cold-start fallback when `.pkl` or `data_viz1.csv` artifacts are absent.

#### Backend Endpoints (`backend.py`)
- `GET /health` — Readiness probe verifying the ML pipeline and dataset loaded cleanly (`503` if unready, `200 {"status": "ok"}` once ready).
- `GET /options` — Returns sorted UI selector choices (`property_types`, `sectors`, `balconies`, `age_options`, `furnishing_options`, `luxury_options`, `floor_options`, `landmarks`, `apartments`) and dataset summary KPIs.
- `POST /predict` — Validates 12 property attributes with Pydantic and returns `predicted_cr`, 25th–75th percentile tree interval (`low_cr`–`high_cr`), `price_per_sqft`, `sector_median_cr`, and `sector_listing_count`.
- `GET /analytics?sector=overall` — Serves precomputed sector averages, property listings, standardized Ridge price drivers, and amenity word-cloud text filtered by `sector`.
- `POST /recommend` — Supports `"landmark"` radius filtering (`<= max_km`) and `"similar"` top-N apartment matching using weighted cosine similarities (`30 * cosine_sim1 + 20 * cosine_sim2 + 8 * cosine_sim3`).
- `GET /docs` — Interactive OpenAPI / Swagger documentation generated from typed request/response Pydantic models.

#### Frontend Views (`app.py`)
- **Overview** — Displays high-level dataset metrics (total properties, sectors, apartments, median price) and navigation summary.
- **Price Predictor** — Form collecting 12 property attributes to query `POST /predict` and render estimated price, typical range, rate/sq.ft., and sector median.
- **Analytics** — Renders the OpenStreetMap sector price map, built-up area vs. price scatter plot, 1–4 BHK price distribution box plot, sector-filtered amenities word cloud, and Ridge price drivers bar chart.
- **Recommender** — Toggles between **Search by Landmark** (radius search) and **Similar Apartments** (weighted similarity matches with clickable listing links).

#### Configuration & Security Checkpoints
- **`API_URL` Environment Variable:** Tells `app.py` where to reach the FastAPI server (defaults to `http://127.0.0.1:8000`). Validated at startup to allow only `http://` or `https://` URLs with no embedded credentials.
- **Loopback Binding & No Wildcard CORS:** `uvicorn backend:app --reload` binds to `127.0.0.1:8000` by default and `app.py` calls the API server-side (`requests`), avoiding wildcard CORS exposure. Add TLS, authentication, and rate limiting behind a reverse proxy before public deployment.
- **Pickle Trust Boundary:** `*.pkl` files (`pipeline.pkl`, `df.pkl`, `feature_text.pkl`) are gitignored local-only artifacts; never load untrusted `.pkl` files downloaded from external sources—delete them to cold-start safely from the tracked CSVs.
- **Input, Header & Link Sanitization:** Pydantic enforces bounded numerics and `max_length` string constraints, middleware restricts `X-Request-ID` to `[A-Za-z0-9._-]{1,64}` to block log/header injection, and recommender links are filtered with `safe_http_url` (`http`/`https` only).

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Jupyter Notebook or JupyterLab
- Git

### Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/sayan-majee21/real-estate-capstone-project.git
   cd real-estate-capstone-project
   ```

2. **Create and Activate a Virtual Environment**:
   ```bash
   # Windows (PowerShell)
   python -m venv venv
   .\venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Required Packages**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Web Application (FastAPI + Streamlit)**:
   Open two terminals in the project directory:
   ```bash
   # Terminal 1: Start FastAPI backend (Swagger docs at http://127.0.0.1:8000/docs)
   uvicorn backend:app --reload

   # Terminal 2: Start Streamlit frontend (opens at http://localhost:8501)
   # Optional: override backend URL if running on another host/port
   # Windows PowerShell: $env:API_URL="http://127.0.0.1:8000"
   # Linux / macOS:      export API_URL=http://127.0.0.1:8000
   streamlit run app.py
   ```
   *(If `pipeline.pkl`, `df.pkl`, `data_viz1.csv`, or `feature_text.pkl` are not present locally, `backend.py` automatically builds them from the tracked CSV files at startup.)*

5. **Run Automated Tests**:
   ```bash
   pytest tests/test_app.py -v
   ```

6. **Launch Jupyter (Optional, for Notebooks)**:
   ```bash
   jupyter notebook
   ```

---

## 📜 License
This project is licensed under the MIT License. Feel free to use and adapt this code for academic, research, and non-commercial projects.
