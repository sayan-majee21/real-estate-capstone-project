# Simple FastAPI + Streamlit App Design

**Date:** 2026-12-11
**Goal:** A clean, easy-to-explain FastAPI backend + plain Streamlit frontend integrating the Gurgaon real estate valuation model, analytics visualizations, and property recommender.

## Principles
- **Simple to explain:** Only two application files (`backend.py` and `app.py`) plus tests (`tests/test_app.py`) — no unnecessary wrapper layers or abstractions.
- **Plain website:** Standard Streamlit UI with neutral text, zero emojis, no custom gradient CSS, and no AI-template copy.
- **Hybrid data loading:** Uses `pipeline.pkl`, `df.pkl`, `data_viz1.csv`, `feature_text.pkl` when present locally, and falls back to building them from the CSVs if missing.

## Architecture
1. **`backend.py` (FastAPI):**
   - Startup lifespan loads artifacts + builds the 3 apartment similarity matrices (`cosine_sim1` facilities TF-IDF, `cosine_sim2` BHK/price/area specs, `cosine_sim3` landmark distances) from `appartments.csv`.
   - 5 REST endpoints:
     - `GET /health` — server health check
     - `GET /options` — dropdown choices (`sectors`, `landmarks`, `apartments`, etc.) and dataset counts
     - `POST /predict` — validates 12 property inputs, predicts price in Crores (`np.expm1`), returns low/high range, price/sqft, and sector median
     - `GET /analytics` — returns sector geo averages, listings for scatter/BHK charts, and amenity text
     - `POST /recommend` — runs either landmark-radius filtering or weighted similarity recommendation (`30*sim1 + 20*sim2 + 8*sim3`)
2. **`app.py` (Streamlit):**
   - Plain sidebar menu with 4 views (`Overview`, `Price Predictor`, `Analytics`, `Recommender`).
   - Calls `backend.py` over HTTP (`API_URL`, default `http://127.0.0.1:8000`) using `requests`.
   - Shows a clear prompt if the FastAPI server is not running.

## How to Run Locally
- Terminal 1 (Backend): `uvicorn backend:app --reload`
- Terminal 2 (Frontend): `streamlit run app.py`
