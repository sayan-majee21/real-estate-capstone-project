# Simple FastAPI + Streamlit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a straightforward, easy-to-explain FastAPI backend (`backend.py`) and plain Streamlit frontend (`app.py`) integrating price prediction, analytics, and apartment recommendations.

**Architecture:** Put all data loading, ML prediction, analytics preparation, and recommendation endpoints in one readable `backend.py` file, and put the plain multi-view Streamlit UI in one readable `app.py` file that calls `backend.py` over HTTP.

**Tech Stack:** FastAPI, Uvicorn, Pydantic, Streamlit, Requests, scikit-learn, category_encoders, pandas, numpy, plotly, matplotlib, wordcloud, pytest.

**Spec:** `docs/superpowers/specs/2026-12-11-streamlit-app-design.md`

## Global Constraints

- **Simplicity:** Keep `backend.py` and `app.py` concise, flat, and easy to read top-to-bottom without extra wrapper packages.
- **Plain UI:** Standard Streamlit widgets only — zero emojis anywhere (`page_icon=None`), no gradient banners or decorative CSS, plain factual labels.
- **Cold-start safe:** If `.pkl` files or `data_viz1.csv` do not exist, `backend.py` builds them automatically from the tracked CSVs.
- **TDD:** Write failing tests first (`RED`), verify they fail, write minimal implementation (`GREEN`), verify all tests pass.

## Review Focus

1. Missing `.pkl` / `data_viz1.csv` on cold start — `load_all_data(base_dir)` must build artifacts cleanly from tracked CSVs.
2. Invalid predictor inputs (`built_up_area <= 0`, `bedRoom <= 0`) — Pydantic rejects with HTTP `422`.
3. Unknown sector in `/predict` — handled gracefully (`TargetEncoder` + `OrdinalEncoder(unknown_value=-1)`), sector stats return `None` / `0` instead of crashing.
4. Unknown property in `/recommend` — returns HTTP `404` with clear message; landmark search with 0 hits returns `[]`.
5. Backend offline when `app.py` opens — `app.py` displays a plain error message telling the user to start `uvicorn backend:app --reload`.

---

### Task 1: FastAPI Backend (`backend.py`) with TDD

**Files:**
- Create: `backend.py`
- Create: `tests/test_app.py`

**Interfaces (`backend.py`):**
- `load_all_data(base_dir: Path | str = ".") -> dict` (loads `pipeline`, `X`, `post_fs_df`, `viz_df`, `cleaned_v1_df`, `feature_text`, `apartments_df`, `location_df`, `cosine_sim1`, `cosine_sim2`, `cosine_sim3`)
- `create_app(base_dir: Path | str = ".") -> FastAPI` + module-level `app = create_app()`
- Endpoints:
  - `GET /health` -> `{"status": "ok"}`
  - `GET /options` -> `sectors`, `property_types`, `balconies`, `age_options`, `furnishing_options`, `luxury_options`, `floor_options`, `landmarks`, `apartments`, `summary`
  - `POST /predict` -> `predicted_cr`, `low_cr`, `high_cr`, `price_per_sqft`, `sector_median_cr`, `sector_listing_count`
  - `GET /analytics` (optional `?sector=overall`) -> `sector_summary`, `listings`, `feature_text`
  - `POST /recommend` -> `mode` (`"landmark"` or `"similar"`), returns `results` list

- [ ] **Step 1: Write failing backend tests in `tests/test_app.py`**
Write tests covering:
  - `GET /health` returns `200` and `{"status": "ok"}`
  - `GET /options` returns `104` sectors, `246` apartments, and landmarks
  - `POST /predict` returns positive `predicted_cr` with `low_cr <= predicted_cr <= high_cr`, and `422` when `built_up_area <= 0`
  - `GET /analytics` returns geo sector records, listings, and `feature_text` (plus empty/filtered sector handling)
  - `POST /recommend` works for both `"landmark"` mode and `"similar"` mode (excluding query apartment) and returns `404` for unknown apartment
  - Cold-start `load_all_data(tmp_path)` works when only `.csv` files exist (no `.pkl` or `data_viz1.csv`)

- [ ] **Step 2: Run pytest to verify RED**
Run: `pytest tests/test_app.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'backend'`)

- [ ] **Step 3: Implement `backend.py`**
Implement clean, straightforward functions in `backend.py` for:
  - `load_all_data(base_dir)`: loads `.pkl` / `data_viz1.csv` if present, otherwise builds from tracked CSVs; builds TF-IDF, BHK/price/area (`ast.literal_eval`), and landmark distance cosine similarity matrices from `appartments.csv` (`drop(22).reset_index(drop=True)`).
  - `create_app(base_dir)`: lifespan loads `app.state.data`, mounts the 5 endpoints with clear Pydantic request models.

- [ ] **Step 4: Run pytest to verify GREEN**
Run: `pytest tests/test_app.py -v`
Expected: PASS (all backend tests passing)

- [ ] **Step 5: Commit**
`git add backend.py tests/test_app.py && git commit -m "feat: add simple FastAPI backend and unit tests"`

---

### Task 2: Plain Streamlit Frontend (`app.py`) with TDD

**Files:**
- Create: `app.py`
- Modify: `tests/test_app.py`

**Interfaces (`app.py`):**
- Reads `API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")`
- Sidebar radio navigation: `["Overview", "Price Predictor", "Analytics", "Recommender"]`
- Views:
  - **Overview:** Plain project summary and dataset metrics from `GET /options`
  - **Price Predictor:** Plain 2-column form calling `POST /predict`, showing `Estimated Price (Cr)`, `Estimated Range`, `Price per Sq.Ft.`, and `Sector Median`
  - **Analytics:** Calls `GET /analytics`, renders Gurgaon sector geo map (`px.scatter_map`), sector-filtered `WordCloud` (with clean fallback if text is empty), `built_up_area` vs `price` scatter, and BHK price boxplot
  - **Recommender:** Two plain tabs/radio modes (`Search by Landmark` and `Similar Apartments`) calling `POST /recommend` and rendering results table with 99acres links

- [ ] **Step 1: Add failing UI & zero-emoji tests to `tests/test_app.py`**
Write tests checking:
  - `backend.py` and `app.py` contain zero emojis
  - `app.py` renders via `streamlit.testing.v1.AppTest` without uncaught exceptions when `requests` calls are wired to `TestClient(app)` (or live backend) and shows a friendly message when backend is unreachable

- [ ] **Step 2: Run pytest to verify RED**
Run: `pytest tests/test_app.py -v`
Expected: FAIL (`AssertionError` / missing `app.py`)

- [ ] **Step 3: Implement `app.py`**
Write clean, plain Streamlit UI in `app.py` using standard widgets, zero emojis, and clear error handling if `backend.py` is offline.

- [ ] **Step 4: Run pytest to verify GREEN**
Run: `pytest tests/test_app.py -v`
Expected: PASS (all backend + UI tests passing)

- [ ] **Step 5: Commit**
`git add app.py tests/test_app.py && git commit -m "feat: add plain Streamlit frontend connected to FastAPI"`

---

### Task 3: Dependencies, Docs & Live End-to-End Verification

**Files:**
- Modify: `requirements.txt`
- Modify: `README.md`
- Modify: `.gitignore`

- [ ] **Step 1: Update `requirements.txt`, `.gitignore`, and `README.md`**
Add `fastapi`, `uvicorn`, `streamlit`, `requests`, `pytest` to `requirements.txt`; add `.worktrees/`, `.superpowers/`, `.pytest_cache/` to `.gitignore`; document running `uvicorn backend:app --reload` + `streamlit run app.py` in `README.md`.

- [ ] **Step 2: Run full test suite (`pytest -v`) and live servers**
Start `uvicorn backend:app --port 8009` and `streamlit run app.py --server.headless true --server.port 8509` (with `API_URL=http://127.0.0.1:8009`), verify HTTP 200 on `GET /health`, `GET /options`, `POST /predict`, and `http://127.0.0.1:8509`, then stop test servers cleanly.

- [ ] **Step 3: Commit final changes**
`git add requirements.txt README.md .gitignore && git commit -m "docs: add FastAPI and Streamlit run instructions and dependencies"`
