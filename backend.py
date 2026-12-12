import ast
import logging
import pickle
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import category_encoders as ce
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, StringConstraints, model_validator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

FEATURE_COLUMNS = [
    "property_type",
    "sector",
    "bedRoom",
    "bathroom",
    "balcony",
    "agePossession",
    "built_up_area",
    "servant room",
    "store room",
    "furnishing_type",
    "luxury_category",
    "floor_category",
]

FURNISHING_MAP = {0.0: "unfurnished", 1.0: "semifurnished", 2.0: "furnished"}

logger = logging.getLogger("gurgaon_api")
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class PredictRequest(BaseModel):
    property_type: Literal["flat", "house"]
    sector: NonEmptyStr
    bedRoom: float = Field(..., gt=0, le=20)
    bathroom: float = Field(..., gt=0, le=20)
    balcony: NonEmptyStr
    agePossession: NonEmptyStr
    built_up_area: float = Field(..., gt=0, le=50000)
    servant_room: float = Field(0.0, ge=0, le=5)
    store_room: float = Field(0.0, ge=0, le=5)
    furnishing_type: NonEmptyStr
    luxury_category: NonEmptyStr
    floor_category: NonEmptyStr


class RecommendRequest(BaseModel):
    mode: Literal["landmark", "similar"]
    landmark: str | None = Field(None, max_length=150)
    max_km: float = Field(5.0, ge=0.0, le=100.0)
    property_name: str | None = Field(None, max_length=150)
    top_n: int = Field(5, ge=1, le=25)

    @model_validator(mode="after")
    def validate_mode_inputs(self) -> "RecommendRequest":
        if self.landmark is not None:
            self.landmark = self.landmark.strip()
        if self.property_name is not None:
            self.property_name = self.property_name.strip()
        if self.mode == "landmark" and not self.landmark:
            raise ValueError("landmark is required when mode is 'landmark'")
        if self.mode == "similar" and not self.property_name:
            raise ValueError("property_name is required when mode is 'similar'")
        return self


class HealthResponse(BaseModel):
    status: Literal["ok"]


class SummaryStats(BaseModel):
    total_properties: int
    total_sectors: int
    total_apartments: int
    median_price_cr: float


class OptionsResponse(BaseModel):
    property_types: list[str]
    sectors: list[str]
    balconies: list[str]
    age_options: list[str]
    furnishing_options: list[str]
    luxury_options: list[str]
    floor_options: list[str]
    landmarks: list[str]
    apartments: list[str]
    summary: SummaryStats


class PredictResponse(BaseModel):
    predicted_cr: float
    low_cr: float
    high_cr: float
    price_per_sqft: float
    sector_median_cr: float | None
    sector_listing_count: int


class SectorSummaryItem(BaseModel):
    sector: str
    price: float | None
    price_per_sqft: float | None
    built_up_area: float | None
    latitude: float | None
    longitude: float | None
    listing_count: int


class ListingItem(BaseModel):
    property_type: str
    sector: str
    price: float
    price_per_sqft: float
    bedRoom: float
    built_up_area: float


class PriceDriverItem(BaseModel):
    feature: str
    coefficient: float
    abs_impact: float


class AnalyticsResponse(BaseModel):
    sector_summary: list[SectorSummaryItem]
    listings: list[ListingItem]
    feature_text: str
    price_drivers: list[PriceDriverItem]


class LandmarkResult(BaseModel):
    property_name: str
    distance_km: float
    property_subname: str
    link: str


class SimilarResult(BaseModel):
    property_name: str
    similarity_score: float
    property_subname: str
    link: str


class RecommendResponse(BaseModel):
    mode: Literal["landmark", "similar"]
    results: list[LandmarkResult | SimilarResult]


def _load_or_train_model(base: Path) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame]:
    post_fs_df = pd.read_csv(base / "gurgaon_properties_post_feature_selection_v2.csv")
    post_fs_df["furnishing_type"] = post_fs_df["furnishing_type"].map(FURNISHING_MAP)

    pipeline_path = base / "pipeline.pkl"
    df_path = base / "df.pkl"
    if pipeline_path.exists() and df_path.exists():
        # Trusted local build artifacts resolved under repo base_dir only (never user paths).
        with open(pipeline_path, "rb") as f:
            pipeline = pickle.load(f)
        with open(df_path, "rb") as f:
            X = pickle.load(f)
        if not hasattr(pipeline, "predict") or not isinstance(X, pd.DataFrame):
            raise TypeError("Invalid local pipeline or feature table pickle")
        return pipeline, X, post_fs_df

    X = post_fs_df[FEATURE_COLUMNS].copy()
    y_log = np.log1p(post_fs_df["price"])

    num_cols = ["bedRoom", "bathroom", "built_up_area", "servant room", "store room"]
    ord_cols = ["property_type", "balcony", "furnishing_type", "luxury_category", "floor_category"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat_ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ord_cols),
            ("cat_ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["agePossession"]),
            ("target_enc", ce.TargetEncoder(), ["sector"]),
        ],
        remainder="passthrough",
    )
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                max_features=0.5,
                max_samples=1.0,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])
    pipeline.fit(X, y_log)
    return pipeline, X, post_fs_df


def _load_analytics_sources(base: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    viz_path = base / "data_viz1.csv"
    if viz_path.exists():
        viz_df = pd.read_csv(viz_path)
    else:
        imp_df = pd.read_csv(base / "gurgaon_properties_missing_value_imputation.csv")
        latlong = pd.read_csv(base / "latlong.csv")
        latlong["latitude"] = latlong["coordinates"].str.split(",").str.get(0).str.split("°").str.get(0).astype(float)
        latlong["longitude"] = latlong["coordinates"].str.split(",").str.get(1).str.split("°").str.get(0).astype(float)
        viz_df = imp_df.merge(latlong, on="sector")

    cleaned_v1_df = pd.read_csv(base / "gurgaon_properties_cleaned_v1.csv")[["features", "sector"]]

    feat_path = base / "feature_text.pkl"
    if feat_path.exists():
        # Trusted local build artifact resolved under repo base_dir only.
        with open(feat_path, "rb") as f:
            feature_text = pickle.load(f)
        if not isinstance(feature_text, str):
            raise TypeError("Invalid local feature_text pickle")
    else:
        feature_text = _extract_feature_text(cleaned_v1_df, "overall")

    return viz_df, cleaned_v1_df, feature_text


def _extract_feature_text(cleaned_v1_df: pd.DataFrame, sector: str) -> str:
    subset = cleaned_v1_df if sector == "overall" else cleaned_v1_df[cleaned_v1_df["sector"] == sector]
    items: list[str] = []
    for raw in subset["features"].dropna():
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                items.extend(str(x) for x in parsed)
        except (ValueError, SyntaxError):
            continue
    return " ".join(items)


def _parse_price_details(detail_str: str) -> dict:
    try:
        details = ast.literal_eval(detail_str)
    except (ValueError, SyntaxError):
        return {}

    extracted: dict = {}
    for bhk, detail in details.items():
        extracted[f"building type_{bhk}"] = detail.get("building_type")
        area_parts = detail.get("area", "").split("-")
        try:
            low_val = float(area_parts[0].replace(",", "").replace(" sq.ft.", "").strip())
            high_val = (
                float(area_parts[1].replace(",", "").replace(" sq.ft.", "").strip())
                if len(area_parts) == 2
                else low_val
            )
            extracted[f"area low {bhk}"] = low_val
            extracted[f"area high {bhk}"] = high_val
        except (ValueError, IndexError):
            extracted[f"area low {bhk}"] = None
            extracted[f"area high {bhk}"] = None

        price_parts = detail.get("price-range", "").split("-")
        if len(price_parts) == 2:
            try:
                p_low = float(price_parts[0].replace("₹", "").replace(" Cr", "").replace(" L", "").strip())
                p_high = float(price_parts[1].replace("₹", "").replace(" Cr", "").replace(" L", "").strip())
                if "L" in price_parts[0]:
                    p_low /= 100.0
                if "L" in price_parts[1]:
                    p_high /= 100.0
                extracted[f"price low {bhk}"] = p_low
                extracted[f"price high {bhk}"] = p_high
            except ValueError:
                extracted[f"price low {bhk}"] = None
                extracted[f"price high {bhk}"] = None
    return extracted


def _distance_to_meters(distance_str: str) -> float | None:
    try:
        num = float(distance_str.split()[0])
    except (ValueError, IndexError, AttributeError):
        return None
    lower = distance_str.lower()
    if "km" in lower:
        return num * 1000.0
    if "meter" in lower:
        return num
    return None


def safe_http_url(raw: object) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return ""
    text = str(raw).strip()
    parsed = urlsplit(text)
    if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
        return text
    return ""


def _build_recommender_data(base: Path) -> dict:
    app_df = pd.read_csv(base / "appartments.csv").drop(22).reset_index(drop=True)

    # 1. Facilities similarity (TF-IDF)
    facilities_str = app_df["TopFacilities"].apply(lambda s: " ".join(re.findall(r"'(.*?)'", str(s))))
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    cosine_sim1 = cosine_similarity(tfidf.fit_transform(facilities_str))

    # 2. Apartment config / price / area similarity
    configs = ["1 BHK", "2 BHK", "3 BHK", "4 BHK", "5 BHK", "6 BHK", "1 RK", "Land"]
    spec_rows = []
    for _, row in app_df.iterrows():
        feats = _parse_price_details(row["PriceDetails"])
        new_row: dict = {}
        for cfg in configs:
            new_row[f"building type_{cfg}"] = feats.get(f"building type_{cfg}")
            new_row[f"area low {cfg}"] = feats.get(f"area low {cfg}")
            new_row[f"area high {cfg}"] = feats.get(f"area high {cfg}")
            new_row[f"price low {cfg}"] = feats.get(f"price low {cfg}")
            new_row[f"price high {cfg}"] = feats.get(f"price high {cfg}")
        spec_rows.append(new_row)

    spec_df = pd.DataFrame(spec_rows)
    if "building type_Land" in spec_df.columns:
        spec_df["building type_Land"] = spec_df["building type_Land"].replace({"": "Land"})
    cat_cols = spec_df.select_dtypes(include=["object"]).columns.tolist()
    ohe_df = pd.get_dummies(spec_df, columns=cat_cols, drop_first=True, dtype=float).fillna(0.0)
    cosine_sim2 = cosine_similarity(StandardScaler().fit_transform(ohe_df))

    # 3. Landmark proximity similarity
    loc_rows = {}
    for idx, row in app_df.iterrows():
        parsed = ast.literal_eval(row["LocationAdvantages"])
        loc_rows[idx] = {loc: _distance_to_meters(dist) for loc, dist in parsed.items()}
    location_df = pd.DataFrame.from_dict(loc_rows, orient="index")
    location_df.index = app_df["PropertyName"]
    location_df = location_df.dropna(axis=1, how="all").fillna(54000.0)
    cosine_sim3 = cosine_similarity(StandardScaler().fit_transform(location_df))
    sim_matrix = 30.0 * cosine_sim1 + 20.0 * cosine_sim2 + 8.0 * cosine_sim3
    apartment_records = [
        {
            "property_name": str(row["PropertyName"]),
            "property_subname": str(row["PropertySubName"]),
            "link": safe_http_url(row["Link"]),
        }
        for _, row in app_df.iterrows()
    ]
    apartments_by_name = {rec["property_name"]: rec for rec in apartment_records}
    property_to_idx = {rec["property_name"]: i for i, rec in enumerate(apartment_records)}

    return {
        "apartments_df": app_df,
        "apartment_records": apartment_records,
        "apartments_by_name": apartments_by_name,
        "property_to_idx": property_to_idx,
        "location_df": location_df,
        "cosine_sim1": cosine_sim1,
        "cosine_sim2": cosine_sim2,
        "cosine_sim3": cosine_sim3,
        "sim_matrix": sim_matrix,
    }


def _compute_price_drivers(post_fs_df: pd.DataFrame) -> list[dict]:
    df_ins = post_fs_df.drop(columns=["store room", "floor_category", "balcony"]).copy()
    df_ins["agePossession"] = df_ins["agePossession"].replace(
        {
            "Relatively New": "new",
            "Moderately Old": "old",
            "New Property": "new",
            "Old Property": "old",
            "Under Construction": "under construction",
        }
    )
    df_ins["property_type"] = df_ins["property_type"].map({"flat": 0, "house": 1})
    df_ins["luxury_category"] = df_ins["luxury_category"].map({"Low": 0, "Medium": 1, "High": 2})
    if not pd.api.types.is_numeric_dtype(df_ins["furnishing_type"]):
        df_ins["furnishing_type"] = df_ins["furnishing_type"].map(
            {"unfurnished": 0.0, "semifurnished": 1.0, "furnished": 2.0}
        )
    encoded = pd.get_dummies(df_ins, columns=["sector", "agePossession"], drop_first=True, dtype=float)

    X_ins = encoded.drop(columns=["price"])
    y_log = np.log1p(encoded["price"])
    X_scaled = StandardScaler().fit_transform(X_ins)
    ridge = Ridge(alpha=0.0001).fit(X_scaled, y_log)

    drivers = pd.DataFrame({"feature": X_ins.columns, "coefficient": ridge.coef_})
    drivers["abs_impact"] = drivers["coefficient"].abs()
    drivers = drivers.sort_values("abs_impact", ascending=False).head(15)
    return drivers.to_dict(orient="records")


def _df_to_json_records(df: pd.DataFrame) -> list[dict]:
    clean = df.replace([np.inf, -np.inf], np.nan)
    return clean.astype(object).where(pd.notna(clean), None).to_dict(orient="records")


def load_all_data(base_dir: Path | str = ".") -> dict:
    base = Path(base_dir)
    pipeline, X, post_fs_df = _load_or_train_model(base)
    viz_df, cleaned_v1_df, feature_text = _load_analytics_sources(base)
    rec_data = _build_recommender_data(base)
    price_drivers = _compute_price_drivers(post_fs_df)

    sector_summary_df = (
        viz_df.groupby("sector", as_index=False)
        .agg(
            price=("price", "mean"),
            price_per_sqft=("price_per_sqft", "mean"),
            built_up_area=("built_up_area", "mean"),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            listing_count=("price", "count"),
        )
        .round(4)
    )
    listings_df = viz_df[["property_type", "sector", "price", "price_per_sqft", "bedRoom", "built_up_area"]]

    return {
        "pipeline": pipeline,
        "X": X,
        "post_fs_df": post_fs_df,
        "viz_df": viz_df,
        "cleaned_v1_df": cleaned_v1_df,
        "feature_text": feature_text,
        "price_drivers": price_drivers,
        "sector_summary": _df_to_json_records(sector_summary_df),
        "listings": _df_to_json_records(listings_df),
        **rec_data,
    }


def create_app(base_dir: Path | str = ".") -> FastAPI:
    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_instance.state.data = load_all_data(base_dir)
        yield

    api_app = FastAPI(title="Gurgaon Real Estate API", version="1.0.0", lifespan=lifespan)

    @api_app.middleware("http")
    async def add_request_context(request: Request, call_next) -> Response:
        raw_id = request.headers.get("X-Request-ID", "").strip()
        request_id = raw_id if _REQUEST_ID_RE.fullmatch(raw_id) else uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000.0
        safe_path = request.url.path.replace("\r", "").replace("\n", "")
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
        logger.info(
            "method=%s path=%s status=%s duration_ms=%.2f request_id=%s",
            request.method,
            safe_path,
            response.status_code,
            duration_ms,
            request_id,
        )
        return response

    @api_app.get("/health", response_model=HealthResponse)
    def health():
        data = getattr(api_app.state, "data", None)
        if not data or "pipeline" not in data:
            raise HTTPException(status_code=503, detail="Service not ready")
        return {"status": "ok"}

    @api_app.get("/options", response_model=OptionsResponse)
    def options():
        data = api_app.state.data
        X: pd.DataFrame = data["X"]
        post_fs_df: pd.DataFrame = data["post_fs_df"]
        app_df: pd.DataFrame = data["apartments_df"]
        return {
            "property_types": sorted(X["property_type"].unique().tolist()),
            "sectors": sorted(X["sector"].unique().tolist()),
            "balconies": sorted(X["balcony"].unique().tolist()),
            "age_options": sorted(X["agePossession"].unique().tolist()),
            "furnishing_options": sorted(X["furnishing_type"].unique().tolist()),
            "luxury_options": sorted(X["luxury_category"].unique().tolist()),
            "floor_options": sorted(X["floor_category"].unique().tolist()),
            "landmarks": sorted(data["location_df"].columns.tolist()),
            "apartments": sorted(app_df["PropertyName"].tolist()),
            "summary": {
                "total_properties": int(len(post_fs_df)),
                "total_sectors": int(X["sector"].nunique()),
                "total_apartments": int(len(app_df)),
                "median_price_cr": round(float(post_fs_df["price"].median()), 2),
            },
        }

    @api_app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest):
        data = api_app.state.data
        pipeline: Pipeline = data["pipeline"]
        post_fs_df: pd.DataFrame = data["post_fs_df"]

        row = [[
            req.property_type,
            req.sector,
            req.bedRoom,
            req.bathroom,
            req.balcony,
            req.agePossession,
            req.built_up_area,
            req.servant_room,
            req.store_room,
            req.furnishing_type,
            req.luxury_category,
            req.floor_category,
        ]]
        input_df = pd.DataFrame(row, columns=FEATURE_COLUMNS)
        predicted_cr = float(np.expm1(pipeline.predict(input_df)[0]))

        X_trans = pipeline.named_steps["preprocessor"].transform(input_df)
        regressor = pipeline.named_steps["regressor"]
        tree_preds = [float(np.expm1(tree.predict(X_trans)[0])) for tree in regressor.estimators_]
        low_cr = min(predicted_cr, float(np.percentile(tree_preds, 25)))
        high_cr = max(predicted_cr, float(np.percentile(tree_preds, 75)))

        sector_rows = post_fs_df[post_fs_df["sector"] == req.sector]
        sector_median_cr = round(float(sector_rows["price"].median()), 2) if not sector_rows.empty else None

        return {
            "predicted_cr": round(predicted_cr, 2),
            "low_cr": round(low_cr, 2),
            "high_cr": round(high_cr, 2),
            "price_per_sqft": round(predicted_cr * 1e7 / req.built_up_area, 0),
            "sector_median_cr": sector_median_cr,
            "sector_listing_count": int(len(sector_rows)),
        }

    @api_app.get("/analytics", response_model=AnalyticsResponse)
    def analytics(sector: str = Query("overall", min_length=1, max_length=120)):
        data = api_app.state.data
        cleaned_v1_df: pd.DataFrame = data["cleaned_v1_df"]
        feature_text = data["feature_text"] if sector == "overall" else _extract_feature_text(cleaned_v1_df, sector)

        return {
            "sector_summary": data["sector_summary"],
            "listings": data["listings"],
            "feature_text": feature_text,
            "price_drivers": data["price_drivers"],
        }

    @api_app.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest):
        data = api_app.state.data
        location_df: pd.DataFrame = data["location_df"]
        apartments_by_name: dict[str, dict] = data["apartments_by_name"]

        if req.mode == "landmark":
            if req.landmark not in location_df.columns:
                raise HTTPException(status_code=404, detail=f"Landmark not found: {req.landmark}")
            max_meters = req.max_km * 1000.0
            nearby = (
                location_df[location_df[req.landmark] <= max_meters][req.landmark].sort_values()
                if req.max_km > 0
                else pd.Series(dtype=float)
            )
            results = []
            for prop_name, meters in nearby.items():
                meta = apartments_by_name[prop_name]
                results.append({
                    "property_name": prop_name,
                    "distance_km": round(float(meters) / 1000.0, 2),
                    "property_subname": meta["property_subname"],
                    "link": meta["link"],
                })
            return {"mode": "landmark", "results": results}

        property_to_idx: dict[str, int] = data["property_to_idx"]
        if req.property_name not in property_to_idx:
            raise HTTPException(status_code=404, detail=f"Property not found: {req.property_name}")

        sim_matrix = data["sim_matrix"]
        apartment_records = data["apartment_records"]
        idx = property_to_idx[req.property_name]
        scored = sorted(enumerate(sim_matrix[idx]), key=lambda x: x[1], reverse=True)
        top_matches = [item for item in scored if item[0] != idx][: req.top_n]

        results = []
        for match_idx, score in top_matches:
            rec = apartment_records[match_idx]
            results.append({
                "property_name": rec["property_name"],
                "similarity_score": round(float(score), 4),
                "property_subname": rec["property_subname"],
                "link": rec["link"],
            })
        return {"mode": "similar", "results": results}

    return api_app


app = create_app()
