import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKTREE_ROOT))

from backend import create_app, load_all_data  # noqa: E402


@pytest.fixture(scope="module")
def client():
    app = create_app(WORKTREE_ROOT)
    with TestClient(app) as test_client:
        yield test_client


def test_cold_start_load_all_data_without_pickles():
    # Worktree checkout has tracked CSVs only (no .pkl or data_viz1.csv)
    data = load_all_data(WORKTREE_ROOT)
    assert hasattr(data["pipeline"], "predict")
    assert len(data["X"]) > 3000
    assert len(data["apartments_df"]) == 246
    assert data["cosine_sim1"].shape == (246, 246)
    assert data["cosine_sim2"].shape == (246, 246)
    assert data["cosine_sim3"].shape == (246, 246)
    assert {"latitude", "longitude", "sector", "price_per_sqft"}.issubset(data["viz_df"].columns)
    assert len(data["feature_text"]) > 100


def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_options_endpoint(client):
    res = client.get("/options")
    assert res.status_code == 200
    body = res.json()
    assert len(body["sectors"]) == 104
    assert len(body["apartments"]) == 246
    assert len(body["landmarks"]) > 100
    assert body["property_types"] == ["flat", "house"]
    assert body["summary"]["total_properties"] > 3000


def test_predict_endpoint_valid_and_interval(client):
    payload = {
        "property_type": "house",
        "sector": "sector 102",
        "bedRoom": 4.0,
        "bathroom": 3.0,
        "balcony": "3+",
        "agePossession": "New Property",
        "built_up_area": 2750.0,
        "servant_room": 0.0,
        "store_room": 0.0,
        "furnishing_type": "unfurnished",
        "luxury_category": "Low",
        "floor_category": "Low Floor",
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["predicted_cr"] > 0
    assert body["low_cr"] <= body["predicted_cr"] <= body["high_cr"]
    assert body["price_per_sqft"] == pytest.approx(body["predicted_cr"] * 1e7 / 2750.0, rel=1e-2)
    assert body["sector_listing_count"] > 0
    assert body["sector_median_cr"] > 0


def test_predict_endpoint_rejects_invalid_area_and_handles_unknown_sector(client):
    bad_payload = {
        "property_type": "flat",
        "sector": "sector 102",
        "bedRoom": 2.0,
        "bathroom": 2.0,
        "balcony": "1",
        "agePossession": "New Property",
        "built_up_area": 0.0,
        "servant_room": 0.0,
        "store_room": 0.0,
        "furnishing_type": "unfurnished",
        "luxury_category": "Low",
        "floor_category": "Low Floor",
    }
    assert client.post("/predict", json=bad_payload).status_code == 422

    unknown_sector = {**bad_payload, "built_up_area": 1200.0, "sector": "unknown_sector_999"}
    res = client.post("/predict", json=unknown_sector)
    assert res.status_code == 200
    assert res.json()["predicted_cr"] > 0
    assert res.json()["sector_listing_count"] == 0
    assert res.json()["sector_median_cr"] is None


def test_analytics_endpoint_and_empty_sector_fallback(client):
    res = client.get("/analytics", params={"sector": "overall"})
    assert res.status_code == 200
    body = res.json()
    assert len(body["sector_summary"]) > 50
    assert len(body["listings"]) > 3000
    assert len(body["feature_text"]) > 100
    assert len(body["price_drivers"]) > 0

    empty_res = client.get("/analytics", params={"sector": "nonexistent_sector_xyz"})
    assert empty_res.status_code == 200
    assert empty_res.json()["feature_text"] == ""


def test_recommend_landmark_and_similar_modes(client):
    opts = client.get("/options").json()
    landmark = opts["landmarks"][0]

    empty_loc = client.post("/recommend", json={"mode": "landmark", "landmark": landmark, "max_km": 0.0})
    assert empty_loc.status_code == 200
    assert empty_loc.json()["results"] == []

    loc_res = client.post("/recommend", json={"mode": "landmark", "landmark": landmark, "max_km": 15.0})
    assert loc_res.status_code == 200
    rows = loc_res.json()["results"]
    assert len(rows) > 0
    dists = [r["distance_km"] for r in rows]
    assert dists == sorted(dists)

    sim_res = client.post("/recommend", json={"mode": "similar", "property_name": "Ireo Victory Valley", "top_n": 5})
    assert sim_res.status_code == 200
    sim_rows = sim_res.json()["results"]
    assert len(sim_rows) == 5
    assert all(r["property_name"] != "Ireo Victory Valley" for r in sim_rows)
    scores = [r["similarity_score"] for r in sim_rows]
    assert scores == sorted(scores, reverse=True)

    missing_res = client.post("/recommend", json={"mode": "similar", "property_name": "No Such Society"})
    assert missing_res.status_code == 404
