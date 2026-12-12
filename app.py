import os
from urllib.parse import urlsplit

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from wordcloud import WordCloud


def resolve_api_url(raw_url: str | None = None) -> str:
    candidate = (os.getenv("API_URL", "http://127.0.0.1:8000") if raw_url is None else raw_url).strip().rstrip("/")
    parsed = urlsplit(candidate)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("Invalid API_URL: must be http:// or https:// without embedded credentials")
    return candidate


API_URL = resolve_api_url()


def format_api_error(exc: requests.RequestException) -> str:
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            detail = resp.json().get("detail")
            if detail:
                return str(detail)
        except (ValueError, AttributeError):
            pass
    return str(exc)


def api_get(path: str, params: dict | None = None) -> dict:
    resp = requests.get(f"{API_URL}{path}", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def api_post(path: str, payload: dict) -> dict:
    resp = requests.post(f"{API_URL}{path}", json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def render_overview(options: dict) -> None:
    st.title("Gurgaon Real Estate")
    st.write(
        "Property price valuation, sector-level market analytics, and apartment recommendations "
        "served from the FastAPI backend."
    )

    summary = options["summary"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Properties", summary["total_properties"])
    col2.metric("Sectors", summary["total_sectors"])
    col3.metric("Apartments", summary["total_apartments"])
    col4.metric("Median Price (Cr)", f"{summary['median_price_cr']:.2f}")

    st.subheader("Sections")
    st.markdown(
        "- **Price Predictor:** Estimate a property's market price and typical range from 12 property attributes.\n"
        "- **Analytics:** Inspect sector price maps, amenity word clouds, area vs. price trends, and price drivers.\n"
        "- **Recommender:** Filter apartments by distance to a landmark or find similar societies."
    )


def render_predictor(options: dict) -> None:
    st.title("Property Price Predictor")
    st.write("Enter property details below to estimate market value in Crores (INR).")

    with st.form("predict_form"):
        col1, col2 = st.columns(2)
        with col1:
            property_type = st.selectbox("Property Type", options["property_types"])
            sector = st.selectbox("Sector", options["sectors"])
            bedroom = st.number_input("Bedrooms", min_value=1, max_value=20, value=3, step=1)
            bathroom = st.number_input("Bathrooms", min_value=1, max_value=20, value=3, step=1)
            balcony = st.selectbox("Balconies", options["balconies"])
            age_possession = st.selectbox("Property Age / Possession", options["age_options"])

        with col2:
            built_up_area = st.number_input("Built-up Area (sq.ft.)", min_value=50.0, max_value=50000.0, value=1800.0, step=50.0)
            servant_room = st.selectbox("Servant Room", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")
            store_room = st.selectbox("Store Room", [0, 1], format_func=lambda v: "Yes" if v == 1 else "No")
            furnishing = st.selectbox("Furnishing", options["furnishing_options"])
            luxury = st.selectbox("Luxury Category", options["luxury_options"])
            floor_cat = st.selectbox("Floor Category", options["floor_options"])

        submitted = st.form_submit_button("Predict Price")

    if submitted:
        payload = {
            "property_type": property_type,
            "sector": sector,
            "bedRoom": float(bedroom),
            "bathroom": float(bathroom),
            "balcony": balcony,
            "agePossession": age_possession,
            "built_up_area": float(built_up_area),
            "servant_room": float(servant_room),
            "store_room": float(store_room),
            "furnishing_type": furnishing,
            "luxury_category": luxury,
            "floor_category": floor_cat,
        }
        try:
            result = api_post("/predict", payload)
        except requests.RequestException as exc:
            st.error(f"Prediction request failed: {format_api_error(exc)}")
            return

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Estimated Price", f"{result['predicted_cr']:.2f} Cr")
        c2.metric("Typical Range", f"{result['low_cr']:.2f} - {result['high_cr']:.2f} Cr")
        c3.metric("Estimated Rate", f"{result['price_per_sqft']:,.0f} / sq.ft.")
        sector_med = (
            f"{result['sector_median_cr']:.2f} Cr ({result['sector_listing_count']})"
            if result["sector_median_cr"] is not None
            else "N/A"
        )
        c4.metric("Sector Median (Listings)", sector_med)


def render_analytics(options: dict) -> None:
    st.title("Market Analytics")

    selected_sector = st.selectbox("Sector Filter (for Amenity Word Cloud)", ["overall"] + options["sectors"])
    try:
        data = api_get("/analytics", params={"sector": selected_sector})
    except requests.RequestException as exc:
        st.error(f"Failed to load analytics data: {format_api_error(exc)}")
        return

    sector_df = pd.DataFrame(data["sector_summary"])
    listings_df = pd.DataFrame(data["listings"])
    drivers_df = pd.DataFrame(data["price_drivers"])

    st.subheader("Sector Price per Sq.Ft. Map")
    map_fig = px.scatter_map(
        sector_df,
        lat="latitude",
        lon="longitude",
        color="price_per_sqft",
        size="built_up_area",
        hover_name="sector",
        hover_data={"price": ":.2f", "listing_count": True, "latitude": False, "longitude": False},
        color_continuous_scale=px.colors.sequential.Viridis,
        zoom=10,
        map_style="open-street-map",
    )
    map_fig.update_layout(margin={"l": 0, "r": 0, "t": 10, "b": 0})
    st.plotly_chart(map_fig, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Built-up Area vs. Price")
        prop_filter = st.selectbox("Property Type Filter", ["all"] + options["property_types"])
        filtered = listings_df if prop_filter == "all" else listings_df[listings_df["property_type"] == prop_filter]
        if filtered.empty:
            st.info("No listings available for this property type filter.")
        else:
            scatter_fig = px.scatter(
                filtered,
                x="built_up_area",
                y="price",
                color="bedRoom",
                hover_data=["sector", "property_type"],
                labels={"built_up_area": "Built-up Area (sq.ft.)", "price": "Price (Cr)", "bedRoom": "Bedrooms"},
            )
            st.plotly_chart(scatter_fig, use_container_width=True)

    with col_right:
        st.subheader("Price Distribution by BHK (1-4 BHK)")
        bhk_df = listings_df[listings_df["bedRoom"] <= 4]
        if bhk_df.empty:
            st.info("No 1-4 BHK listings available.")
        else:
            box_fig = px.box(
                bhk_df,
                x="bedRoom",
                y="price",
                labels={"bedRoom": "Bedrooms", "price": "Price (Cr)"},
            )
            st.plotly_chart(box_fig, use_container_width=True)

    col_wc, col_drv = st.columns(2)
    with col_wc:
        st.subheader(f"Amenities Word Cloud ({selected_sector})")
        feature_text = data.get("feature_text", "").strip()
        if not feature_text:
            st.info("No amenity text available for the selected sector.")
        else:
            wc = WordCloud(width=800, height=450, background_color="white", stopwords={"s"}, min_font_size=10).generate(
                feature_text
            )
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig)
            plt.close(fig)

    with col_drv:
        st.subheader("Top Model Price Drivers (Standardized Ridge)")
        drv_fig = px.bar(
            drivers_df.sort_values("coefficient"),
            x="coefficient",
            y="feature",
            orientation="h",
            labels={"coefficient": "Standardized Log-Price Effect", "feature": "Feature"},
        )
        st.plotly_chart(drv_fig, use_container_width=True)


def render_recommender(options: dict) -> None:
    st.title("Property Recommender")

    mode = st.radio("Mode", ["Search by Landmark", "Similar Apartments"], horizontal=True)
    if mode == "Search by Landmark":
        landmark = st.selectbox("Landmark", options["landmarks"])
        max_km = st.number_input("Maximum Distance (km)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
        if st.button("Find Apartments"):
            try:
                res = api_post("/recommend", {"mode": "landmark", "landmark": landmark, "max_km": float(max_km)})
            except requests.RequestException as exc:
                st.error(f"Recommendation request failed: {format_api_error(exc)}")
                return
            rows = res["results"]
            if not rows:
                st.info(f"No apartments found within {max_km:.1f} km of {landmark}.")
            else:
                df_res = pd.DataFrame(rows)
                st.dataframe(
                    df_res,
                    use_container_width=True,
                    hide_index=True,
                    column_config={"link": st.column_config.LinkColumn("Listing Link")},
                )
    else:
        apartment = st.selectbox("Apartment", options["apartments"])
        top_n = st.slider("Number of Recommendations", min_value=1, max_value=15, value=5)
        if st.button("Find Similar Apartments"):
            try:
                res = api_post("/recommend", {"mode": "similar", "property_name": apartment, "top_n": int(top_n)})
            except requests.RequestException as exc:
                st.error(f"Recommendation request failed: {format_api_error(exc)}")
                return
            sim_rows = res["results"]
            if not sim_rows:
                st.info("No similar apartments found.")
            else:
                df_res = pd.DataFrame(sim_rows)
                st.dataframe(
                    df_res,
                    use_container_width=True,
                    hide_index=True,
                    column_config={"link": st.column_config.LinkColumn("Listing Link")},
                )


def main() -> None:
    st.set_page_config(page_title="Gurgaon Real Estate", layout="wide")

    try:
        options = api_get("/options")
    except requests.RequestException:
        st.error(
            f"Backend API is unreachable at {API_URL}. "
            "Start it first with: uvicorn backend:app --reload"
        )
        st.stop()

    page = st.sidebar.radio("Navigation", ["Overview", "Price Predictor", "Analytics", "Recommender"])
    if page == "Overview":
        render_overview(options)
    elif page == "Price Predictor":
        render_predictor(options)
    elif page == "Analytics":
        render_analytics(options)
    else:
        render_recommender(options)


if __name__ == "__main__":
    main()
