import streamlit as st
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv
from chatbot import property_chatbot

load_dotenv()

st.set_page_config(
    page_title="Gurgaon Home Guide",
    page_icon="🏠",
    layout="wide",
)


@st.cache_data
def load_bot_data():
    return pd.read_csv("dataset/data_viz1.csv")


df = load_bot_data()

# --- Hero Header ---
st.title(" Gurgaon Home & Property Guide")
st.markdown(
    "Buying or researching a home in Gurgaon? This simple toolkit helps you check "
    "**fair property prices**, compare **neighbourhoods**, and discover **apartments "
    "that match your lifestyle**—all in plain, everyday language."
)

# --- Snapshot Metrics ---
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
col_m1.metric("Homes Listed", f"{len(df):,}")
col_m2.metric("Gurgaon Sectors", f"{df['sector'].nunique()}")
col_m3.metric(
    "Typical Flat Price",
    f"₹{df[df['property_type'] == 'flat']['price'].median():.2f} Cr",
)
col_m4.metric(
    "Typical House Price",
    f"₹{df[df['property_type'] == 'house']['price'].median():.2f} Cr",
)

st.divider()

# --- What This App Offers ---
st.subheader("What You Can Do Here")
c1, c2, c3 = st.columns(3)

with c1:
    with st.container(border=True):
        st.markdown("###  Check Fair Price")
        st.write(
            "Enter details like sector, size, bedrooms, and furnishing to get an "
            "estimated price range so you know whether a listing is fairly priced."
        )
        st.page_link(
            "pages/1_Price_Predector.py",
            label="Open Price Predictor",
            icon="",
        )

with c2:
    with st.container(border=True):
        st.markdown("### Explore Neighbourhoods")
        st.write(
            "View sector prices on a map of Gurgaon, see which areas cost more or less "
            "per sq. ft., and compare flats against independent houses."
        )
        st.page_link(
            "pages/2_Analysis_app.py",
            label="Open Market Explorer",
            icon="",
        )

with c3:
    with st.container(border=True):
        st.markdown("### Find Similar Apartments")
        st.write(
            "Search for societies near a landmark within your chosen distance, or pick an "
            "apartment you like to find similar options."
        )
        st.page_link(
            "pages/3_Recommanded_appartments.py",
            label="Open Apartment Finder",
            icon="",
        )

st.divider()

# --- Interactive Quick Home Explorer ---
st.subheader(" Quick Home & Budget Explorer")
st.caption("Filter real Gurgaon listings below to see what fits your budget right away.")

f1, f2, f3, f4 = st.columns([1.2, 1.8, 1.2, 1.4])

with f1:
    prop_choice = st.radio(
        "Home Type",
        ["All", "Flats", "Houses"],
        horizontal=True,
    )

with f2:
    min_p = float(df["price"].min())
    max_p = float(df["price"].max())
    budget = st.slider(
        "Budget Range (₹ Crores)",
        min_value=round(min_p, 2),
        max_value=round(max_p, 2),
        value=(0.50, 3.00),
        step=0.10,
    )

with f3:
    bhk_choice = st.selectbox(
        "Bedrooms (BHK)",
        ["Any", "1 BHK", "2 BHK", "3 BHK", "4 BHK", "5+ BHK"],
    )

with f4:
    sector_list = ["All Sectors"] + sorted(
        df["sector"].dropna().astype(str).str.title().unique().tolist()
    )
    chosen_sector = st.selectbox("Preferred Sector", sector_list)

filtered = df[(df["price"] >= budget[0]) & (df["price"] <= budget[1])]
if prop_choice == "Flats":
    filtered = filtered[filtered["property_type"] == "flat"]
elif prop_choice == "Houses":
    filtered = filtered[filtered["property_type"] == "house"]

if bhk_choice == "5+ BHK":
    filtered = filtered[filtered["bedRoom"] >= 5]
elif bhk_choice != "Any":
    bhk_num = int(bhk_choice.split()[0])
    filtered = filtered[filtered["bedRoom"] == bhk_num]

if chosen_sector != "All Sectors":
    filtered = filtered[filtered["sector"].str.lower() == chosen_sector.lower()]

if filtered.empty:
    st.info(
        "No listings match those exact filters. Try widening your budget range or choosing 'All Sectors'."
    )
else:
    st.success(
        f"Found **{len(filtered):,} matching homes** across **{filtered['sector'].nunique()} sectors** "
        f"(average price: **₹{filtered['price'].mean():.2f} Cr**, "
        f"average size: **{filtered['built_up_area'].mean():,.0f} sq.ft.**)."
    )

    tab_sectors, tab_listings = st.tabs([" Best Matching Areas", " Sample Homes"])

    with tab_sectors:
        sector_summary = (
            filtered.groupby("sector", as_index=False)
            .agg(
                Listings=("price", "count"),
                Avg_Price_Cr=("price", "mean"),
                Avg_Price_Per_Sqft=("price_per_sqft", "mean"),
                Avg_Area_Sqft=("built_up_area", "mean"),
            )
            .sort_values(by="Listings", ascending=False)
            .head(10)
        )
        sector_summary["Sector"] = sector_summary["sector"].str.title()
        display_summary = sector_summary[
            ["Sector", "Listings", "Avg_Price_Cr", "Avg_Price_Per_Sqft", "Avg_Area_Sqft"]
        ].rename(
            columns={
                "Avg_Price_Cr": "Avg Price (₹ Cr)",
                "Avg_Price_Per_Sqft": "Avg ₹ / Sq.Ft.",
                "Avg_Area_Sqft": "Avg Size (Sq.Ft.)",
            }
        )
        st.dataframe(
            display_summary.style.format(
                {
                    "Avg Price (₹ Cr)": "₹{:.2f}",
                    "Avg ₹ / Sq.Ft.": "₹{:,.0f}",
                    "Avg Size (Sq.Ft.)": "{:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        fig_top = px.bar(
            sector_summary,
            x="Sector",
            y="Avg_Price_Cr",
            color="Listings",
            title="Top Matching Sectors by Number of Listings",
            labels={"Avg_Price_Cr": "Average Price (₹ Cr)", "Sector": "Sector"},
        )
        st.plotly_chart(fig_top, use_container_width=True)

    with tab_listings:
        sample_cols = filtered[
            ["society", "sector", "property_type", "bedRoom", "built_up_area", "price", "price_per_sqft"]
        ].copy()
        sample_cols["society"] = sample_cols["society"].str.title()
        sample_cols["sector"] = sample_cols["sector"].str.title()
        sample_cols["property_type"] = sample_cols["property_type"].str.title()
        sample_cols["bedRoom"] = sample_cols["bedRoom"].astype(int)
        sample_cols = sample_cols.rename(
            columns={
                "society": "Society / Project",
                "sector": "Sector",
                "property_type": "Type",
                "bedRoom": "BHK",
                "built_up_area": "Size (Sq.Ft.)",
                "price": "Price (₹ Cr)",
                "price_per_sqft": "₹ / Sq.Ft.",
            }
        )
        st.dataframe(
            sample_cols.head(20).style.format(
                {
                    "Size (Sq.Ft.)": "{:,.0f}",
                    "Price (₹ Cr)": "₹{:.2f}",
                    "₹ / Sq.Ft.": "₹{:,.0f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

with st.expander(" How to use the Chat Guide & tips for first-time visitors"):
    st.markdown(
        "- **Ask the Chat Guide:** Click the **Your AI Chat Guide** button in the corner to open the assistant in the sidebar.\n"
        "- **Example questions:** `sector 56`, `cheapest sectors`, `top luxury sectors`, or `average price`.\n"
        "- **Use the sidebar** on the left anytime to switch between **Price Predictor**, **Market Analysis**, and **Apartment Recommendations**."
    )

st.sidebar.success("Choose a tool above or use the Quick Explorer on the main page.")
property_chatbot(df)
