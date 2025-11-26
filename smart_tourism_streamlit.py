import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# -------------------------------------------------------
# ORIGINAL FUNCTIONS (COPIED EXACTLY, NO CHANGES MADE)
# -------------------------------------------------------

def create_demand_data() -> pd.DataFrame:
    data = {"year": [], "month": [], "destination": [], "visitors": []}
    destinations = ["Goa", "Manali", "Jaipur", "Varanasi"]
    years = [2021, 2022, 2023]
    months = list(range(1, 13))
    rng = np.random.default_rng(42)

    for year in years:
        for month in months:
            for dest in destinations:
                base = 1000
                if dest == "Goa":
                    if month in [11, 12, 1, 2]:
                        base = 5000
                    elif month in [6, 7, 8]:
                        base = 1500
                    else:
                        base = 3000
                elif dest == "Manali":
                    if month in [5, 6, 7, 8]:
                        base = 4500
                    elif month in [12, 1, 2]:
                        base = 3000
                    else:
                        base = 2000
                elif dest == "Jaipur":
                    if month in [11, 12, 1, 2]:
                        base = 4000
                    else:
                        base = 2500
                elif dest == "Varanasi":
                    base = 2800

                visitors = int(base + rng.normal(0, 300))
                visitors = max(visitors, 500)
                data["year"].append(year)
                data["month"].append(month)
                data["destination"].append(dest)
                data["visitors"].append(visitors)

    return pd.DataFrame(data)


def create_destination_catalog() -> pd.DataFrame:
    return pd.DataFrame([
        {"destination": "Goa", "type": "beach", "best_season": "winter", "cost_level": 3},
        {"destination": "Manali", "type": "mountain", "best_season": "summer", "cost_level": 2},
        {"destination": "Jaipur", "type": "culture", "best_season": "winter", "cost_level": 2},
        {"destination": "Varanasi", "type": "spiritual", "best_season": "all", "cost_level": 1},
        {"destination": "Kerala", "type": "backwater", "best_season": "winter", "cost_level": 3},
        {"destination": "Rishikesh", "type": "adventure", "best_season": "summer", "cost_level": 2},
    ])


def train_demand_model(df: pd.DataFrame):
    df = df.copy()
    df["destination_code"] = df["destination"].astype("category").cat.codes
    X = df[["year", "month", "destination_code"]]
    y = df["visitors"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)

    dest_encoder = dict(
        zip(df["destination"].astype("category").cat.categories,
            df["destination"].astype("category").cat.codes)
    )

    return model, dest_encoder, mae


def predict_demand(model, dest_encoder, year: int, month: int, destination: str) -> int:
    dest = destination.strip()
    if dest not in dest_encoder:
        dest_code = 0
    else:
        dest_code = dest_encoder[dest]

    X_new = pd.DataFrame({
        "year": [year],
        "month": [month],
        "destination_code": [dest_code]
    })

    return int(model.predict(X_new)[0])


def map_budget_to_level(budget_str: str) -> int:
    b = budget_str.strip().lower()
    if b in ["low", "1"]:
        return 1
    elif b in ["medium", "2", "mid"]:
        return 2
    return 3


def recommend_destinations(dest_df, user_type, user_budget, user_season, top_k=3):
    budget_level = map_budget_to_level(user_budget)
    user_type = user_type.strip().lower()
    user_season = user_season.strip().lower()
    scores = []

    for _, row in dest_df.iterrows():
        score = 0
        dest_type = row["type"].lower()
        dest_season = row["best_season"].lower()
        dest_cost = int(row["cost_level"])

        if dest_type == user_type:
            score += 1
        if dest_season == "all" or dest_season == user_season:
            score += 1
        if dest_cost <= budget_level:
            score += 1

        scores.append(score)

    rec_df = dest_df.copy()
    rec_df["score"] = scores
    return rec_df.sort_values(by="score", ascending=False).head(top_k)


def weather_advice(destination: str, month: int) -> str:
    destination = destination.lower()

    if destination == "goa":
        if month in [6, 7, 8]:
            return "Heavy monsoon! Not ideal."
        elif month in [11, 12, 1, 2]:
            return "Perfect cool weather!"
        return "Moderate weather."

    if destination == "manali":
        if month in [12, 1, 2]:
            return "Snow season! Roads risky."
        elif month in [5, 6, 7, 8]:
            return "Summer peak!"
        return "Moderate temperature."

    if destination == "jaipur":
        if month in [4, 5, 6]:
            return "Very hot!"
        elif month in [11, 12, 1, 2]:
            return "Cool & comfortable."
        return "Warm but manageable."

    if destination == "varanasi":
        return "Stable weather all year."

    return "Weather data unavailable."


def get_crowd_level(expected_visitors: int) -> str:
    if expected_visitors < 2500:
        return "LOW"
    elif expected_visitors < 4000:
        return "MEDIUM"
    return "HIGH"


def estimate_trip_cost(destination, days, budget_level):
    base_cost = {
        "goa": 3000,
        "manali": 2500,
        "jaipur": 2000,
        "varanasi": 1500,
        "kerala": 3500,
        "rishikesh": 2200
    }
    daily = base_cost.get(destination.lower(), 2000)
    multiplier = {1: 0.8, 2: 1.0, 3: 1.3}
    return int(daily * days * multiplier.get(budget_level, 1))


# -------------------------------------------------------
# STREAMLIT APPLICATION
# -------------------------------------------------------

st.title("🏖️ AI-Powered Smart Tourism Recommender & Demand Optimiser")
st.write("A full Streamlit version of your tourism ML & recommender system.")

# Load data and model
demand_df = create_demand_data()
dest_df = create_destination_catalog()
model, dest_encoder, mae = train_demand_model(demand_df)

st.sidebar.title("📌 Menu")
choice = st.sidebar.radio(
    "Choose an option:",
    [
        "Predict Tourist Demand",
        "Destination Recommendations",
        "Weather Advice",
        "Crowd Level Predictor",
        "Trip Cost Estimator"
    ]
)

# ---------------------------------------------------------
# 1. DEMAND PREDICTION
# ---------------------------------------------------------

if choice == "Predict Tourist Demand":
    st.header("📊 Predict Tourist Demand Using ML")

    destination = st.selectbox("Choose Destination:", ["Goa", "Manali", "Jaipur", "Varanasi"])
    year = st.number_input("Enter Year:", min_value=2023, max_value=2030, value=2024)
    month = st.slider("Select Month:", 1, 12, 1)

    if st.button("Predict Demand"):
        predicted = predict_demand(model, dest_encoder, year, month, destination)
        st.success(f"Expected visitors in **{destination}**, {month}/{year}: **{predicted}**")
        st.caption(f"Model MAE: {mae:.2f} visitors")

# ---------------------------------------------------------
# 2. RECOMMENDATION SYSTEM
# ---------------------------------------------------------

elif choice == "Destination Recommendations":
    st.header("🧭 Personalized Destination Recommendations")

    user_type = st.selectbox("Preferred type:", 
                             ["beach", "mountain", "culture", "spiritual", "backwater", "adventure"])

    user_budget = st.radio("Your Budget:", ["low", "medium", "high"])
    user_season = st.selectbox("Travel Season:", ["summer", "winter", "monsoon", "all"])

    if st.button("Show Recommendations"):
        recs = recommend_destinations(dest_df, user_type, user_budget, user_season)
        st.write("### Top Recommendations:")
        st.table(recs)

# ---------------------------------------------------------
# 3. WEATHER ADVICE
# ---------------------------------------------------------

elif choice == "Weather Advice":
    st.header("⛅ Weather-Based Travel Advice")

    destination = st.selectbox("Choose Destination:", dest_df["destination"].unique())
    month = st.slider("Select Month:", 1, 12, 1)

    if st.button("Get Weather Advice"):
        advice = weather_advice(destination, month)
        st.info(advice)

# ---------------------------------------------------------
# 4. CROWD LEVEL PREDICTOR
# ---------------------------------------------------------

elif choice == "Crowd Level Predictor":
    st.header("🚶 Crowd Level Predictor")

    destination = st.selectbox("Choose Destination:", dest_df["destination"].unique())
    year = st.number_input("Year:", min_value=2023, max_value=2030, value=2024)
    month = st.slider("Month:", 1, 12, 1)

    if st.button("Predict Crowd Level"):
        predicted = predict_demand(model, dest_encoder, year, month, destination)
        crowd = get_crowd_level(predicted)

        st.write(f"Expected Visitors: **{predicted}**")
        st.success(f"Crowd Level: **{crowd}**")

# ---------------------------------------------------------
# 5. TRIP COST ESTIMATOR
# ---------------------------------------------------------

elif choice == "Trip Cost Estimator":
    st.header("💰 Trip Cost Estimator")

    destination = st.selectbox("Choose Destination:", dest_df["destination"].unique())
    days = st.number_input("Number of Days:", 1, 30, 5)
    budget = st.radio("Budget Level:", ["low", "medium", "high"])

    if st.button("Estimate Cost"):
        budget_level = map_budget_to_level(budget)
        cost = estimate_trip_cost(destination, days, budget_level)
        st.success(f"Estimated trip cost: **₹{cost}**")

