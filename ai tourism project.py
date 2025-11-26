# smart_tourism_final.py
#
# AI-Powered Smart Tourism Recommender & Demand Optimiser
# Final Version with 3 New Features Added

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# -----------------------------------------
# 1. DUMMY DATA GENERATION (NO CSV NEEDED)
# -----------------------------------------

def create_demand_data() -> pd.DataFrame:
    data = {
        "year": [],
        "month": [],
        "destination": [],
        "visitors": []
    }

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

    df = pd.DataFrame(data)
    return df


def create_destination_catalog() -> pd.DataFrame:
    catalog = pd.DataFrame([
        {"destination": "Goa", "type": "beach", "best_season": "winter", "cost_level": 3},
        {"destination": "Manali", "type": "mountain", "best_season": "summer", "cost_level": 2},
        {"destination": "Jaipur", "type": "culture", "best_season": "winter", "cost_level": 2},
        {"destination": "Varanasi", "type": "spiritual", "best_season": "all", "cost_level": 1},
        {"destination": "Kerala", "type": "backwater", "best_season": "winter", "cost_level": 3},
        {"destination": "Rishikesh", "type": "adventure", "best_season": "summer", "cost_level": 2},
    ])
    return catalog


# -----------------------------------------
# 2. DEMAND FORECASTING (ML PART)
# -----------------------------------------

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
    print(f"\n[Demand Model] Mean Absolute Error (MAE): {mae:.2f} visitors")

    dest_encoder = dict(
        zip(
            df["destination"].astype("category").cat.categories,
            df["destination"].astype("category").cat.codes
        )
    )

    return model, dest_encoder


def predict_demand(model, dest_encoder, year: int, month: int, destination: str) -> int:
    dest = destination.strip()
    if dest not in dest_encoder:
        print("[Warning] Destination not in training data. Using default code 0.")
        dest_code = 0
    else:
        dest_code = dest_encoder[dest]

    X_new = pd.DataFrame({
        "year": [year],
        "month": [month],
        "destination_code": [dest_code]
    })

    predicted_visitors = model.predict(X_new)[0]
    return int(predicted_visitors)


# -----------------------------------------
# 3. RECOMMENDATION SYSTEM (RULE-BASED)
# -----------------------------------------

def map_budget_to_level(budget_str: str) -> int:
    b = budget_str.strip().lower()
    if b in ["low", "1"]:
        return 1
    elif b in ["medium", "2", "mid"]:
        return 2
    else:
        return 3


def recommend_destinations(dest_df: pd.DataFrame,
                           user_type: str,
                           user_budget: str,
                           user_season: str,
                           top_k: int = 3) -> pd.DataFrame:

    budget_level = map_budget_to_level(user_budget)
    user_type = user_type.strip().lower()
    user_season = user_season.strip().lower()

    scores = []

    for _, row in dest_df.iterrows():
        score = 0
        dest_type = row["type"].strip().lower()
        dest_season = row["best_season"].strip().lower()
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


# -----------------------------------------
# 4. NEW FEATURES ADDED
# -----------------------------------------

# --- Feature 1: Weather Advisor ---

def weather_advice(destination: str, month: int) -> str:
    destination = destination.lower()

    if destination == "goa":
        if month in [6, 7, 8]:
            return "Heavy monsoon season. Travel not ideal!"
        elif month in [11, 12, 1, 2]:
            return "Perfect weather: cool and pleasant."
        else:
            return "Moderate weather."

    if destination == "manali":
        if month in [12, 1, 2]:
            return "Snow season! Beautiful but risky roads."
        elif month in [5, 6, 7, 8]:
            return "Summer peak – best time to visit."
        else:
            return "Moderate temperature."

    if destination == "jaipur":
        if month in [4, 5, 6]:
            return "Very hot! Avoid daytime travel."
        elif month in [11, 12, 1, 2]:
            return "Best time – cool & comfortable."
        else:
            return "Warm but okay."

    if destination == "varanasi":
        return "Stable weather all year."

    return "Weather data unavailable."


# --- Feature 2: Crowd Level Predictor ---

def get_crowd_level(expected_visitors: int) -> str:
    if expected_visitors < 2500:
        return "LOW crowd"
    elif expected_visitors < 4000:
        return "MEDIUM crowd"
    else:
        return "HIGH crowd"


# --- Feature 3: Trip Cost Estimator ---

def estimate_trip_cost(destination: str, days: int, budget_level: int) -> int:
    base_cost = {
        "goa": 3000,
        "manali": 2500,
        "jaipur": 2000,
        "varanasi": 1500,
        "kerala": 3500,
        "rishikesh": 2200
    }

    dest = destination.lower()
    daily = base_cost.get(dest, 2000)

    multiplier = {1: 0.8, 2: 1.0, 3: 1.3}
    return int(daily * days * multiplier.get(budget_level, 1))


# -----------------------------------------
# 5. MAIN MENU / PROGRAM WORKFLOW
# -----------------------------------------

def main():
    print("===============================================")
    print(" AI-Powered Smart Tourism Recommender & Demand ")
    print("===============================================\n")

    demand_df = create_demand_data()
    dest_df = create_destination_catalog()

    print("[Info] Dummy tourism data & catalog ready.")

    model, dest_encoder = train_demand_model(demand_df)

    while True:
        print("\nChoose an option:")
        print("1. Predict tourist demand (ML)")
        print("2. Get destination recommendations")
        print("3. Weather-based travel advice")
        print("4. Crowd level predictor")
        print("5. Trip duration cost estimator")
        print("6. Exit")

        choice = input("Enter your choice (1–6): ").strip()

        if choice == "1":
            print("\n--- Demand Prediction ---")
            print("Available destinations: Goa, Manali, Jaipur, Varanasi")
            dest_input = input("Enter destination: ").strip()
            year_input = int(input("Enter year (e.g., 2024): ").strip())
            month_input = int(input("Enter month (1-12): ").strip())

            predicted = predict_demand(model, dest_encoder, year_input, month_input, dest_input)
            print(f"\nExpected visitors in {dest_input} ({month_input}/{year_input}): {predicted}")

        elif choice == "2":
            print("\n--- Personalized Recommendation ---")
            print("Types: beach, mountain, culture, spiritual, backwater, adventure")
            user_type = input("Enter preferred type: ")
            user_budget = input("Enter budget (low/medium/high): ")
            user_season = input("Enter travel season (summer/winter/monsoon/all): ")

            recs = recommend_destinations(dest_df, user_type, user_budget, user_season)

            print("\nTop recommended destinations:\n")
            for _, row in recs.iterrows():
                print(f"- {row['destination']} (type: {row['type']}, best: {row['best_season']}, "
                      f"cost: {row['cost_level']}, score: {row['score']})")

        elif choice == "3":
            print("\n--- Weather Advisor ---")
            dest_input = input("Enter destination: ").strip()
            month_input = int(input("Enter month (1-12): ").strip())
            msg = weather_advice(dest_input, month_input)
            print(f"\nWeather Advice: {msg}")

        elif choice == "4":
            print("\n--- Crowd Level Predictor ---")
            dest_input = input("Enter destination: ").strip()
            year_input = int(input("Enter year: ").strip())
            month_input = int(input("Enter month (1-12): ").strip())

            predicted = predict_demand(model, dest_encoder, year_input, month_input, dest_input)
            crowd = get_crowd_level(predicted)

            print(f"\nExpected visitors: {predicted}")
            print(f"Crowd Level: {crowd}")

        elif choice == "5":
            print("\n--- Trip Cost Estimator ---")
            dest_input = input("Enter destination: ").strip()
            days = int(input("Days of travel: ").strip())
            budget_str = input("Enter budget (low/medium/high): ").strip()

            budget_level = map_budget_to_level(budget_str)
            cost = estimate_trip_cost(dest_input, days, budget_level)

            print(f"\nEstimated Trip Cost for {days} days in {dest_input}: ₹{cost}")

        elif choice == "6":
            print("\nExiting... Thank you for using Smart Tourism System!")
            break

        else:
            print("\nInvalid choice. Try again.")


if __name__ == "__main__":
    main()
