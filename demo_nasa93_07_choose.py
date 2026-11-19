"""Choose NASA93 setups with a limited review and a budget-constrained forecast."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
REVIEW_LIMIT = 20
RATINGS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
           "vh": "very high", "xh": "extra high"}


def load_data():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    data = pd.read_csv(path, dtype=str).apply(lambda column: column.str.strip())
    data = data.replace("?", np.nan)
    for name in data:
        if name[0].isupper():
            data[name] = pd.to_numeric(data[name])
    return data


def encode(columns):
    numeric = [name for name in columns if name[0].isupper()]
    symbolic = [name for name in columns if not name[0].isupper()]
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                                   OneHotEncoder(handle_unknown="ignore",
                                                 sparse_output=False)), symbolic),
    ])


def tradeoff(reference, values, directions):
    """Distance to the best observed values, with equal weight in log space."""
    low = reference.min(axis=0)
    span = reference.max(axis=0) - low
    scaled = (values - low) / np.where(span > 0, span, 1)
    gaps = np.where(directions == "+", 1 - scaled, scaled)
    gaps[:, span == 0] = 0
    return np.linalg.norm(np.maximum(gaps, 0), axis=1)


def limited_review(data):
    goals = [name for name in data if name.endswith(("+", "-"))]
    inputs = [name for name in data if not name.endswith(("X", "+", "-"))]
    directions = np.array([name[-1] for name in goals])
    features = encode(inputs).fit_transform(data[inputs])
    distances = pairwise_distances(features)
    reviewed = []
    results = {}
    remaining = np.arange(len(data))
    while len(reviewed) < min(REVIEW_LIMIT, len(data)):
        if not reviewed:
            pick = distances.mean(axis=1).argmin()
        else:
            novelty = distances[np.ix_(remaining, reviewed)].min(axis=1)
            if len(results) < 6 or len(reviewed) % 4 == 0:
                pick = remaining[novelty.argmax()]
            else:
                model = RandomForestRegressor(n_estimators=64, min_samples_leaf=2,
                                              random_state=93)
                observed = np.log1p(list(results.values()))
                model.fit(features[list(results)], observed)
                predicted = model.predict(features[remaining])
                pick = remaining[tradeoff(observed, predicted, directions).argmin()]
        reviewed.append(pick)
        remaining = remaining[remaining != pick]
        outcome = data.loc[pick, goals].to_numpy(dtype=float)
        if np.isfinite(outcome).all():
            results[pick] = outcome

    print("1. Best historical balance with a limited file review")
    print(f"Simulated opening {len(reviewed)} of {len(data)} files to read their outcomes. "
          "Known setup ratings guided the search, with some reviews reserved for unfamiliar setups.")
    if not results:
        print("None of the reviewed projects had all three outcomes recorded.")
        return
    observed = np.log1p(list(results.values()))
    winner = data.loc[list(results)[tradeoff(observed, observed, directions).argmin()]]
    print("Best among reviewed projects, giving delivered size, effort and defects equal weight")
    print(f"  Project {winner['idX']}: {setup(winner)}")
    print(f"  {winner[SIZE]:g} thousand lines, {winner[EFFORT]:g} staff-months, "
          f"{winner[DEFECTS]:,.0f} recorded defects.")


def setup(row):
    return (f"{RATINGS.get(row['team'], row['team'])} team cohesion, "
            f"{RATINGS.get(row['pmat'], row['pmat'])} process maturity")


def flight_forecast(data):
    ratings = ["rely", "team", "pmat"]
    inputs = [SIZE, *ratings]
    outcomes = [EFFORT, DEFECTS]
    history = data.loc[data["rely"].isin(["h", "vh"])].dropna(subset=inputs + outcomes)
    size = history[SIZE].median()
    budget = history[EFFORT].median()
    very_high = history[history["rely"] == "vh"]
    candidates = very_high[ratings].drop_duplicates().assign(**{SIZE: size})
    model = make_pipeline(encode(inputs), Ridge(alpha=2))
    target = np.log1p(history[outcomes])
    model.fit(history[inputs], target)
    forecasts = np.maximum(0, np.expm1(model.predict(candidates[inputs])))
    candidates[outcomes] = forecasts
    candidates = candidates.sort_values(DEFECTS)

    held_out = cross_val_predict(model, history[inputs], target, cv=LeaveOneOut())
    actual = history[outcomes].to_numpy()
    errors = np.median(np.abs(np.maximum(0, np.expm1(held_out)) - actual), axis=0)

    print("\n2. Fewest expected defects for a budget-constrained flight project")
    print(f"Planning assumption: {size:g} thousand lines, very high required reliability, "
          f"and a cap of {budget:g} staff-months. Size and cap use the medians of "
          "the high- and very-high-reliability projects.")
    print(f"The forecast uses {len(history)} historical projects. The very high reliability "
          "rating is a proxy for flight criticality.")
    for _, row in candidates.iterrows():
        support = ((very_high["team"] == row["team"]) & (very_high["pmat"] == row["pmat"])).sum()
        status = "within cap" if row[EFFORT] <= budget else "over cap"
        print(f"  {setup(row)}: {row[EFFORT]:,.0f} staff-months, "
              f"{row[DEFECTS]:,.0f} defects ({status}, {support} very-high-reliability records).")

    feasible = candidates[candidates[EFFORT] <= budget]
    if feasible.empty:
        print("Decision: no observed setup is forecast to fit the cap.")
    else:
        print(f"Decision: choose {setup(feasible.iloc[0])} for the lowest forecast defect "
              "count within the cap.")
    print(f"Typical held-out absolute error (median): {errors[0]:,.0f} staff-months "
          f"and {errors[1]:,.0f} defects. These estimates cannot establish flight readiness.")
    if history["team"].nunique() == 1:
        print("All comparison projects have the same team cohesion rating.")


if __name__ == "__main__":
    projects = load_data()
    limited_review(projects)
    flight_forecast(projects)
