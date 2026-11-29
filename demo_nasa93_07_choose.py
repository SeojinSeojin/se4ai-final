"""Compare NASA93 process choices with a limited historical outcome review."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
OUTCOMES = [EFFORT, DEFECTS]
SETUP = ["team", "pmat"]
RATINGS = {"l": "low", "n": "nominal", "h": "high", "vh": "very high"}
REVIEW_LIMIT = 24
FLIGHT_CAP = 2_000
FLIGHT_SIZE = 50


def read_catalog():
    records = pd.read_csv(DATA, dtype=str).apply(lambda col: col.str.strip())
    records = records.replace("?", np.nan)
    catalog = records.drop(columns=[
        col for col in records if col.endswith(("X", "+", "-")) and col != SIZE
    ])
    for col in catalog:
        if col[0].isupper():
            catalog[col] = pd.to_numeric(catalog[col])
    return catalog, OutcomeReview(records)


class OutcomeReview:
    """Simulate pulling project files. Only pulled rows expose outcome values."""

    def __init__(self, records):
        self._records = records
        self.pulled = {}

    def pull(self, row):
        if row not in self.pulled:
            self.pulled[row] = pd.to_numeric(self._records.loc[row, OUTCOMES])

    def usable(self):
        return pd.DataFrame.from_dict(
            self.pulled, orient="index", columns=OUTCOMES
        ).dropna()


def make_encoder(catalog):
    numeric = [col for col in catalog if col[0].isupper() and col != SIZE]
    symbolic = [col for col in catalog if not col[0].isupper()]
    return ColumnTransformer([
        ("size", make_pipeline(SimpleImputer(strategy="median"),
                               FunctionTransformer(np.log1p), StandardScaler()), [SIZE]),
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), symbolic),
    ])


def review_projects(catalog, encoded, reviews):
    # Seed each observed setup/reliability combination near its typical size.
    for _, group in catalog.groupby(SETUP + ["rely"], dropna=False):
        sizes = group[SIZE].dropna()
        row = (sizes - sizes.median()).abs().idxmin() if len(sizes) else group.index[0]
        reviews.pull(row)

    seed_count = len(reviews.pulled)
    limit = min(REVIEW_LIMIT, len(catalog))
    for step in range(limit - seed_count):
        usable = reviews.usable()
        remaining = catalog.index.difference(reviews.pulled.keys())
        if usable.empty:
            reviews.pull(remaining[0])
            continue
        known = encoded[usable.index]
        candidates = encoded[remaining]
        distance = NearestNeighbors(n_neighbors=1).fit(known).kneighbors(candidates)[0].ravel()
        if step % 2 == 0:
            # Cover corners of the catalog that have little outcome evidence.
            priority = distance
        else:
            # Spend the other lookups on predicted low effort and low defects
            # for their size, with a preference for fresh evidence.
            model = Ridge(alpha=4).fit(known, np.log1p(usable))
            size = catalog[SIZE].fillna(catalog[SIZE].median()).loc[remaining]
            per_size = model.predict(candidates) - np.log1p(size.to_numpy())[:, None]
            priority = -rankdata(per_size, axis=0).mean(axis=1) + rankdata(distance) / 2
        reviews.pull(remaining[np.argmax(priority)])
    return reviews.usable()


def compare_setups(model, encoder, scenarios, setups):
    results = []
    for team, maturity in setups.itertuples(index=False, name=None):
        proposal = scenarios.assign(team=team, pmat=maturity)
        logged = model.predict(encoder.transform(proposal))
        effort, defects = np.expm1(logged).clip(min=0).mean(axis=0)
        results.append({
            "setup": f"{RATINGS[team]} team cohesion and {RATINGS[maturity]} process maturity",
            "effort": effort,
            "defects": defects,
        })
    return pd.DataFrame(results)


def main():
    catalog, reviews = read_catalog()
    encoder = make_encoder(catalog).fit(catalog)
    encoded = encoder.transform(catalog)
    outcomes = review_projects(catalog, encoded, reviews)
    known = encoded[outcomes.index]
    logged = np.log1p(outcomes)
    model = Ridge(alpha=4).fit(known, logged)
    setups = catalog[SETUP].dropna().drop_duplicates()

    print(f"1. Best overall setup after reviewing {len(reviews.pulled)} of {len(catalog)} project files")
    print("   Each setup is scored on the same project mix and delivers the same")
    print("   software scope. Staff-months and defects get equal weight in percentage terms.")
    overall = compare_setups(model, encoder, catalog, setups)
    overall["score"] = np.log1p(overall[["effort", "defects"]]).mean(axis=1)
    overall = overall.sort_values("score")
    print(f"   Choose {overall.iloc[0]['setup']}.")
    for row in overall.itertuples():
        print(f"   {row.setup.capitalize()}: {row.effort:,.0f} staff-months, "
              f"{row.defects:,.0f} defects per project (modeled averages).")
    print("   Every archived team has very high cohesion, so the comparison is between maturity levels.")

    high_reliability = catalog.loc[catalog["rely"].eq("vh")]
    # Use the five closest scopes as the reference mix for other flight requirements.
    near = (high_reliability[SIZE] - FLIGHT_SIZE).abs().nsmallest(5).index
    flight = compare_setups(model, encoder, catalog.loc[near].assign(**{SIZE: FLIGHT_SIZE}), setups)

    # Add an effort allowance based on the upper end of historical prediction
    # errors. These errors come from the selected sample, not a flight-only holdout.
    held_out = cross_val_predict(Ridge(alpha=4), known, logged, cv=LeaveOneOut())
    residuals = logged[EFFORT].to_numpy() - held_out[:, 0]
    allowance = max(0, np.quantile(residuals, 0.8))
    flight["planned_effort"] = np.expm1(np.log1p(flight["effort"]) + allowance)
    flight = flight.sort_values("defects")
    feasible = flight.loc[flight["planned_effort"] <= FLIGHT_CAP]

    print("\n2. Fewest defects within the flight-project budget")
    print(f"   Assumed scope is {FLIGHT_SIZE} thousand lines of code with very high required")
    print(f"   reliability and a cap of {FLIGHT_CAP:,} staff-months.")
    print("   Planning effort includes an allowance for historical underestimation.")
    if feasible.empty:
        cheapest = flight.loc[flight["planned_effort"].idxmin()]
        print("   No setup fits the cap with the effort allowance.")
        print(f"   The lowest planning estimate is {cheapest.planned_effort:,.0f} staff-months "
              f"with {cheapest.setup}.")
    else:
        winner = feasible.iloc[0]
        print(f"   Choose {winner['setup']}.")
        print("   It has the fewest modeled defects among setups within the cap.")
    for row in flight.itertuples():
        status = "within cap" if row.planned_effort <= FLIGHT_CAP else "over cap"
        print(f"   {row.setup.capitalize()}: {row.defects:,.0f} defects, "
              f"{row.effort:,.0f} modeled staff-months, "
              f"{row.planned_effort:,.0f} with allowance ({status}).")
    evidence = catalog.loc[outcomes.index, "rely"].eq("vh").sum()
    print(f"   Very high required reliability is the flight proxy. Only {evidence} reviewed")
    print("   projects had that rating, so use these estimates for screening.")
    for (team, maturity), group in high_reliability.groupby(SETUP):
        sizes = group.loc[group.index.intersection(outcomes.index), SIZE].dropna()
        if len(sizes) and not sizes.min() <= FLIGHT_SIZE <= sizes.max():
            closest = sizes.loc[(sizes - FLIGHT_SIZE).abs().idxmin()]
            print(f"   For {RATINGS[maturity]} maturity and {RATINGS[team]} cohesion, "
                  f"the closest reviewed high-reliability scope was {closest:g} thousand lines.")
    print("   The defect estimates cannot establish flight safety or certification.")


if __name__ == "__main__":
    main()
