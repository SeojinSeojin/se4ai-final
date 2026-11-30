"""Recommend NASA93 staffing and process setups with a limited outcome lookup budget."""

from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import pairwise_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
OUTCOMES = [EFFORT, DEFECTS]
LOOKUP_LIMIT = 24
FLIGHT_SCOPE = 35.0
FLIGHT_CAP = 500
BUFFER = NormalDist().inv_cdf(0.90)
SETUP = {
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "resl": "Architecture and risk resolution",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Staff continuity",
    "tool": "Tool support",
}
LEVELS = dict(vl="very low", l="low", n="nominal", h="high", vh="very high",
              xh="extra high")


def read_projects():
    projects = pd.read_csv(DATA, dtype=str)
    projects.columns = projects.columns.str.strip()
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def prepare_features(projects):
    inputs = [name for name in projects if not name.endswith(("+", "-", "X"))]
    # Planned code size is an input to both comparisons. The historical size
    # serves as a proxy for planned scope when learning from the catalog.
    numeric = [SIZE] + [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if name[0].islower()]
    encoder = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"),
                                  FunctionTransformer(np.log1p), StandardScaler()), numeric),
        ("ratings", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                                  OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
         symbolic),
    ])
    return encoder.fit(projects)


def learn(projects, features, flight):
    distances = pairwise_distances(features)
    opened = []
    outcomes = []

    def open_file(row):
        opened.append(row)
        outcomes.append(projects.loc[row, OUTCOMES].to_numpy(dtype=float))

    def fit():
        targets = np.log1p(np.asarray(outcomes))
        return [BayesianRidge().fit(features[opened], target) for target in targets.T]

    def spread_sample(candidates, count):
        for _ in range(count):
            remaining = np.setdiff1d(candidates, opened)
            if not len(remaining):
                break
            scores = (distances[remaining][:, opened].min(axis=1) if opened
                      else -distances[np.ix_(remaining, remaining)].mean(axis=1))
            open_file(remaining[scores.argmax()])

    all_rows = np.arange(len(projects))
    spread_sample(flight, 4)
    spread_sample(all_rows, 8)
    while len(opened) < min(LOOKUP_LIMIT, len(projects)):
        pending = np.setdiff1d(all_rows, opened)
        # Alternate between investigating promising outcomes and reducing
        # uncertainty. Prefer flight analogues on every third lookup if available.
        flight_pending = np.intersect1d(pending, flight)
        if len(opened) % 3 == 0 and len(flight_pending):
            pending = flight_pending
        means, deviations = map(np.asarray, zip(*[
            model.predict(features[pending], return_std=True) for model in fit()
        ]))
        priority = deviations.mean(axis=0)
        if len(opened) % 2 == 0:
            priority = priority - means.mean(axis=0)
        open_file(pending[priority.argmax()])

    return fit(), opened


def compare(catalog, scope, encoder, models):
    # Use one real project's remaining requirements for every candidate.
    reference = (catalog[SIZE] - scope).abs().idxmin()
    candidates = catalog[list(SETUP)].drop_duplicates().reset_index(drop=True)
    scenarios = catalog.loc[[reference] * len(candidates)].reset_index(drop=True)
    scenarios[list(SETUP)] = candidates
    scenarios[SIZE] = scope
    features = encoder.transform(scenarios)
    means, deviations = map(np.asarray, zip(*[
        model.predict(features, return_std=True) for model in models
    ]))
    estimates = np.maximum(0, np.expm1(means))
    upper = np.maximum(0, np.expm1(means + BUFFER * deviations))
    return candidates, means, estimates, upper, catalog.loc[reference, "idX"]


def show_setup(setup, estimates, upper):
    for name, label in SETUP.items():
        rating = setup[name]
        print(f"  {label}: {LEVELS.get(rating, rating) if pd.notna(rating) else 'unknown'}")
    effort, defects = estimates
    print(f"  Estimated effort: {effort:,.0f} staff-months")
    print(f"  Estimated defects: {defects:,.0f}")
    print(f"  Effort with a model-based uncertainty allowance: {upper[0]:,.0f} staff-months")


def main():
    projects = read_projects()
    flight = np.flatnonzero(projects["rely"].eq("vh"))
    encoder = prepare_features(projects)
    models, opened = learn(projects, encoder.transform(projects), flight)

    print("NASA93 staffing and process recommendations")
    print(f"Opened {len(opened)} of {len(projects)} project outcome files "
          f"({len(np.intersect1d(opened, flight))} very-high-reliability projects). "
          "Project ratings and code sizes were available in the catalog.")
    print("Each comparison holds scope and other project requirements fixed "
          "and considers team and process combinations seen in the catalog.")

    scope = projects[SIZE].median()
    setups, means, estimates, upper, reference = compare(projects, scope, encoder, models)
    # Equal weight in log units gives the same weight to proportional
    # changes in effort and defects.
    best = means.mean(axis=0).argmin()
    print(f"\n1. Best overall balance for {scope:g} thousand lines of code")
    print(f"Compared {len(setups)} setups using project {reference}'s requirements. "
          "Proportional reductions in staff time and defects count equally.")
    show_setup(setups.iloc[best], estimates[:, best], upper[:, best])

    setups, means, estimates, upper, reference = compare(
        projects.iloc[flight], FLIGHT_SCOPE, encoder, models
    )
    feasible = np.flatnonzero(upper[0] <= FLIGHT_CAP)
    print(f"\n2. Fewest defects for a {FLIGHT_SCOPE:g}-thousand-line flight project")
    print("Used very high required reliability as the flight proxy and assumed a "
          f"{FLIGHT_CAP:,} staff-month cap. Compared {len(setups)} setups from "
          f"those projects using project {reference}'s requirements.")
    print(f"{len(feasible)} setups fit the cap after allowing for effort uncertainty.")
    if len(feasible):
        best = feasible[means[1, feasible].argmin()]
        print("Choose this setup for the lowest estimated defect count within the cap.")
        show_setup(setups.iloc[best], estimates[:, best], upper[:, best])
    else:
        best = upper[0].argmin()
        print("Hold budget approval. This setup comes closest to the cap.")
        show_setup(setups.iloc[best], estimates[:, best], upper[:, best])
    print("\nThe effort allowance uses the model's 90th percentile. Treat these estimates "
          "as planning guidance from historical associations. Flight approval still requires independent verification.")


if __name__ == "__main__":
    main()
