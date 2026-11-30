"""Choose NASA93 setups with a limited number of historical outcome lookups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


LOOKUP_LIMIT = 24
FLIGHT_KLOC = 25
EFFORT_CAP = 300
SETUP = {
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "tool": "tool support",
}
LEVELS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
          "vh": "very high", "xh": "extra high"}
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"


def load_archive():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    archive = pd.read_csv(path, skipinitialspace=True)
    for name in archive.select_dtypes(include="object"):
        archive[name] = archive[name].str.strip()
    archive = archive.replace("?", np.nan).set_index("idX")
    for name in archive:
        if name[0].isupper():
            archive[name] = pd.to_numeric(archive[name])
    return archive


def encoder(columns):
    numbers = [name for name in columns if name[0].isupper()]
    symbols = [name for name in columns if not name[0].isupper()]
    return ColumnTransformer([
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), symbols),
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
    ])


def compromise(values, reviewed):
    """Distance from favorable outcomes, giving each objective equal weight."""
    low, high = reviewed.min(), reviewed.max()
    scaled = (values - low) / (high - low).replace(0, 1)
    for name in values:
        if name.endswith("+"):
            scaled[name] = 1 - scaled[name]
    return scaled.clip(lower=0).pow(2).mean(axis=1).pow(0.5)


def review_files(features, lookup):
    x = encoder(features.columns).fit_transform(features)
    distances = pd.DataFrame(pairwise_distances(x), index=features.index, columns=features.index)
    reviewed = pd.DataFrame()
    flight = features.index[features["rely"].eq("vh")]
    remaining = features.index
    for step in range(min(LOOKUP_LIMIT, len(features))):
        if reviewed.empty:
            choice = distances.mean(axis=1).idxmin()
        else:
            novelty = distances.loc[remaining, reviewed.index].min(axis=1)
            flight_pool = remaining.intersection(flight)
            if step % 4 == 1 and len(flight_pool):
                choice = novelty.loc[flight_pool].idxmax()
            elif step < 8 or step % 2 == 0:
                choice = novelty.idxmax()
            else:
                known = np.log1p(reviewed.dropna())
                if len(known) < 2:
                    choice = novelty.idxmax()
                else:
                    model = Ridge(alpha=5).fit(x[features.index.get_indexer(known.index)], known)
                    predictions = pd.DataFrame(
                        model.predict(x[features.index.get_indexer(remaining)]),
                        index=remaining, columns=known.columns,
                    )
                    choice = compromise(predictions, known).idxmin()
        reviewed = pd.concat([reviewed, lookup([choice])])
        remaining = remaining.drop(choice)
    return reviewed


def describe_setup(row):
    return ", ".join(f"{LEVELS.get(row[name], row[name])} {label}"
                     for name, label in SETUP.items())


def report_flight(features, reviewed):
    print("\n2. Fewest defects within the flight budget")
    print(f"Planning case assumes {FLIGHT_KLOC} thousand lines of code and a "
          f"{EFFORT_CAP} staff-month cap. Very high required reliability is the flight proxy.")
    context = features.loc[features["rely"].eq("vh")]
    options = context[list(SETUP)].dropna().drop_duplicates()
    training = reviewed[[SIZE, EFFORT, DEFECTS]].dropna()
    if options.empty or training.empty:
        print("The reviewed archive and project ratings provide too little evidence to rank setups.")
        return
    predictors = features.loc[training.index].assign(**{SIZE: np.log1p(training[SIZE])})
    model = make_pipeline(encoder(predictors.columns), Ridge(alpha=5))
    model.fit(predictors, np.log1p(training[[EFFORT, DEFECTS]]))

    estimates = []
    for _, setup in options.iterrows():
        # Compare each setup at the same size and across the same project conditions.
        scenarios = context.assign(**setup.to_dict(), **{SIZE: np.log1p(FLIGHT_KLOC)})
        predictions = np.expm1(model.predict(scenarios)).clip(min=0)
        estimates.append(predictions.mean(axis=0))
    estimates = pd.DataFrame(estimates, index=options.index, columns=[EFFORT, DEFECTS])
    feasible = estimates.loc[estimates[EFFORT].le(EFFORT_CAP)]
    if feasible.empty:
        best = estimates[EFFORT].idxmin()
        print("No observed setup has estimated effort within the cap. "
              "The lowest-effort option is shown for comparison.")
    else:
        best = feasible.sort_values([DEFECTS, EFFORT]).index[0]
        print(f"{len(feasible)} of {len(options)} observed setups fit the cap on estimated effort.")
    effort, defects = estimates.loc[best]
    print(f"Setup — {describe_setup(options.loc[best])}.")
    print(f"Model estimate at that scope is {effort:,.0f} staff-months and {defects:,.0f} defects.")
    print(f"The model used {len(training)} reviewed files with complete outcomes. "
          "The archive has no explicit flight marker. Historical associations give a "
          "planning estimate, with uncertainty in both cost and defects.")


def main():
    archive = load_archive()
    features = archive.loc[:, [name for name in archive if not name.endswith(("+", "-", "X"))]]
    objectives = [name for name in archive if name.endswith(("+", "-"))]

    # The CSV bundles outcomes with the catalog. Access through lookup simulates
    # opening a project file and exposes all three outcomes at once.
    def lookup(ids):
        return archive.loc[ids, objectives]

    reviewed = review_files(features, lookup)
    print("1. Best overall result with limited file review")
    print(f"Opened {len(reviewed)} of {len(features)} historical project files. "
          "The search spread reviews across different project ratings and followed up "
          "on promising results.")
    complete = reviewed.dropna()
    if complete.empty:
        print("No reviewed file has all three outcomes.")
    else:
        outcomes = np.log1p(complete)
        winner = compromise(outcomes, outcomes).idxmin()
        size, effort, defects = complete.loc[winner, [SIZE, EFFORT, DEFECTS]]
        print(f"Best balance among reviewed files was project {winner} at {size:g} thousand "
              f"lines of code, {effort:g} staff-months, and {defects:,.0f} defects.")
        print(f"Setup — {describe_setup(features.loc[winner])}.")
        print("The ranking gives equal weight to delivering more code, using less effort, "
              "and recording fewer defects, comparing proportional differences.")
    report_flight(features, reviewed)


if __name__ == "__main__":
    main()
