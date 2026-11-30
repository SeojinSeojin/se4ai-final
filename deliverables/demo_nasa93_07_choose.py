"""Rank NASA93 project setups using a simulated archive review budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
SETUP = dict(team="team cohesion", pmat="process maturity",
             acap="analyst capability", pcap="programmer capability",
             tool="tool support")
LEVEL = dict(vl="very low", l="low", n="nominal", h="high",
             vh="very high", xh="extra high")
REVIEW_LIMIT = 20
FLIGHT_SIZE = 25
EFFORT_CAP = 300


def read_archive():
    folder = Path(__file__).resolve().parent
    path = folder / "data" / "nasa93dem.csv"
    if not path.is_file():
        path = folder.parent / "data" / "nasa93dem.csv"
    archive = pd.read_csv(path, dtype=str).apply(lambda col: col.str.strip())
    archive = archive.replace("?", np.nan)
    for name in archive:
        if name[0].isupper() and not name.endswith("X"):
            archive[name] = pd.to_numeric(archive[name])
    return archive


def encode(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    return make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                       OneHotEncoder(handle_unknown="ignore")), symbolic),
    )


def score(values, reference):
    low = reference.min(axis=0)
    span = reference.max(axis=0) - low
    scaled = (values - low) / np.where(span > 0, span, 1)
    scaled[:, 0] = 1 - scaled[:, 0]
    return np.sqrt(np.mean(np.maximum(scaled, 0) ** 2, axis=1))


def review(features, lookup):
    x = encode(features).fit_transform(features)
    distances = pairwise_distances(x)
    labels = []
    reviewed = []
    for step in range(min(REVIEW_LIMIT, len(features))):
        remaining = np.setdiff1d(np.arange(len(features)), reviewed)
        if not reviewed:
            choice = distances.mean(axis=1).argmin()
        else:
            novelty = distances[np.ix_(remaining, reviewed)].min(axis=1)
            choice = remaining[novelty.argmax()]
            if step % 4 == 1:
                flight_positions = features.iloc[remaining]["rely"].eq("vh").to_numpy()
                if flight_positions.any():
                    choice = remaining[flight_positions][novelty[flight_positions].argmax()]
            elif step >= 8 and step % 2 == 1:
                targets = np.log1p(np.asarray(labels))
                complete = np.isfinite(targets).all(axis=1)
                if complete.sum() >= 2:
                    known = targets[complete]
                    model = Ridge(alpha=5).fit(x[np.asarray(reviewed)[complete]], known)
                    choice = remaining[score(model.predict(x[remaining]), known).argmin()]
        reviewed.append(choice)
        labels.append(lookup(choice))
    return pd.DataFrame(labels, index=reviewed, columns=[SIZE, EFFORT, DEFECTS])


def describe(row):
    return ", ".join(f"{LEVEL.get(row[name], row[name])} {label}"
                     for name, label in SETUP.items())


def flight_estimate(features, reviewed):
    print("\n2. Fewest defects within the flight budget")
    print(f"Planning assumptions are {FLIGHT_SIZE} thousand lines of code and a cap of "
          f"{EFFORT_CAP} staff-months. Very high required reliability serves as the flight proxy.")
    context = features.loc[features["rely"].eq("vh")]
    options = context[list(SETUP)].dropna().drop_duplicates()
    if options.empty or reviewed.empty:
        print("The archive has too little evidence to estimate a flight setup.")
        return

    training = features.loc[reviewed.index].assign(**{SIZE: np.log1p(reviewed[SIZE])})
    model = make_pipeline(encode(training), Ridge(alpha=5))
    model.fit(training, np.log1p(reviewed[[EFFORT, DEFECTS]]))

    estimates = []
    for _, setup in options.iterrows():
        scenarios = context.assign(**setup.to_dict(), **{SIZE: np.log1p(FLIGHT_SIZE)})
        estimates.append(np.expm1(model.predict(scenarios)).clip(min=0).mean(axis=0))
    estimates = pd.DataFrame(estimates, index=options.index, columns=[EFFORT, DEFECTS])
    feasible = estimates.loc[estimates[EFFORT].le(EFFORT_CAP)]
    if feasible.empty:
        print("Every candidate exceeds the estimated budget. Here is the lowest-effort setup.")
        winner = estimates[EFFORT].idxmin()
    else:
        winner = feasible.sort_values([DEFECTS, EFFORT]).index[0]
        print(f"{len(feasible)} of {len(options)} setups observed in very-high-reliability "
              "projects fit the estimated budget.")
    effort, defects = estimates.loc[winner]
    print(f"Choose {describe(options.loc[winner])}." if not feasible.empty
          else f"Lowest-effort setup has {describe(options.loc[winner])}.")
    print(f"Estimated effort is {effort:,.0f} staff-months with {defects:,.0f} defects.")
    print(f"The model used {len(reviewed)} complete reviewed files and compared setups at "
          "the same scope across the same project conditions. The predictions are uncertain "
          "and describe historical associations.")


def main():
    archive = read_archive()
    features = archive.loc[:, [name for name in archive if not name.endswith(("X", "+", "-"))]]

    def lookup(position):
        # The CSV bundles the catalog and outcomes. A review reveals one row's outcomes.
        return archive.loc[position, [SIZE, EFFORT, DEFECTS]].to_numpy(dtype=float)

    reviewed = review(features, lookup)
    print("1. Best overall setup from a limited archive review")
    print(f"Reviewed {len(reviewed)} of {len(archive)} project files in a simulated search "
          "that sampled varied project conditions and followed promising leads.")
    complete = reviewed.dropna()
    if complete.empty:
        print("None of the reviewed files had all three outcomes.")
    else:
        values = np.log1p(complete.to_numpy())
        winner = complete.index[score(values, values).argmin()]
        size, effort, defects = complete.loc[winner]
        print(f"Project {archive.loc[winner, 'idX']} had the best balance among reviewed files. "
              f"It delivered {size:g} thousand lines of code in {effort:g} staff-months "
              f"with {defects:,.0f} defects.")
        print(f"Its setup had {describe(features.loc[winner])}.")
        print("The ranking weights more code, less effort, and fewer defects equally "
              "on a logarithmic scale.")
    flight_estimate(features, complete)


if __name__ == "__main__":
    main()
