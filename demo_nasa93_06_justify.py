"""Explain an effort estimate and a budget decision using NASA93 history."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LABELS = {
    SIZE: "estimated code size",
    "prec": "previous experience with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "relative database size",
    "cplx": "software complexity",
    "ruse": "required reuse",
    "docu": "documentation requirements",
    "time": "execution time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite development support",
    "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "missing": "unreported",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str).apply(lambda column: column.str.strip())
    projects = projects.replace({"?": np.nan, "": np.nan})
    for name in projects:
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    return projects.dropna(subset=[EFFORT, DEFECTS])


def describe_rating(proposal, name):
    if name == SIZE:
        return f"{proposal[name]:g} thousand lines" if pd.notna(proposal[name]) else "unreported size"
    rating = proposal[name]
    return RATINGS.get(rating, rating)


def main():
    projects = read_projects()
    # The demo treats recorded size as a stand-in for an upfront size estimate.
    ratings = [name for name in projects if name[-1] not in "X+-" and name[0].islower()]
    features = projects[[SIZE, *ratings]].copy()
    features[SIZE] = np.log(features[SIZE].where(features[SIZE] > 0))
    features[ratings] = features[ratings].fillna("missing")
    history, held_out = train_test_split(projects, test_size=0.25, random_state=93)
    encoder = ColumnTransformer(
        [
            ("size", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), [SIZE]),
            ("ratings", OneHotEncoder(handle_unknown="ignore"), ratings),
        ],
        transformer_weights={"ratings": 1 / np.sqrt(2)},
        sparse_threshold=0,
    )
    past = encoder.fit_transform(features.loc[history.index])
    future = encoder.transform(features.loc[held_out.index])
    model = Ridge(alpha=10).fit(past, np.log1p(history[EFFORT]))
    estimates = np.expm1(model.predict(future))
    example = int(np.argmax(estimates))
    proposal = features.loc[held_out.index[example]].copy()
    proposal[SIZE] = held_out.iloc[example][SIZE]

    print("NASA93 budget review")
    print(f"Used {len(history)} historical projects and held back {len(held_out)} for checking.")
    print("The example is the held-back project with the highest estimated effort.")
    print("Its recorded code size stands in for an estimate supplied with the proposal.")
    print(f"Across held-back projects, estimates missed by {mean_absolute_error(held_out[EFFORT], estimates):,.0f}"
          " staff-months on average (absolute error).")

    reference = past.mean(axis=0)
    contributions = (future[example] - reference) * model.coef_
    rating_encoder = encoder.named_transformers_["ratings"]
    widths = [1, *(len(levels) for levels in rating_encoder.categories_)]
    # Sum the encoded contributions back into one contribution per input.
    effects = np.add.reduceat(contributions, np.cumsum([0, *widths[:-1]]))
    baseline = np.expm1(model.predict(reference.reshape(1, -1))[0])
    print(f"\n1. Why does proposal #{held_out.iloc[example]['idX']} look expensive?")
    print(f"  Estimated effort is {estimates[example]:,.0f} staff-months.")
    print(f"  The model's reference at the average historical inputs is {baseline:,.0f} staff-months.")
    for index in np.argsort(-np.abs(effects))[:4]:
        name = features.columns[index]
        # Change one input from the reference and convert back to staff-months.
        difference = abs((baseline + 1) * np.expm1(effects[index]))
        direction = "raises" if effects[index] > 0 else "lowers"
        print(f"  - {LABELS[name].capitalize()} ({describe_rating(proposal, name)}) "
              f"{direction} the model's estimate by about {difference:,.0f} staff-months on its own.")
    print("  Each figure starts from the same reference. The full estimate also includes")
    print("  the other ratings and the combined effect of changing several inputs at once.")
    print("  These are patterns the model learned from historical projects.")

    effort_limit = history[EFFORT].quantile(0.75)
    defect_limit = history[DEFECTS].quantile(0.75)
    neighbors = NearestNeighbors(n_neighbors=5, algorithm="brute").fit(past)
    distances, positions = neighbors.kneighbors(future[[example]])
    matches = history.iloc[positions[0]]
    high_effort = matches[EFFORT] > effort_limit
    high_defects = matches[DEFECTS] > defect_limit
    high_risk = high_effort | high_defects
    reject = estimates[example] > effort_limit and high_risk.sum() >= 3
    print("\n2. Which past projects support the budget decision?")
    recommendation = "Reject as submitted" if reject else "Keep under review"
    print(f"  {recommendation}.")
    print(f"  For this demo, reject when predicted effort exceeds {effort_limit:,.0f} staff-months")
    print(f"  and at least three of the five closest projects exceeded either that effort")
    print(f"  level or {defect_limit:,.0f} recorded defects. The cutoffs mark the upper quarter")
    print("  of historical outcomes for each measure.")
    print(f"  {high_risk.sum()} of the five exceeded at least one cutoff, and "
          f"{(high_effort & high_defects).sum()} exceeded both.")
    print("  The table shows actual outcomes in order of similarity. A lower distance")
    print("  means a closer match in code size and project ratings.")
    print(f"  {'Project':>7}  {'Size (KLOC)':>11}  {'Staff-months':>12}  {'Defects':>8}  {'Distance':>8}")
    for (_, match), distance in zip(matches.iterrows(), distances[0]):
        print(f"  {match['idX']:>7}  {match[SIZE]:>11,.1f}  {match[EFFORT]:>12,.1f}"
              f"  {match[DEFECTS]:>8,.0f}  {distance:>8.2f}")


if __name__ == "__main__":
    main()
