"""Choose NASA93 project precedents with a limited outcome-review budget."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
REVIEW_LIMIT = 24
RATINGS = {
    "prec": "familiarity with similar projects", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability", "data": "database size",
    "cplx": "product complexity", "ruse": "required reuse", "docu": "documentation",
    "time": "runtime constraint", "stor": "memory constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "staff continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "tool support",
    "site": "multisite development", "sced": "schedule constraint",
}
LEVELS = dict(zip("vl l n h vh xh".split(),
                  ["very low", "low", "nominal", "high", "very high", "extra high"]))


def read_columns(columns, rows=None):
    options = {}
    if rows is not None:
        lines = set(rows + 1)
        options["skiprows"] = lambda line: line != 0 and line not in lines
    frame = pd.read_csv(DATA, usecols=columns, dtype=str, **options)
    if rows is not None:
        frame.index = rows
    for name in frame:
        values = frame[name].str.strip().replace("?", np.nan)
        frame[name] = pd.to_numeric(values) if name[0].isupper() else values
    return frame


def distance_to_best(outcomes, reviewed, goals):
    # Scale each goal on reviewed projects and give each equal weight.
    low, high = reviewed[goals].min(), reviewed[goals].max()
    span = high - low
    scaled = (outcomes[goals] - low) / span.replace(0, 1)
    for goal in goals:
        if span[goal] == 0:
            scaled[goal] = 1
        elif goal.endswith("-"):
            scaled[goal] = 1 - scaled[goal]
    return np.sqrt(((1 - scaled.clip(0, 1)) ** 2).mean(axis=1))


def make_model():
    transform = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"),
         make_column_selector(dtype_include=np.number)),
        ("ratings", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                                  OneHotEncoder(handle_unknown="ignore")),
         make_column_selector(dtype_exclude=np.number)),
    ])
    return make_pipeline(transform, RandomForestRegressor(
        n_estimators=64, min_samples_leaf=2, random_state=7))


def review_projects(features, goals, flight_rows):
    rng = np.random.default_rng(7)
    # Review the small flight-proxy pool so its comparison can use measured outcomes.
    remaining = features.index.difference(flight_rows)
    seed = rng.choice(remaining, size=8, replace=False)
    initial = np.sort(np.union1d(flight_rows, seed))
    reviewed = read_columns([EFFORT, DEFECTS], initial)
    model = make_model()
    rounds = 0
    while len(reviewed) < REVIEW_LIMIT:
        known = reviewed.join(features[SIZE]).dropna(subset=goals)
        if known.empty:
            break
        pool = features.index.difference(reviewed.index)
        if pool.empty:
            break
        model.fit(features.loc[known.index], np.log1p(known[[EFFORT, DEFECTS]]))
        predicted = pd.DataFrame(np.expm1(model.predict(features.loc[pool])),
                                 index=pool, columns=[EFFORT, DEFECTS])
        pick = distance_to_best(predicted.join(features[SIZE]), known, goals).dropna()
        if pick.empty:
            break
        next_rows = np.sort(pick.nsmallest(min(2, REVIEW_LIMIT - len(reviewed))).index)
        reviewed = pd.concat([reviewed, read_columns([EFFORT, DEFECTS], next_rows)])
        rounds += 1
    return reviewed.join(features[SIZE]).dropna(subset=goals), len(reviewed), rounds


def show_setup(features, row):
    core = "team pmat resl acap pcap pcon apex plex ltex tool site sced prec flex".split()
    for title, names in [("Team and process", core),
                         ("Project conditions", [name for name in RATINGS if name not in core])]:
        ratings = features.loc[row, names]
        description = ", ".join(f"{RATINGS[name]} {LEVELS.get(value, value)}"
                                for name, value in ratings.dropna().items())
        print(f"  {title} — {description}.")


def flight_choice(features, reviewed, flight_rows, target_size, budget):
    print("\n2. New flight project")
    print(f"  Planning size — {target_size:g} thousand lines of code. Very high required "
          "reliability is the flight proxy because the archive has no flight label.")
    candidates = reviewed.loc[reviewed.index.intersection(flight_rows)].copy()
    candidates = candidates[candidates[SIZE].between(target_size / 3, target_size * 3)]
    if candidates.empty:
        print("  No reviewed very-high-reliability projects within a factor of three of this size.")
        return

    # Compare the same delivery size using each precedent's observed per-KLOC rates.
    candidates[[EFFORT, DEFECTS]] = candidates[[EFFORT, DEFECTS]].mul(
        target_size / candidates[SIZE], axis=0)
    if budget is None:
        budget = candidates[EFFORT].median()
        basis = "median size-adjusted effort of comparable precedents"
    else:
        basis = "supplied cap"
    eligible = candidates[candidates[EFFORT] <= budget]
    print(f"  Budget cap — {budget:,.1f} staff-months ({basis}). "
          f"{len(eligible)} of {len(candidates)} comparable precedents fit.")
    if eligible.empty:
        print(f"  No setup fits. The lowest projected effort is "
              f"{candidates[EFFORT].min():,.1f} staff-months.")
        return
    row = eligible.sort_values([DEFECTS, EFFORT]).index[0]
    print(f"  Use the setup on CSV line {row + 2}. At the planning size it projects "
          f"{eligible.at[row, DEFECTS]:,.0f} defects and "
          f"{eligible.at[row, EFFORT]:,.1f} staff-months.")
    show_setup(features, row)
    print(f"  The precedent delivered {reviewed.at[row, SIZE]:g} thousand lines in "
          f"{reviewed.at[row, EFFORT]:,.1f} staff-months with "
          f"{reviewed.at[row, DEFECTS]:,.0f} defects. The projection assumes the same "
          "effort and defects per thousand lines, so budget and defect forecasts remain uncertain.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=float, help="flight project size in thousands of lines")
    parser.add_argument("--budget", type=float, help="flight project effort cap in staff-months")
    args = parser.parse_args()
    for name, value in vars(args).items():
        if value is not None and (not np.isfinite(value) or value <= 0):
            parser.error(f"--{name} must be a finite positive number")

    headers = pd.read_csv(DATA, nrows=0).columns
    goals = [name for name in headers if name.endswith(("+", "-"))]
    inputs = [name for name in headers if not name.endswith(("X", "+", "-"))]
    features = read_columns([*inputs, SIZE])
    reliability = features.index[features["rely"].eq("vh") & features[SIZE].gt(0)]
    target_size = args.size if args.size is not None else features.loc[reliability, SIZE].median()
    reviewed, lookups, rounds = review_projects(features, goals, reliability)

    print(f"Outcome files reviewed — {lookups} of {len(features)} project records "
          f"({lookups / len(features):.0%}). The search started with "
          f"{len(reliability)} very-high-reliability records and 8 randomly chosen others. "
          f"A model guided {rounds} further batches using the outcomes already reviewed.")
    print("\n1. Best overall setup found in the review")
    row = distance_to_best(reviewed, reviewed, goals).idxmin()
    print(f"  Use CSV line {row + 2} as the overall precedent. It delivered "
          f"{reviewed.at[row, SIZE]:g} thousand lines in {reviewed.at[row, EFFORT]:,.1f} "
          f"staff-months with {reviewed.at[row, DEFECTS]:,.0f} defects.")
    print("  The ranking gives equal weight to delivering more code, using fewer "
          "staff-months, and having fewer defects, each scaled to the reviewed range. "
          "A limited review can miss better projects, and historical comparisons "
          "cannot establish which choices caused the results.")
    show_setup(features, row)
    flight_choice(features, reviewed, reliability, target_size, args.budget)


if __name__ == "__main__":
    main()
