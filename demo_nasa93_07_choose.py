"""Choose NASA software setups with a small number of historical outcome lookups."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from demo_nasa93_01_remember import DRIVERS, LEVELS, NASA_DATA, OUTCOMES, load_customers
from demo_nasa93_04_flow import estimate


SETUP = ["team", "pmat", "acap", "pcap", "tool"]
LABELS = {"team": "team cohesion", **DRIVERS}
SIZE, EFFORT, DEFECTS = OUTCOMES
TARGETS = [EFFORT, DEFECTS]
SEED_FILES = 12
FOLLOW_UP_ROUNDS = 4


def balanced_rank(profiles, forecasts):
    goals = forecasts.assign(Kloc=profiles[SIZE])[OUTCOMES].mul([1, -1, -1])
    return -(1 - goals.rank(pct=True)).pow(2).mean(axis=1)


def forecasts(model, encoder, profiles):
    values = np.expm1(model.predict(encoder.transform(profiles))).clip(0)
    return pd.DataFrame(values, index=profiles.index, columns=TARGETS)


def learn(profiles, flight, scope, look_up):
    encoder = ColumnTransformer([
        ("scope", FunctionTransformer(np.log2), [SIZE]),
        ("ratings", OneHotEncoder(handle_unknown="ignore"), SETUP + ["rely"]),
    ])
    features = encoder.fit_transform(profiles)
    distances = pd.DataFrame(pairwise_distances(features), index=profiles.index,
                             columns=profiles.index)
    # Spread the first lookups across different sizes and ratings.
    seed = [np.log2(flight[SIZE] / scope).abs().idxmin()]
    while len(seed) < min(SEED_FILES, len(profiles)):
        seed.append(distances[seed].min(axis=1).drop(seed).idxmax())

    known = look_up(seed)
    for round_no in range(FOLLOW_UP_ROUNDS + 1):
        complete = known.dropna()
        model = Ridge(alpha=1).fit(
            encoder.transform(profiles.loc[complete.index]), np.log1p(complete)
        )
        remaining = profiles.drop(index=known.index)
        if round_no == FOLLOW_UP_ROUNDS or remaining.empty:
            break
        predicted = forecasts(model, encoder, remaining)
        best = balanced_rank(remaining, predicted).idxmax()
        # Also inspect comparable very-high-reliability projects with promising setups.
        unreviewed_flight = flight.drop(index=known.index.union([best]), errors="ignore")
        batch = [best]
        if not unreviewed_flight.empty:
            at_scope = forecasts(model, encoder, unreviewed_flight.assign(Kloc=scope))
            batch.append(at_scope[DEFECTS].idxmin())
        known = pd.concat([known, look_up(batch)])
    return model, encoder, known


def describe(profile):
    return ", ".join(f"{LABELS[field]} {LEVELS.get(profile[field], profile[field])}"
                     for field in SETUP)


def main():
    projects = load_customers(NASA_DATA)
    projects[OUTCOMES] = projects[OUTCOMES].apply(pd.to_numeric, errors="coerce")
    profiles = projects[[SIZE, *SETUP, "rely"]].loc[projects[SIZE].gt(0)].copy()
    for field in SETUP + ["rely"]:
        profiles[field] = profiles[field].str.strip().replace("?", np.nan).fillna("Unknown")

    # The archive has no flight flag, planned size, or approved budget.
    very_high = profiles.loc[profiles["rely"].eq("vh")]
    scope = very_high[SIZE].median()
    comparable = very_high.loc[very_high[SIZE].between(scope / 2, scope * 2)]
    model, encoder, known = learn(
        profiles, comparable, scope, lambda rows: projects.loc[rows, TARGETS]
    )

    predicted = forecasts(model, encoder, profiles)
    winner = balanced_rank(profiles, predicted).idxmax()
    result = predicted.loc[winner]
    print("Which team and process setup has the best overall results?")
    print(f"  In the archive replay, we looked up effort and defects for {len(known)} of {len(projects)} projects.")
    print("  First we sampled different sizes and ratings, then checked promising projects.")
    print("  We gave equal weight to delivering more code, using fewer staff-months, "
          "and reporting fewer defects.")
    print("  The ranking favors profiles that do well across all three measures.")
    print(f"  Best-ranked historical profile, from CSV row {winner} "
          "(counting the header as row 1).")
    print(f"  {describe(profiles.loc[winner]).capitalize()}.")
    print(f"  At {profiles.at[winner, SIZE]:g} thousand lines, the model estimates "
          f"{result[EFFORT]:,.0f} staff-months and {result[DEFECTS]:,.0f} reported defects.")

    reliable = profiles.loc[known.index, "rely"].isin(["h", "vh"])
    benchmarks = known.loc[reliable].dropna(subset=[EFFORT])
    sizes = profiles.loc[benchmarks.index, [SIZE]].to_numpy()
    baseline = LinearRegression().fit(np.log(sizes), np.log1p(benchmarks[[EFFORT]]))
    cap = estimate(baseline, [scope])[0, 0]
    candidates = comparable.drop_duplicates(SETUP).assign(Kloc=scope)
    flight_forecasts = forecasts(model, encoder, candidates)
    affordable = flight_forecasts.loc[flight_forecasts[EFFORT].le(cap)]

    print("\nWhich setup keeps defects lowest for the new flight project?")
    print(f"  We assumed very high required reliability and {scope:g} thousand lines, "
          "the median size at that reliability rating.")
    print(f"  With no approved budget supplied, we used {cap:,.0f} staff-months, "
          f"the typical effort at that size estimated from {len(benchmarks)} opened files "
          "with high or very high required reliability.")
    print(f"  Compared {len(candidates)} setups used at very high required reliability "
          "on projects between half and twice that size.")
    if affordable.empty:
        print("  None of the compared setups fits the assumed budget.")
        chosen = flight_forecasts[EFFORT].idxmin()
        print("  The lowest-effort option for budget review is:")
    else:
        chosen = affordable[DEFECTS].idxmin()
        print("  The lowest estimated defect count within budget comes from:")
    print(f"  {describe(candidates.loc[chosen]).capitalize()}.")
    result = flight_forecasts.loc[chosen]
    print(f"  Estimated {result[DEFECTS]:,.0f} reported defects and "
          f"{result[EFFORT]:,.0f} staff-months "
          f"({abs(cap - result[EFFORT]):,.0f} {'under' if chosen in affordable.index else 'over'} "
          "the assumed budget).")
    print("  Treat this as a planning estimate. Flight status is unrecorded, and "
          "historical reported defects cannot establish flight readiness.")


if __name__ == "__main__":
    main()
