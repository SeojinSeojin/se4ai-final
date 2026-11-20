"""Choose NASA software project setups with a limited outcome lookup budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, pairwise_distances
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
FIT_FILES, CHECK_FILES = 24, 12
PLAN = {
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "resl": "Early architecture risk resolution",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Staff continuity",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "sced": "Schedule rating",
}
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high")


def read_columns(columns, rows=None):
    selected = None if rows is None else {int(row) + 1 for row in rows}
    skip = None if selected is None else lambda line: line != 0 and line not in selected
    data = pd.read_csv(DATA, usecols=columns, dtype=str, skipinitialspace=True,
                       skiprows=skip)
    if rows is not None:
        data.index = sorted(rows)
        data = data.loc[rows]
    for name in data:
        values = data[name].str.strip().replace("?", np.nan)
        data[name] = pd.to_numeric(values) if name[0].isupper() else values
    return data


def encoder(columns):
    numeric = [name for name in columns if name[0].isupper()]
    symbolic = [name for name in columns if not name[0].isupper()]
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="constant",
                                                 fill_value="unknown"),
                                   OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])


def sample_files(inputs, rng):
    # Keep identical descriptor profiles together across training and checking.
    groups = inputs.fillna("?").astype(str).agg("|".join, axis=1)
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)
    pool, check_pool = next(split.split(inputs, groups=groups))
    check = rng.choice(check_pool, CHECK_FILES, replace=False)

    # Cover distinct projects before spending more lookups on similar profiles.
    distances = pairwise_distances(encoder(inputs.columns).fit_transform(
        inputs.iloc[pool]), metric="euclidean")
    selected = [int(rng.integers(len(pool)))]
    nearest = distances[selected[0]].copy()
    while len(selected) < FIT_FILES:
        nearest[selected] = -1
        selected.append(int(np.argmax(nearest)))
        nearest = np.minimum(nearest, distances[selected[-1]])
    return pool[selected], check


def fit(inputs, outcomes):
    model = make_pipeline(encoder(inputs.columns), Ridge(alpha=4, solver="lsqr"))
    return model.fit(inputs.loc[outcomes.index], np.log1p(outcomes))


def predict(model, inputs, columns):
    values = np.expm1(model.predict(inputs)).clip(min=0)
    return pd.DataFrame(values, index=inputs.index, columns=columns)


def show_plan(row):
    for name, label in PLAN.items():
        value = row[name]
        print(f"  {label}: {RATINGS.get(value, value) if pd.notna(value) else 'unknown'}")


def main():
    headers = pd.read_csv(DATA, nrows=0).columns
    goals = [name for name in headers if name.endswith(("+", "-"))]
    features = [name for name in headers if not name.endswith(("+", "-", "X"))]
    inputs = read_columns(features)
    training_rows, check_rows = sample_files(inputs, np.random.default_rng(7))
    training = read_columns(goals, training_rows).dropna()
    check = read_columns(goals, check_rows).dropna()
    print(f"Historical outcome lookups: {len(training_rows)} for modeling and "
          f"{len(check_rows)} for checking, {len(training_rows) + len(check_rows)} "
          f"of {len(inputs)} project files total. The CSV simulates file lookups "
          "using project descriptors available up front.")

    overall = fit(inputs, training)
    profiles = inputs.drop_duplicates()
    forecasts = predict(overall, profiles, goals)
    # Give each MOOT objective equal weight by averaging its percentile rank.
    ranks = pd.DataFrame({
        name: forecasts[name].rank(pct=True, ascending=name.endswith("+"))
        for name in goals
    })
    winner = ranks.mean(axis=1).idxmax()
    estimate = forecasts.loc[winner]
    errors = mean_absolute_error(check, predict(overall, inputs.loc[check.index], goals),
                                 multioutput="raw_values")
    print("\n1. Best all-around historical setup")
    print("I gave equal weight to delivering more code, using fewer staff-months "
          "and recording fewer defects. This setup ranked first across those goals.")
    show_plan(profiles.loc[winner])
    print(f"  Model estimate for the full profile: {estimate[SIZE]:,.1f} thousand "
          f"lines, {estimate[EFFORT]:,.0f} staff-months, {estimate[DEFECTS]:,.0f} defects.")
    print(f"  Average misses on the separate check: {errors[goals.index(SIZE)]:,.1f} "
          f"thousand lines, {errors[goals.index(EFFORT)]:,.0f} staff-months and "
          f"{errors[goals.index(DEFECTS)]:,.0f} defects.")

    print("\n2. Fewest defects within a flight-project budget")
    print("I used very high required reliability as the flight planning assumption. "
          "The archive does not identify flight projects.")
    critical = training.loc[inputs.loc[training.index, "rely"].eq("vh")]
    if critical.empty:
        print("No very-high-reliability outcomes were available in the lookup "
              "sample to set a size or budget.")
        return
    size = critical[SIZE].median()
    budget = critical[EFFORT].median()
    reference = (critical[SIZE] - size).abs().idxmin()
    # Keep project conditions fixed and vary only historically observed plans.
    plans = profiles[list(PLAN)].dropna().drop_duplicates()
    candidates = pd.DataFrame([inputs.loc[reference]] * len(plans), index=plans.index)
    candidates[list(PLAN)] = plans
    log_size = "LogSize"
    cost_goals = [EFFORT, DEFECTS]
    observed = inputs.join(np.log1p(pd.concat([training, check])[SIZE]).rename(log_size))
    flight = fit(observed, training[cost_goals])
    candidates[log_size] = np.log1p(size)
    projected = predict(flight, candidates, cost_goals)
    checked = predict(flight, observed.loc[check.index], cost_goals)
    effort_reserve = max(0, (check[EFFORT] - checked[EFFORT]).quantile(0.8))
    projected["planned effort"] = projected[EFFORT] + effort_reserve
    feasible = projected[projected["planned effort"] <= budget]
    print(f"  Assumed scope: {size:,.1f} thousand lines. Provisional cap: "
          f"{budget:,.0f} staff-months. Both are medians from {len(critical)} "
          "reviewed very-high-reliability projects.")
    print(f"  I held scope and project conditions fixed across {len(plans)} observed "
          f"team and process setups, and allowed {effort_reserve:,.0f} extra "
          "staff-months based on the 80th percentile of check-sample effort errors.")
    if feasible.empty:
        print("  No setup fits the cap with that reserve. The least costly setup "
              "with the reserve is shown for comparison.")
        winner = projected["planned effort"].idxmin()
    else:
        winner = feasible.sort_values([DEFECTS, "planned effort"]).index[0]
        print("  Recommended setup for the fewest estimated defects within the cap:")
    show_plan(candidates.loc[winner])
    estimate = projected.loc[winner]
    print(f"  Model estimate: {estimate[DEFECTS]:,.0f} defects and "
          f"{estimate[EFFORT]:,.0f} staff-months "
          f"({estimate['planned effort']:,.0f} including reserve).")
    defect_error = median_absolute_error(check[DEFECTS], checked[DEFECTS])
    print(f"  The median miss in the separate check was {defect_error:,.0f} "
          "defects across projects of all reliability ratings.")
    print("  These are estimates from historical associations. The check sample "
          "is small, so the reserve is a planning allowance and the defect "
          "estimate cannot establish flight readiness.")


if __name__ == "__main__":
    main()
