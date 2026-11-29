"""Choose NASA project precedents with a limited budget for outcome lookups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LOOKUP_LIMIT = 24
FLIGHT_SIZE = 100
LEVELS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
          "vh": "very high", "xh": "extra high"}
SETUP = {"team": "team cohesion", "pmat": "process maturity",
         "resl": "architecture and risk resolution", "acap": "analyst capability",
         "pcap": "programmer capability", "tool": "software tool support"}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def encode(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    return ColumnTransformer([
        ("numeric", MinMaxScaler(), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ]).fit_transform(features)


def balance_distance(values, reference):
    """Distance from the best observed combination of the three goals."""
    low, high = reference.min(axis=0), reference.max(axis=0)
    span = np.where(high > low, high - low, 1)
    scaled = np.clip((values - low) / span, 0, 1)
    scaled[:, 0] = 1 - scaled[:, 0]  # More delivered code is preferred.
    return np.sqrt(np.mean(scaled ** 2, axis=1))


def flight_estimates(outcomes):
    return outcomes[[EFFORT, DEFECTS]].div(outcomes[SIZE], axis=0) * FLIGHT_SIZE


def select_projects(projects, features):
    rng = np.random.default_rng(7)
    # Very high required reliability is the available proxy for critical flight work.
    flight = projects["rely"].eq("vh")
    seed = np.concatenate([
        rng.permutation(projects.index[flight])[:4],
        rng.permutation(projects.index[~flight])[:4],
    ])
    queried = set()
    observed = pd.DataFrame(columns=[SIZE, EFFORT, DEFECTS], dtype=float)

    def open_files(rows):
        nonlocal observed
        queried.update(rows)
        outcomes = projects.loc[rows, [SIZE, EFFORT, DEFECTS]].dropna()
        outcomes = outcomes[outcomes[SIZE] > 0]
        observed = pd.concat([observed, outcomes])

    open_files(seed)
    model = RandomForestRegressor(n_estimators=120, min_samples_leaf=2,
                                  random_state=7)
    for step in range(min(LOOKUP_LIMIT, len(projects)) - len(queried)):
        remaining = projects.index[~projects.index.isin(queried)].to_numpy()
        if observed.empty:
            open_files(remaining[:1])
            continue
        goals = np.log1p(observed.to_numpy())
        rates = np.log1p(flight_estimates(observed).to_numpy())
        model.fit(features[observed.index], np.column_stack([goals, rates]))
        flight_candidates = remaining[flight.loc[remaining].to_numpy()]
        if step % 4 == 0 and len(flight_candidates):
            estimates = model.predict(features[flight_candidates])[:, 3:]
            best = np.argmin(estimates[:, 0] + estimates[:, 1])
            open_files(flight_candidates[[best]])
        else:
            predictions = model.predict(features[remaining])[:, :3]
            best = np.argmin(balance_distance(predictions, goals))
            open_files(remaining[[best]])
    return observed, len(queried)


def describe_setup(projects, row):
    print(f"  Historical project {projects.at[row, 'idX']}")
    for name, label in SETUP.items():
        value = projects.at[row, name]
        print(f"  {label.capitalize()} — {LEVELS.get(value, 'unrecorded' if pd.isna(value) else value)}")


def main():
    projects = load_projects()
    features = projects[[name for name in projects if not name.endswith(("+", "-", "X"))]]
    observed, count = select_projects(projects, encode(features))
    print(f"Opened {count} of {len(projects)} historical project files for their results "
          f"({len(observed)} usable). The model used project descriptions to prioritize "
          "which files to open in this replay.")

    print("\nBest overall team and process setup")
    if observed.empty:
        print("No usable outcomes were found within the lookup limit.")
        return
    goals = np.log1p(observed.to_numpy())
    row = observed.index[np.argmin(balance_distance(goals, goals))]
    size, effort, defects = observed.loc[row]
    describe_setup(projects, row)
    print(f"  Delivered {size:,.1f} thousand lines of code in {effort:,.1f} staff-months "
          f"with {defects:,.0f} defects.")
    print("  Best balance among the files opened, giving equal weight to more code, "
          "less effort and fewer defects on a normalized logarithmic scale.")

    print("\nFewest defects within budget for critical flight software")
    flight = projects.loc[observed.index, "rely"].eq("vh")
    comparable = observed[flight & observed[SIZE].between(FLIGHT_SIZE / 2.5, FLIGHT_SIZE * 2.5)]
    if comparable.empty:
        print("  No usable projects of comparable size and very high required reliability "
              "were found within the lookup limit.")
        return
    estimates = flight_estimates(comparable)
    cap = estimates[EFFORT].median()
    affordable = estimates[estimates[EFFORT] <= cap]
    row = affordable.sort_values([DEFECTS, EFFORT]).index[0]
    print(f"  Assumed scope is {FLIGHT_SIZE:,} thousand lines of code. With no budget supplied, "
          f"the planning ceiling is {cap:,.1f} staff-months, the median size-adjusted effort "
          f"of {len(comparable)} opened projects with very high required reliability "
          "and 40–250 thousand lines of code.")
    describe_setup(projects, row)
    print(f"  At the assumed size, this precedent implies about {estimates.at[row, EFFORT]:,.1f} "
          f"staff-months and {estimates.at[row, DEFECTS]:,.0f} defects.")
    print("  Estimates scale the historical effort and defects in proportion to code size. "
          "Very high required reliability is a proxy for critical flight work. "
          "Historical comparisons cannot establish that a setup caused the outcome "
          "or guarantee reliability on the new project.")


if __name__ == "__main__":
    main()
