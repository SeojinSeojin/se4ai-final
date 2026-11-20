"""Find minimum-change plans for two historical NASA software examples."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import median_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


LEVERS = {
    "tool": "software tooling",
    "pmat": "process maturity",
    "apex": "application experience on the team",
    "plex": "platform experience on the team",
    "ltex": "language and tool experience on the team",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
RANK = {level: rank for rank, level in enumerate(LEVELS)}
SIZE = "Kloc+"


def load_data():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    data = pd.read_csv(path, dtype=str, skipinitialspace=True)
    for name in data:
        data[name] = data[name].str.strip().replace("?", np.nan)
        if name[0].isupper() and not name.endswith("X"):
            data[name] = pd.to_numeric(data[name], errors="raise")
    return data.dropna(subset=[SIZE, "Effort-", "Defects-"]).loc[lambda d: d[SIZE] > 0]


def fit_model(features, outcomes):
    features = features.assign(**{SIZE: np.log(features[SIZE])})
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                  OneHotEncoder(handle_unknown="ignore")), symbolic),
    ])
    return make_pipeline(preprocess, Ridge(alpha=3, solver="lsqr")).fit(
        features, np.log1p(outcomes)
    )


def predict(model, features):
    features = features.assign(**{SIZE: np.log(features[SIZE])})
    return np.maximum(0, np.expm1(model.predict(features)))


def find_plan(model, case, levels, outcome, target):
    # Use ratings seen in training and only allow rating improvements.
    if not case[list(LEVERS)].isin(RANK).all():
        return None
    baseline = case[list(LEVERS)].map(RANK).astype(int)
    options = [
        [case[name], *(level for level in supported if RANK[level] > baseline[name])]
        for name, supported in zip(LEVERS, levels)
    ]
    profiles = pd.DataFrame(product(*options), columns=list(LEVERS))
    steps = profiles.apply(lambda column: column.map(RANK)).subtract(baseline)
    allowed = steps.gt(0).any(axis=1)
    if not allowed.any():
        return None

    candidates = pd.DataFrame([case.to_dict()] * int(allowed.sum()),
                              index=profiles.index[allowed])
    candidates[list(LEVERS)] = profiles.loc[allowed]
    estimates = predict(model, candidates)
    scores = pd.DataFrame({
        "steps": steps.loc[allowed].sum(axis=1),
        "fields": steps.loc[allowed].gt(0).sum(axis=1),
        "estimate": estimates[:, outcome],
    })
    feasible = scores[scores["estimate"] <= target]
    if feasible.empty:
        return None
    best = feasible.sort_values(["steps", "fields", "estimate"]).iloc[0]
    return candidates.loc[best.name], estimates[candidates.index.get_loc(best.name)], int(best["steps"])


def report_case(title, outcome, unit, benchmark, model, examples, actual,
                predictions, targets, levels, ids):
    print(f"\n{title}")
    misses = (predictions[:, outcome] > targets) & (actual.iloc[:, outcome] > targets)
    # Prefer an example with an actionable plan, then the closest predicted miss.
    ranked = np.argsort(np.where(misses, predictions[:, outcome] / targets, np.inf),
                        kind="stable")
    if not misses.any():
        print("No held-out example exceeded this benchmark in both forecast and recorded results.")
        return
    position = ranked[0]
    plan = None
    for candidate in ranked[:int(misses.sum())]:
        proposed = find_plan(model, examples.iloc[candidate], levels, outcome, targets[candidate])
        if proposed is not None:
            position, plan = candidate, proposed
            break
    case = examples.iloc[position]
    target = targets[position]
    print(f"Historical example {ids.loc[case.name]} ({case[SIZE]:g} thousand lines).")
    print(f"Forecast {predictions[position, outcome]:,.1f} {unit}. "
          f"Target at most {target:,.1f} {unit}, {benchmark}.")
    if plan is None:
        print("No allowed rating improvement reaches the target in the model.")
        return

    revised, estimates, cost = plan
    changes = [
        f"raise {label} from {LEVELS[case[name]]} to {LEVELS[revised[name]]}"
        for name, label in LEVERS.items() if revised[name] != case[name]
    ]
    print("Smallest modeled change is to " + " and ".join(changes) + ".")
    print(f"Change cost is {cost} rating {'step' if cost == 1 else 'steps'}. Revised forecast is "
          f"{estimates[outcome]:,.1f} {unit}.")
    if outcome == 1:
        print(f"At this project size, that is about {estimates[1] * case[SIZE]:,.0f} defects.")


def main():
    data = load_data()
    features = data[[name for name in data if not name.endswith(("X", "+", "-"))]].copy()
    # Retain the planned size as an input while leaving it fixed in every plan.
    features[SIZE] = data[SIZE]
    outcomes = pd.DataFrame({
        "effort": data["Effort-"],
        "defect density": data["Defects-"] / data[SIZE],
    })
    train, test = train_test_split(data.index, test_size=0.25, random_state=42)
    model = fit_model(features.loc[train], outcomes.loc[train])
    examples = features.loc[test].sort_index()
    actual = outcomes.loc[examples.index]
    predictions = predict(model, examples)
    observed = [features.loc[train, name].value_counts() for name in LEVERS]
    levels = [[level for level in RANK if counts.get(level, 0) >= 3]
              for counts in observed]

    budget = np.array([
        outcomes.loc[(np.log(data.loc[train, SIZE]) - np.log(size)).abs()
                     .nsmallest(10).index, "effort"].median()
        for size in examples[SIZE]
    ])
    quality = np.full(len(examples), outcomes.loc[train, "defect density"].quantile(0.25))
    print("NASA software planning examples")
    print("No proposal, budget or team was supplied, so these examples use held-out projects "
          "and historical benchmarks. When possible, they show a project with a modeled fix.")
    print("Each rating step counts equally as a proxy for implementation cost. "
          "Project size and other inputs stay fixed.")
    print("Each proposed rating has at least three training examples. "
          "The search can combine ratings from different projects.")
    report_case("1. Bring a proposal within budget", 0, "staff-months",
                "the median for the 10 closest-sized training projects",
                model, examples, actual, predictions, budget, levels, data["idX"])
    report_case("2. Bring a buggy project up to the best teams' standard", 1,
                "defects per thousand lines", "the cutoff for the lowest-defect quarter "
                "of training projects by defect rate",
                model, examples, actual, predictions, quality, levels, data["idX"])

    error = median_absolute_error(actual, predictions, multioutput="raw_values")
    print(f"\nAcross {len(examples)} held-out projects, median forecast errors were "
          f"{error[0]:,.1f} staff-months and {error[1]:,.1f} defects per thousand lines.")
    print("The forecasts reflect historical associations. Check feasibility and actual "
          "implementation costs before committing.")


if __name__ == "__main__":
    main()
