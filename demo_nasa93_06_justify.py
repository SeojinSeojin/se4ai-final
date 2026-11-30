"""Explain an effort estimate and show the precedent for a budget decision."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
OUTCOMES = ["Effort-", "Defects-"]
HOLDOUT_YEAR = 1982
LABELS = {
    "prec": "familiarity with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "software complexity",
    "ruse": "required reusability",
    "docu": "documentation needs",
    "time": "execution time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite development support",
    "sced": "required development schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str).apply(lambda col: col.str.strip())
    projects = projects.replace("?", np.nan)
    for name in projects:
        if name[0].isupper():
            projects[name] = pd.to_numeric(projects[name])
    return projects


def fit_model(history, inputs, outcome):
    transformers = []
    for name in inputs:
        if name[0].isupper():
            transform = SimpleImputer(strategy="median")
        else:
            transform = make_pipeline(
                SimpleImputer(strategy="constant", fill_value="missing"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            )
        transformers.append((name, transform, [name]))
    model = make_pipeline(
        ColumnTransformer(transformers),
        RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=93),
    )
    observed = history[outcome].notna()
    return model.fit(history.loc[observed, inputs], history.loc[observed, outcome])


def explain_effort(model, proposal, inputs):
    """Assign each tree's changes along the proposal's path to its split inputs."""
    encoder, forest = model.steps[0][1], model.steps[1][1]
    values = encoder.transform(proposal.to_frame().T)[0].astype(np.float32)
    split_inputs = {
        index: name
        for name in inputs
        for index in range(encoder.output_indices_[name].start,
                           encoder.output_indices_[name].stop)
    }
    changes = dict.fromkeys(inputs, 0.0)
    baseline = 0.0
    count = len(forest.estimators_)
    for estimator in forest.estimators_:
        tree = estimator.tree_
        node = 0
        baseline += tree.value[node, 0, 0] / count
        while tree.children_left[node] != tree.children_right[node]:
            feature = tree.feature[node]
            child = (tree.children_left[node] if values[feature] <= tree.threshold[node]
                     else tree.children_right[node])
            changes[split_inputs[feature]] += (
                tree.value[child, 0, 0] - tree.value[node, 0, 0]
            ) / count
            node = child
    return baseline, changes


def closest_projects(history, proposal, inputs):
    """Rank by mean per-field distance across values known on both projects."""
    distances = pd.DataFrame(index=history.index)
    for name in inputs:
        if pd.isna(proposal[name]):
            continue
        known = history[name].notna()
        if name[0].isupper():
            span = history[name].max() - history[name].min()
            distance = ((history[name] - proposal[name]).abs() / span).clip(upper=1)
        else:
            distance = history[name].ne(proposal[name]).astype(float)
        distances[name] = distance.where(known)
    ranking = pd.DataFrame({
        "distance": distances.mean(axis=1),
        "compared": distances.count(axis=1),
    }).dropna()
    return ranking.sort_values(["distance", "compared"], ascending=[True, False]).head(5)


def describe(name, value):
    rating = "unknown" if pd.isna(value) else RATINGS.get(value, str(value))
    return f"{LABELS.get(name, name)} ({rating})"


def main():
    projects = load_projects()
    history = projects.loc[projects["YearX"] < HOLDOUT_YEAR]
    proposals = projects.loc[projects["YearX"] >= HOLDOUT_YEAR]
    inputs = [
        name for name in projects
        if name[-1] not in "X+-" and history[name].nunique() > 1
    ]
    limits = history[OUTCOMES].median()
    effort, defects = (fit_model(history, inputs, outcome) for outcome in OUTCOMES)
    forecasts = pd.DataFrame({
        "Effort-": effort.predict(proposals[inputs]),
        "Defects-": defects.predict(proposals[inputs]),
    }, index=proposals.index)
    multiples = forecasts.div(limits)
    # Choose the example with the strongest joint exceedance of the two limits.
    index = multiples.min(axis=1).idxmax()
    proposal = proposals.loc[index]
    forecast = forecasts.loc[index]
    reject = (forecast > limits).all()

    print(f"NASA software budget review | Project {proposal['idX']} ({proposal['YearX']})")
    print(f"Retrospective demo using {len(history)} projects dated before {HOLDOUT_YEAR}.")
    print("The model uses proposal ratings. Recorded code size, effort, and defects")
    print("are outcome fields. Project identifiers and dates are used for reporting and the time split.")
    print()
    print("1. Why is the effort estimate high?")
    baseline, changes = explain_effort(effort, proposal[inputs], inputs)
    assert np.isclose(baseline + sum(changes.values()), forecast["Effort-"])
    print(f"Estimated effort is {forecast['Effort-']:,.0f} staff-months.")
    print(f"The effort model starts at {baseline:,.0f} staff-months before it considers the ratings.")
    increases = sorted(changes, key=changes.get, reverse=True)
    largest = [name for name in increases if changes[name] > 0][:3]
    for name in largest:
        print(f"  {describe(name, proposal[name]).capitalize()} raises the estimate "
              f"by {changes[name]:,.0f} staff-months.")
    remainder = sum(changes[name] for name in changes if name not in largest)
    print(f"  All other ratings together adjust it by {remainder:+,.0f} staff-months.")
    print("These figures explain how the model reached its estimate.")

    print()
    print("2. What happened on the most similar past projects?")
    print("Recommendation: reject as submitted." if reject else "Recommendation: review.")
    print(f"The demo recommends rejection when both estimates exceed the historical medians "
          f"of {limits['Effort-']:,.0f} staff-months and {limits['Defects-']:,.0f} defects.")
    print(f"For this proposal the estimates are {forecast['Effort-']:,.0f} staff-months "
          f"and {forecast['Defects-']:,.0f} defects.")
    print("Closest earlier projects, ranked by agreement across known proposal ratings:")
    matches = closest_projects(history, proposal, inputs)
    for neighbor, match in matches.iterrows():
        past = history.loc[neighbor]
        different = [
            describe(name, past[name]) for name in largest
            if pd.notna(past[name]) and past[name] != proposal[name]
        ]
        print(f"  Project {past['idX']} ({past['YearX']}), "
              f"{1 - match['distance']:.0%} similarity across {int(match['compared'])} ratings, "
              f"used {past['Effort-']:,.1f} staff-months and recorded {past['Defects-']:,.0f} defects.")
        if different:
            print(f"    Differences on the main effort drivers: {', '.join(different)}.")
    analog_outcomes = history.loc[matches.index, OUTCOMES].dropna()
    over_both = analog_outcomes.gt(limits).all(axis=1).sum()
    print(f"{over_both} of the {len(analog_outcomes)} comparable projects with known outcomes "
          "exceeded both thresholds.")
    print(f"The held-out project actually used {proposal['Effort-']:,.1f} staff-months "
          f"and recorded {proposal['Defects-']:,.0f} defects.")


if __name__ == "__main__":
    main()
