"""Explain a budget screening decision using the NASA93 demonstration data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder

SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LABELS = {
    SIZE: "software size", "prec": "similarity to past work",
    "flex": "development flexibility", "resl": "architecture and risk resolution",
    "team": "team cohesion", "pmat": "process maturity",
    "rely": "required reliability", "data": "database size rating",
    "cplx": "software complexity", "ruse": "required reuse",
    "docu": "documentation requirement", "time": "execution time constraint",
    "stor": "storage constraint", "pvol": "platform volatility",
    "acap": "analyst capability", "pcap": "programmer capability",
    "pcon": "personnel continuity", "apex": "application experience",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "software tool support", "site": "multisite development support",
    "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def read_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str).apply(lambda col: col.str.strip())
    projects = projects.replace("?", np.nan)
    for name in projects:
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(projects[name])
    return projects


def encode_inputs(history, features):
    # Keep each field's output in its own slice for explanations and matching.
    transforms = []
    for name in features:
        if name[0].isupper():
            steps = [SimpleImputer(strategy="median")]
            if name == SIZE:
                steps.append(FunctionTransformer(np.log1p))
            steps.append(MinMaxScaler(clip=True))
        else:
            steps = [
                SimpleImputer(strategy="constant", fill_value="unknown"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ]
        transforms.append((name.rstrip("+"), make_pipeline(*steps), [name]))
    return ColumnTransformer(transforms).fit(history)


def describe(name, value):
    if pd.isna(value):
        return "unknown"
    if name == SIZE:
        return f"{value:g} thousand lines of code"
    return RATINGS.get(value, str(value))


def explain_effort(proposal, encoded, reference, model, encoder, features):
    contributions = (encoded - reference) * model.coef_[0]
    impacts = {
        name: contributions[encoder.output_indices_[name.rstrip("+")]].sum()
        for name in features
    }
    baseline = np.expm1(model.predict(reference[None, :])[0, 0])
    print(f"The model's historical reference is {baseline:,.0f} staff-months.")
    for name in sorted(impacts, key=lambda field: abs(impacts[field]), reverse=True)[:5]:
        change = (baseline + 1) * np.expm1(impacts[name])
        direction = "adds" if change >= 0 else "removes"
        print(f"  {LABELS.get(name, name).capitalize()} "
              f"({describe(name, proposal[name])}) {direction} "
              f"about {abs(change):,.0f} staff-months at that reference.")
    print("These are the five largest effects when changing one input at a time.")
    print("The full forecast combines all inputs. The effects reflect historical associations.")


def show_comparables(proposal, encoded, history, matrix, encoder, features):
    weights = np.ones(matrix.shape[1])
    for name in features:
        if name[0].islower():
            # A categorical mismatch changes two one-hot coordinates.
            weights[encoder.output_indices_[name]] = 0.5
    neighbors = NearestNeighbors(n_neighbors=3, metric="manhattan").fit(matrix * weights)
    _, indices = neighbors.kneighbors(encoded[None, :] * weights)

    print("Closest past projects, in order of similarity. Matching uses estimated")
    print("size on a log scale and proposal ratings, with equal weight per field.")
    for index in indices[0]:
        past = history.iloc[index]
        differences = [
            f"{LABELS.get(name, name)} {describe(name, past[name])} "
            f"vs {describe(name, proposal[name])}"
            for name in features if name != SIZE
            and describe(name, past[name]) != describe(name, proposal[name])
        ]
        print(f"  Project {past['idX']} | {past[SIZE]:g} thousand lines | "
              f"{past[EFFORT]:,.1f} staff-months | {past[DEFECTS]:,.0f} defects")
        if differences:
            extra = f" (+{len(differences) - 3} more)" if len(differences) > 3 else ""
            print(f"    Rating differences: {', '.join(differences[:3])}{extra}.")
        else:
            print("    All proposal ratings match.")


def main():
    projects = read_projects().dropna(subset=[EFFORT, DEFECTS])
    # Size is assumed available as a proposal estimate, even though MOOT marks it
    # as a goal. The other goal columns are reserved for outcomes.
    features = [
        name for name in projects
        if name == SIZE or not name.endswith(("+", "-", "X"))
    ]
    history, proposals = train_test_split(projects, test_size=0.25, random_state=42)
    encoder = encode_inputs(history, features)
    matrix = encoder.transform(history)
    candidates = encoder.transform(proposals)
    model = Ridge(alpha=1).fit(matrix, np.log1p(history[[EFFORT, DEFECTS]]))
    forecasts = np.expm1(model.predict(candidates)).clip(min=0)
    cutoffs = history[[EFFORT, DEFECTS]].quantile(0.75).to_numpy()
    flagged = (forecasts > cutoffs).all(axis=1)
    # Show the highest effort forecast among the proposals that fail both screens.
    eligible = np.flatnonzero(flagged)
    if not len(eligible):
        eligible = np.arange(len(proposals))
    index = eligible[forecasts[eligible, 0].argmax()]
    proposal = proposals.iloc[index]
    effort, defects = forecasts[index]

    print(f"NASA93 budget review | Project {proposal['idX']} treated as a new proposal")
    print(f"Fitted on {len(history)} other projects. Proposal size is treated as known.")
    print(f"Proposed size is {describe(SIZE, proposal[SIZE])}.")
    print(f"Forecast is {effort:,.0f} staff-months and {defects:,.0f} defects.")
    print("\n1. Why is the effort estimate high?")
    explain_effort(proposal, candidates[index], matrix.mean(axis=0), model, encoder, features)

    print("\n2. Should Morgan approve the proposal as submitted?")
    print(f"Demo rule: reject as submitted if both forecasts exceed the historical")
    print(f"75th percentiles of {cutoffs[0]:,.0f} staff-months and {cutoffs[1]:,.0f} defects.")
    if flagged[index]:
        print("Decision: reject as submitted. Both forecasts exceed the thresholds.")
    else:
        print("Decision: this proposal does not meet the rejection rule.")
    show_comparables(proposal, candidates[index], history, matrix, encoder, features)
    print(f"\nHeld-out outcome for project {proposal['idX']}: "
          f"{proposal[EFFORT]:,.1f} staff-months and {proposal[DEFECTS]:,.0f} defects.")
    print(f"Forecast minus recorded outcome: {effort - proposal[EFFORT]:+,.0f} staff-months "
          f"and {defects - proposal[DEFECTS]:+,.0f} defects.")


if __name__ == "__main__":
    main()
