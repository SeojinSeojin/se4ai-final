"""Explain effort estimates and show historical precedents for budget decisions."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
OUTCOMES = ["Effort-", "Defects-"]
LABELS = {
    "prec": "experience with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size relative to the software",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development",
    "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.set_index("idX").dropna(subset=["YearX", *OUTCOMES])


def describe(name, value):
    label = LABELS.get(name, name)
    rating = "unknown" if pd.isna(value) else RATINGS.get(value, value)
    return f"{label} rated {rating}"


def main():
    projects = load_projects()
    inputs = [name for name in projects if not name.endswith(("+", "-", "X"))]
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if not name[0].isupper()]

    # Keep whole years together so every precedent predates every proposal.
    cutoff_year = projects["YearX"].quantile(0.75, interpolation="higher")
    history = projects.loc[projects["YearX"] < cutoff_year]
    proposals = projects.loc[projects["YearX"] >= cutoff_year, inputs]

    prepare = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), symbolic),
    ])
    past = prepare.fit_transform(history[inputs])
    current = prepare.transform(proposals)
    model = Ridge(alpha=5).fit(past, np.log1p(history[OUTCOMES]))
    predictions = pd.DataFrame(
        np.expm1(model.predict(current)).clip(min=0), index=proposals.index, columns=OUTCOMES
    )
    limits = history[OUTCOMES].quantile(0.75)
    risk = predictions.div(limits)
    costly = predictions["Effort-"].idxmax()

    print("1. Why is this proposal expected to take so much effort?")
    print(f"We use {len(history)} projects from before {cutoff_year:.0f} as history and "
          f"treat {len(proposals)} later projects as proposals with their outcomes hidden.")
    print("The estimates use proposal ratings. Recorded code size is a dataset outcome, "
          "so the estimates have no separate allowance for planned size.")
    baseline = np.expm1(model.predict(past.mean(axis=0, keepdims=True))[0, 0])
    estimate = predictions.at[costly, "Effort-"]
    print(f"Proposal {costly} is estimated at {estimate:,.0f} staff-months. "
          f"The model's reference estimate across the earlier project profiles is "
          f"{baseline:,.0f} staff-months.")
    contributions = (current[proposals.index.get_loc(costly)] - past.mean(axis=0)) * model.coef_[0]
    by_input = dict(zip(numeric, contributions[prepare.output_indices_["numeric"]]))
    encoder = prepare.named_transformers_["ratings"].named_steps["onehotencoder"]
    offset = prepare.output_indices_["ratings"].start
    for name, levels in zip(symbolic, encoder.categories_):
        end = offset + len(levels)
        by_input[name] = contributions[offset:end].sum()
        offset = end
    print("The ratings that pushed the estimate up most, relative to the earlier profiles:")
    for name in sorted(by_input, key=by_input.get, reverse=True)[:3]:
        if by_input[name] > 0:
            reference = np.expm1(np.log1p(estimate) - by_input[name])
            lift = estimate / reference - 1
            print(f"  - {describe(name, proposals.at[costly, name]).capitalize()} "
                  f"raised the model estimate by about {lift:.0%}, holding the other ratings fixed.")
    print("The model learned these associations from past projects.")

    print("\n2. Which past projects support a rejection recommendation?")
    print(f"For this example, recommend rejecting as submitted if estimated effort exceeds "
          f"{limits['Effort-']:,.0f} staff-months or estimated defects exceed "
          f"{limits['Defects-']:,.0f}. Each limit marks the upper quarter of the earlier "
          "project outcomes. Defects are recorded counts with no shipment timing.")
    rejected = risk.max(axis=1).loc[lambda scores: scores.gt(1)].sort_values(ascending=False)
    if rejected.empty:
        print("No proposal crosses either example limit.")
        return

    # Half the one-hot Manhattan distance counts one unit per rating mismatch.
    neighbors = NearestNeighbors(n_neighbors=5, metric="manhattan").fit(past / 2)
    print("Closest projects are ranked by differences in proposal ratings. "
          "Each rating counts equally, and outcomes play no part in matching.")
    for proposal in rejected.index:
        effort, defects = predictions.loc[proposal]
        exceeded = [label for name, label in zip(OUTCOMES, ("effort", "defects"))
                    if risk.at[proposal, name] > 1]
        print(f"\nReject proposal {proposal} as submitted. Estimated {effort:,.0f} "
              f"staff-months and {defects:,.0f} defects. Above the limit for "
              f"{' and '.join(exceeded)}.")
        row = proposals.index.get_loc(proposal)
        matches = neighbors.kneighbors(current[row:row + 1] / 2, return_distance=False)[0]
        precedents = history.iloc[matches]
        above = precedents[OUTCOMES].gt(limits).any(axis=1)
        ratings = proposals.loc[proposal, symbolic].fillna("unknown")
        print(f"  {above.sum()} of the five closest projects exceeded at least one limit.")
        if not above.any():
            print("  These comparisons weaken the case for rejection.")
        for project_id, past_project in precedents.iterrows():
            differences = ratings.ne(past_project[symbolic].fillna("unknown"))
            print(f"  - Project {project_id} ({past_project['YearX']:.0f}), "
                  f"{len(symbolic) - differences.sum()} of {len(symbolic)} ratings match. "
                  f"Actual {past_project['Effort-']:,.0f} staff-months and "
                  f"{past_project['Defects-']:,.0f} recorded defects "
                  f"({'above' if above.at[project_id] else 'within'} example limits).")


if __name__ == "__main__":
    main()
