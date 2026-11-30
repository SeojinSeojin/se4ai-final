"""Explain a NASA93 effort estimate and show the projects behind a budget decision."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
# This case illustrates the rejection rule. Its outcomes are held out.
CASE_ID = 90
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
DRIVERS = {
    "prec": "similarity to past projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size",
    "cplx": "software complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution time constraints",
    "stor": "memory constraints",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite development support",
    "sced": "schedule pressure",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "missing": "unknown",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str)
    projects.columns = projects.columns.str.strip()
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects


def explain_effort(model, historical_inputs, proposal_input, proposal, ratings, categories, typical_size):
    prediction = float(np.exp(model.predict(proposal_input)[0]))
    # Center each feature at its historical mean. The grouped contributions
    # add up to the difference in predicted log effort from that reference.
    reference = historical_inputs.mean(axis=0)
    baseline = float(np.exp(model.predict(reference.reshape(1, -1))[0]))
    effects = (proposal_input[0] - reference) * model.coef_
    groups = [(f"Code size is {proposal[SIZE]:g} thousand lines "
               f"(historical median {typical_size:g} thousand)", effects[0])]
    start = 1
    for name, levels in zip(ratings, categories):
        end = start + len(levels)
        value = proposal[name] if pd.notna(proposal[name]) else "missing"
        label = f"The rating for {DRIVERS[name]} is {RATINGS.get(value, value)}"
        groups.append((label, effects[start:end].sum()))
        start = end

    print("\nWhy the staffing estimate is high")
    print(f"Estimated effort: {prediction:,.0f} staff-months. The model's historical "
          f"reference is {baseline:,.0f} staff-months.")
    print("Largest factors pushing the estimate up from that reference:")
    increases = sorted((item for item in groups if item[1] > 0),
                       key=lambda item: item[1], reverse=True)
    for label, effect in increases[:3]:
        print(f"  - {label}. It raises the estimate by {np.expm1(effect):.0%}.")
    remaining = sum(effect for _, effect in groups) - sum(effect for _, effect in increases[:3])
    print(f"The other factors together change the estimate by {np.expm1(remaining):+.0%}.")
    print("These percentages multiply together. They describe the model's estimate.")
    return prediction


def main():
    projects = read_projects()
    ratings = [name for name in projects
               if name[0].islower() and not name.endswith(("+", "-", "X"))]
    proposal = projects.loc[projects["idX"].eq(str(CASE_ID))]
    history = projects.drop(proposal.index).dropna(subset=[EFFORT, DEFECTS])

    # Treat Kloc+ as a scope estimate available at intake for this replay.
    # Keep outcomes and ignored metadata out of both models.
    inputs = ColumnTransformer([
        ("size", make_pipeline(SimpleImputer(strategy="median"),
                               FunctionTransformer(np.log1p), RobustScaler()), [SIZE]),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ratings),
    ], transformer_weights={"ratings": 1 / np.sqrt(2)})
    historical_inputs = inputs.fit_transform(history)
    proposal_input = inputs.transform(proposal)
    ratings_encoder = inputs.named_transformers_["ratings"].named_steps["onehotencoder"]
    model = Ridge(alpha=2).fit(historical_inputs, np.log(history[EFFORT]))

    print(f"NASA93 budget review | Historical project #{CASE_ID} used as a mock proposal")
    print(f"Used {len(history)} other records. Recorded code size stands in for the "
          "proposal's planned scope.")
    prediction = explain_effort(model, historical_inputs, proposal_input,
                                proposal.iloc[0], ratings, ratings_encoder.categories_,
                                history[SIZE].median())

    # In squared Euclidean distance one differing rating contributes one unit.
    # The size term is the squared gap in log size in historical IQR units.
    distances, indices = NearestNeighbors(n_neighbors=5).fit(
        historical_inputs).kneighbors(proposal_input)
    peers = history.iloc[indices[0]]
    effort_limit = history[EFFORT].quantile(0.75)
    defect_limit = history[DEFECTS].median()
    over_both = (peers[EFFORT] > effort_limit) & (peers[DEFECTS] > defect_limit)
    reject = prediction > effort_limit and over_both.sum() >= 3

    print("\nBudget recommendation")
    print("Reject as submitted." if reject else "Hold for review.")
    print(f"The demo flags unusually high effort above {effort_limit:,.0f} staff-months "
          "(the historical upper quartile) and above-typical defect counts over "
          f"{defect_limit:,.0f} (the historical median).")
    print("The rule calls for rejection when predicted effort exceeds the effort limit "
          "and at least three of the five closest projects exceeded both limits.")
    print(f"The effort estimate is {'above' if prediction > effort_limit else 'at or below'} "
          f"the limit. {over_both.sum()} of the five closest projects exceeded both limits.")
    print("\nClosest past projects, ranked by code size and project ratings")
    print(" Project | Thousand lines | Staff-months | Recorded defects | Distance")
    for (_, peer), distance in zip(peers.iterrows(), distances[0]):
        print(f" {peer['idX']:>7} | {peer[SIZE]:>14,.1f} | {peer[EFFORT]:>12,.1f} | "
              f"{peer[DEFECTS]:>16,.0f} | {distance:>8.2f}")
    print("Smaller distances mean a closer match. The search compares differences in "
          "project ratings and how many times larger or smaller the codebases are.")
    actual = proposal.iloc[0]
    print(f"After the decision, the held-out record shows {actual[EFFORT]:,.1f} "
          f"staff-months and {actual[DEFECTS]:,.0f} recorded defects.")


if __name__ == "__main__":
    main()
