"""Replay a NASA93 software proposal review using a held-out project."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
BUDGET = 500  # Illustrative staff-month cap for this replay.
LABELS = {
    "prec": "familiarity with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation needs",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite coordination and communication support",
    "sced": "schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "missing",
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    # Size is needed to review and compare a proposal. Effort is needed for training.
    return projects.loc[projects[SIZE].gt(0)].dropna(subset=[EFFORT])


def explain_estimate(tree, candidate, rating_terms):
    path = tree.decision_path(candidate).indices
    lower, upper = -np.inf, np.inf
    conditions = []
    for node, child in zip(path, path[1:]):
        feature = tree.tree_.feature[node]
        left = child == tree.tree_.children_left[node]
        if feature == 0:
            threshold = tree.tree_.threshold[node]
            if left:
                upper = min(upper, threshold)
            else:
                lower = max(lower, threshold)
        else:
            name, level = rating_terms[feature - 1]
            label = LABELS[name].capitalize()
            if level == "?":
                condition = "was recorded" if left else "was missing"
            else:
                relation = "was rated other than" if left else "was rated"
                condition = f"{relation} {LEVELS.get(level, level)}"
            conditions.append(f"{label} {condition}.")
    if np.isfinite(upper):
        conditions.insert(0, f"Estimated size is at or below {upper:,.1f} thousand lines.")
    if np.isfinite(lower):
        conditions.insert(0, f"Estimated size is above {lower:,.1f} thousand lines.")
    for condition in conditions:
        print(f"   - {condition}")


def main():
    projects = load_projects()
    rating_names = [
        name for name in projects
        if name[0].islower() and not name.endswith(("X", "+", "-"))
    ]
    ratings = projects[rating_names].fillna("?")
    profiles = pd.concat([projects[[SIZE]], ratings], axis=1)
    groups = pd.util.hash_pandas_object(profiles, index=False)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    past, review = next(splitter.split(profiles, groups=groups))
    history = projects.iloc[past]

    encoder = OneHotEncoder(handle_unknown="ignore")
    encoder.fit(ratings.iloc[past])
    encoded = encoder.transform(ratings).toarray()
    rating_terms = [
        (name, level)
        for name, levels in zip(rating_names, encoder.categories_)
        for level in levels
    ]
    features = np.column_stack([projects[SIZE], encoded])
    tree = DecisionTreeRegressor(
        criterion="absolute_error", max_depth=3, min_samples_leaf=6, random_state=42
    ).fit(features[past], history[EFFORT])
    estimates = tree.predict(features[review])
    # Pick an illustrative rejection by estimate alone, without using its outcomes.
    index = estimates.argmax()
    row = review[index]
    proposal = projects.iloc[row]
    estimate = estimates[index]
    candidate = features[[row]]
    leaf = tree.apply(candidate)[0]
    leaf_effort = history.loc[tree.apply(features[past]) == leaf, EFFORT]

    print("NASA93 software proposal review")
    print(f"Replay using {len(past)} archived projects to estimate effort and find matches.")
    print(f"Proposal {proposal['idX']} was held out and is treated as a new submission.")
    print(f"Its estimated size is {proposal[SIZE]:,.1f} thousand lines of code.")
    print(f"The review assumes a budget of {BUDGET:,} staff-months.")

    print("\n1. Why is the estimate high?")
    print(f"   Estimated effort is {estimate:,.1f} staff-months.")
    print("   The estimate comes from archived projects that met these same conditions.")
    explain_estimate(tree, candidate, rating_terms)
    print(f"   Those {len(leaf_effort)} projects took {leaf_effort.min():,.1f} to "
          f"{leaf_effort.max():,.1f} staff-months. The estimate is their median.")
    print(f"   {leaf_effort.gt(BUDGET).sum()} of those {len(leaf_effort)} projects "
          "exceeded the assumed budget.")

    print("\n2. What happened on the closest past projects?")
    if estimate > BUDGET:
        print(f"   Reject at the assumed budget. The estimate is "
              f"{estimate - BUDGET:,.1f} staff-months above the cap.")
    else:
        print("   The estimate fits the assumed budget.")
    print("   Matches are ranked by estimated size and project ratings.")
    print("   Each different rating counts as much as a twofold difference in size.")

    size = np.log2(projects[[SIZE]])
    # Full one-hot encoding contributes two differences per mismatched rating.
    # Include every observed category so a novel rating also counts as a mismatch.
    match_ratings = OneHotEncoder().fit_transform(ratings).toarray()
    match_features = np.column_stack([size, match_ratings / 2])
    neighbors = NearestNeighbors(n_neighbors=5, metric="manhattan")
    neighbors.fit(match_features[past])
    matches = neighbors.kneighbors(match_features[[row]], return_distance=False)[0]
    comparable = history.iloc[matches]
    for match in past[matches]:
        project = projects.iloc[match]
        differences = ratings.iloc[match].ne(ratings.iloc[row]).sum()
        defects = project[DEFECTS]
        defect_text = f"{defects:,.0f}" if pd.notna(defects) else "unreported"
        print(f"   Project {project['idX']:>3} | {project[SIZE]:>7,.1f} thousand lines | "
              f"{differences:>2} ratings differ | {project[EFFORT]:>8,.1f} staff-months | "
              f"{defect_text} defects")
    over = comparable[EFFORT].gt(BUDGET).sum()
    print(f"   {over} of the {len(comparable)} closest projects exceeded the assumed cap.")
    if estimate > BUDGET and over <= len(comparable) / 2:
        print("   Most of the closest matches stayed within budget. That weakens the")
        print("   case for rejection and is worth weighing before final sign-off.")


if __name__ == "__main__":
    main()
