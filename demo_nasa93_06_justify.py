"""Explain a budget estimate and show the precedent behind a proposal decision."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor


RATINGS = dict(zip(
    "prec flex resl team pmat rely data cplx ruse docu time stor pvol acap pcap "
    "pcon apex plex ltex tool site sced".split(),
    [
        "familiarity with this kind of project", "development flexibility",
        "architecture and risk resolution", "team cohesion", "process maturity",
        "required reliability", "database size", "product complexity",
        "required reusability", "documentation requirements",
        "execution time constraint", "memory constraint", "platform volatility",
        "analyst capability", "programmer capability", "staff continuity",
        "application experience", "platform experience", "language and tool experience",
        "software tool support", "multisite development", "schedule constraint",
    ],
))
LEVELS = dict(zip(
    "vl l n h vh xh".split(),
    ["very low", "low", "nominal", "high", "very high", "extra high"],
))
EFFORT, DEFECTS = "Effort-", "Defects-"


def read_projects():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects = pd.read_csv(path, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace("?", np.nan)
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.set_index("idX").dropna(subset=[EFFORT, DEFECTS])


def describe_split(name, category, threshold, went_left):
    if category is None:
        label = "Estimated size in thousands of lines of code" if name == "Kloc+" else name
        relation = "was at most" if went_left else "was above"
        return f"{label} {relation} {threshold:,.1f}"
    level = LEVELS.get(category, category)
    rating = RATINGS.get(name, name)
    if went_left:
        return f"The proposal had a rating other than {level} for {rating}"
    return f"The proposal had a {level} rating for {rating}"


def explain_effort(model, row, features):
    tree = model.tree_
    means = tree.value[:, 0, 0]
    node = 0
    print(f"  Starting average across the training projects: {means[node]:,.1f} staff-months.")
    while tree.children_left[node] != tree.children_right[node]:
        feature = tree.feature[node]
        threshold = tree.threshold[node]
        went_left = np.float32(row[feature]) <= threshold
        child = tree.children_left[node] if went_left else tree.children_right[node]
        description = describe_split(*features[feature], threshold, went_left)
        change = means[child] - means[node]
        direction = "rose" if change >= 0 else "fell"
        print(f"  {description}. The matching group's average {direction} "
              f"by {abs(change):,.1f} to {means[child]:,.1f} staff-months.")
        node = child
    print(f"  The estimate is the average of the {tree.n_node_samples[node]} "
          "training projects that met all those conditions.")
    print("  These are patterns in past projects. The changes do not measure cause and effect.")


def main():
    projects = read_projects()
    # Size is an input here because Morgan has a size estimate at budget review.
    inputs = [name for name in projects if not name.endswith(("X", "-"))
              and (not name.endswith("+") or name == "Kloc+")]
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if not name[0].isupper()]
    history, proposals = train_test_split(projects, test_size=0.25, random_state=42)

    encoding = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), numeric),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), symbolic),
    ])
    old_inputs = encoding.fit_transform(history[inputs])
    new_inputs = encoding.transform(proposals[inputs])
    models = {
        outcome: DecisionTreeRegressor(max_depth=3, min_samples_leaf=5, random_state=42)
        .fit(old_inputs, history[outcome])
        for outcome in (EFFORT, DEFECTS)
    }
    estimates = pd.DataFrame(
        {outcome: model.predict(new_inputs) for outcome, model in models.items()},
        index=proposals.index,
    )

    # An illustrative policy since no budget or defect tolerance was supplied.
    limits = history[[EFFORT, DEFECTS]].quantile(0.75)
    flagged = estimates.gt(limits).all(axis=1)
    eligible = estimates.loc[flagged] if flagged.any() else estimates
    project = eligible[EFFORT].idxmax()
    row = new_inputs[proposals.index.get_loc(project)]

    encoder = encoding.named_transformers_["ratings"].named_steps["onehotencoder"]
    features = [(name, None) for name in numeric]
    features.extend((name, level) for name, levels in zip(symbolic, encoder.categories_)
                    for level in levels)

    print("NASA93 budget review")
    print(f"Project {project} is a historical record treated as a new proposal. "
          f"The models use {len(history)} other records and only proposal inputs.")
    print("The example is the highest effort estimate among flagged held-out proposals, "
          "or the highest estimate overall when none are flagged.")
    print(f"Estimated size: {proposals.at[project, 'Kloc+']:g} thousand lines of code.")
    print(f"\nWhy the effort estimate is {estimates.at[project, EFFORT]:,.1f} staff-months")
    explain_effort(models[EFFORT], row, features)

    print("\nBudget decision and comparable projects")
    print(f"Example rule: reject as submitted when both estimates exceed the historical "
          f"75th percentiles ({limits[EFFORT]:,.1f} staff-months and {limits[DEFECTS]:,.1f} defects).")
    print(f"Estimated defects: {estimates.at[project, DEFECTS]:,.1f}.")
    if flagged.at[project]:
        print("Recommendation: reject as submitted. Both estimates exceed the review limits.")
    else:
        print("Recommendation: this proposal does not meet the example rejection rule.")

    # One categorical mismatch counts as much as the full historical size range.
    # Fit the distance scale on the same history available to the estimators.
    similarity = ColumnTransformer([
        ("size", make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler()), numeric),
        ("ratings", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="unknown"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), symbolic),
    ], transformer_weights={"ratings": 0.5})
    past = similarity.fit_transform(history[inputs])
    query = similarity.transform(proposals.loc[[project], inputs])
    neighbors = NearestNeighbors(n_neighbors=3, metric="manhattan").fit(past)
    _, positions = neighbors.kneighbors(query)
    print("\nThree closest past projects, in order of similarity")
    print("Similarity uses estimated size and proposal ratings. "
          "A rating mismatch counts as much as the full historical size range.")
    print(f"  {'Project':>7} {'Size (KLOC)':>12} {'Ratings matched':>16} "
          f"{'Staff-months':>14} {'Defects':>10}  Limits exceeded")
    comparable = history.iloc[positions[0]]
    for _, case in comparable.iterrows():
        matches = case[symbolic].eq(proposals.loc[project, symbolic]).sum()
        exceeded = [label for outcome, label in [(EFFORT, "effort"), (DEFECTS, "defects")]
                    if case[outcome] > limits[outcome]]
        print(f"  {case.name:>7} {case['Kloc+']:>12,.2f} {f'{matches}/{len(symbolic)}':>16} "
              f"{case[EFFORT]:>14,.1f} {case[DEFECTS]:>10,.0f}  "
              f"{', '.join(exceeded) or 'neither'}")
    both = comparable[[EFFORT, DEFECTS]].gt(limits).all(axis=1).sum()
    print(f"  {both} of these {len(comparable)} projects exceeded both limits on record.")
    if (comparable["Kloc+"] < proposals.at[project, "Kloc+"]).all():
        print("  All three were smaller than the proposal. Their outcomes offer limited "
              "evidence for a project of this size.")
    print("The recommendation follows the estimate-based rule above.")


if __name__ == "__main__":
    main()
