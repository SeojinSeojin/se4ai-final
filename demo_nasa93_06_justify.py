"""Explain a NASA93 effort estimate and support a screening decision with precedent."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
EFFORT = "Effort-"
DEFECTS = "Defects-"
LABELS = {
    "prec": "similar work done before",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size relative to software size",
    "cplx": "software complexity",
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
    "site": "multisite development support",
    "sced": "schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
    "missing": "unrecorded",
}


def load_projects():
    projects = pd.read_csv(DATA, dtype=str)
    for name in projects:
        values = projects[name].str.strip().replace("?", float("nan"))
        projects[name] = pd.to_numeric(values) if name[0].isupper() else values
    return projects.dropna(subset=[EFFORT, DEFECTS])


def describe(value):
    return LEVELS.get(value, str(value)) if pd.notna(value) else "unrecorded"


def explain_effort(model, encoded, proposal, numeric, symbolic, encoder):
    tree = model.tree_
    # The encoder's category order is the same as the transformed column order.
    tests = [(name, None) for name in numeric]
    if symbolic:
        tests.extend(
            (name, level)
            for name, levels in zip(symbolic, encoder.categories_)
            for level in levels
        )
    node = 0
    print(f"The historical average was {tree.value[node].item():,.0f} staff-months.")
    while tree.feature[node] >= 0:
        feature = tree.feature[node]
        name, level = tests[feature]
        goes_left = encoded[0, feature] <= tree.threshold[node]
        child = tree.children_left[node] if goes_left else tree.children_right[node]
        label = LABELS.get(name, name)
        actual = describe(proposal[name])
        if level is None or goes_left:
            condition = f"The proposal's {label} is {actual}"
            if level is not None:
                condition += f" (the model splits on {describe(level)} versus other ratings)"
        else:
            condition = f"The proposal's {label} is rated {actual}"
        change = tree.value[child].item() - tree.value[node].item()
        direction = "rose" if change >= 0 else "fell"
        print(f"  {condition}. The average effort {direction} by {abs(change):,.0f} "
              f"staff-months at this step.")
        node = child
    print(f"The {tree.n_node_samples[node]} historical projects in the final group averaged "
          f"{tree.value[node].item():,.0f} staff-months. That is the estimate.")
    print("These differences come from historical groups and describe how the model "
          "reached its estimate.")


def main():
    history, candidates = train_test_split(
        load_projects(), test_size=0.25, random_state=1
    )
    history = history.sort_values("idX")
    features = [
        name for name in history
        if not name.endswith(("+", "-", "X")) and history[name].nunique() > 1
    ]
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), MinMaxScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="missing"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), symbolic),
    ])
    historical_inputs = preprocess.fit_transform(history[features])
    proposal_inputs = preprocess.transform(candidates[features])
    model = DecisionTreeRegressor(max_depth=3, min_samples_leaf=6, random_state=42)
    model.fit(historical_inputs, history[EFFORT])

    # A categorical mismatch changes two one-hot columns. Halving their weights
    # gives one unit per mismatch, the same as a full-range numerical difference.
    encoder = preprocess.named_transformers_["symbolic"].named_steps["onehotencoder"]
    weights = [1.0] * len(numeric) + [0.5] * (historical_inputs.shape[1] - len(numeric))
    neighbors = NearestNeighbors(metric="manhattan").fit(historical_inputs * weights)
    distances, positions = neighbors.kneighbors(
        proposal_inputs * weights, n_neighbors=len(history)
    )
    estimates = model.predict(proposal_inputs)
    effort_limit, defect_limit = history[[EFFORT, DEFECTS]].quantile(0.75)
    peers_by_candidate = []
    for gaps, indices in zip(distances, positions):
        # Keep every project tied at the fifth-nearest distance.
        peers = sorted(
            ((gap, history.iloc[index]) for gap, index in zip(gaps, indices)
             if gap <= gaps[4] + 1e-9),
            key=lambda pair: (pair[0], pair[1]["idX"]),
        )
        peers_by_candidate.append(peers)

    def high_risk_count(peers):
        return sum(row[EFFORT] > effort_limit or row[DEFECTS] > defect_limit
                   for _, row in peers)

    def reject(index):
        peers = peers_by_candidate[index]
        return estimates[index] > effort_limit and 2 * high_risk_count(peers) > len(peers)

    # Select a held-out case for illustration using only its inputs and historical evidence.
    index = max(range(len(candidates)), key=lambda i: (reject(i), estimates[i]))
    proposal = candidates.iloc[index]
    peers = peers_by_candidate[index]

    print(f"NASA93 budget review | Example proposal {proposal['idX']}")
    print(f"The estimate and comparisons use {len(history)} completed projects, "
          "with this proposal held out.")
    print(f"Demo screening thresholds use the historical upper quartiles "
          f"({effort_limit:,.0f} staff-months and {defect_limit:,.0f} defects).")
    print("\n1. Why is this proposal estimated to be expensive?")
    print(f"Estimated effort is {estimates[index]:,.0f} staff-months, compared with "
          f"the screening threshold of {effort_limit:,.0f}.")
    explain_effort(model, proposal_inputs[index:index + 1], proposal, numeric, symbolic, encoder)

    print("\n2. What happened on the most similar past projects?")
    recommendation = "Reject as submitted" if reject(index) else "Keep under review"
    print(f"Recommendation — {recommendation}.")
    print("The demo rejects when estimated effort exceeds the screening threshold "
          "and most peers exceed either the effort or defect threshold.")
    print(f"{high_risk_count(peers)} of {len(peers)} closest projects exceeded at least one threshold.")
    print("Peers are ranked by differences in proposal ratings, with equal weight per "
          "rating and ties at fifth place included. Project size, effort and defects "
          "are recorded outcomes and are excluded from the ranking.")
    for gap, row in peers:
        differences = [
            f"{LABELS.get(name, name)} ({describe(row[name])} vs. "
            f"{describe(proposal[name])} on the proposal)"
            for name in features if describe(row[name]) != describe(proposal[name])
        ]
        print(f"  Project {row['idX']} ({row['YearX']}) — {row[EFFORT]:,.1f} staff-months, "
              f"{row[DEFECTS]:,.0f} defects, {row['Kloc+']:,.1f} thousand lines of code.")
        print("    Rating differences: " + (", ".join(differences) or "none"))


if __name__ == "__main__":
    main()
