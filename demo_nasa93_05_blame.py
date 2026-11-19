"""Explain unusually high effort and expected defect density in NASA93-dem."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import TheilSenRegressor
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SOURCE = "https://openscience.us/repo/effort/cocomo/nasa93.html"
SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "missing": "unrecorded",
}
DRIVERS = {
    "prec": "similarity to past projects", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required reliability",
    "data": "database size rating", "cplx": "product complexity",
    "ruse": "required reuse", "docu": "documentation",
    "time": "execution-time constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "applications experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "software tool support",
    "site": "multisite development support", "sced": "required schedule",
}


def read_projects():
    projects = pd.read_csv(DATA, dtype=str, skipinitialspace=True)
    projects.columns = projects.columns.str.strip()
    for name in projects:
        values = projects[name].str.strip().replace({"?": np.nan, "": np.nan})
        if name[0].isupper() and not name.endswith("X"):
            projects[name] = pd.to_numeric(values, errors="coerce")
        else:
            projects[name] = values
    return projects


def log_size(projects):
    return np.log(projects[[SIZE]].to_numpy())


def effort_ratios(train, evaluation):
    baseline = TheilSenRegressor(random_state=0)
    baseline.fit(log_size(train), np.log(train[EFFORT]))
    return evaluation[EFFORT].to_numpy() / np.exp(baseline.predict(log_size(evaluation)))


def defect_rates(_train, evaluation):
    return (evaluation[DEFECTS] / evaluation[SIZE]).to_numpy()


def comparison_cutoffs(values, effort):
    reference = 1.0 if effort else np.median(values)
    return reference, np.quantile(values, 0.75)


def fit_rule(projects, values, reference, upper):
    # Compare the high tail with the reference group. Leave the middle out.
    include = (values <= reference) | (values >= upper)
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    features = encoder.fit_transform(projects.loc[include])
    tree = DecisionTreeClassifier(
        max_depth=1, min_samples_leaf=5, class_weight="balanced", random_state=0,
    )
    tree.fit(features, values[include] >= upper)
    return encoder, tree


def center_check(projects, features, metric, effort):
    actual, predicted = [], []
    for training, testing in LeaveOneGroupOut().split(projects, groups=projects["centerX"]):
        train, test = projects.iloc[training], projects.iloc[testing]
        values = metric(train, train)
        reference, upper = comparison_cutoffs(values, effort)
        encoder, tree = fit_rule(features.iloc[training], values, reference, upper)
        values = metric(train, test)
        include = (values <= reference) | (values >= upper)
        if include.any():
            actual.extend(values[include] >= upper)
            predicted.extend(tree.predict(encoder.transform(features.iloc[testing].loc[include])))
    return balanced_accuracy_score(actual, predicted), len(actual)


def report(projects, metric, effort):
    features = projects[
        [name for name in projects if not name.endswith(("X", "+", "-"))]
    ].fillna("missing")
    values = metric(projects, projects)
    reference, upper = comparison_cutoffs(values, effort)
    high, low = values >= upper, values <= reference
    unit = "× typical effort for their size" if effort else "expected defects per 1,000 lines"
    print(f"  High group ({high.sum()} records, cutoff {upper:.2f}) had a median of "
          f"{np.median(values[high]):.2f} {unit}.")
    print(f"  Comparison group ({low.sum()} records, cutoff {reference:.2f} or lower) "
          f"had a median of {np.median(values[low]):.2f} {unit}.")

    encoder, tree = fit_rule(features, values, reference, upper)
    split = tree.tree_.feature[0]
    if split >= 0:
        column, rating = encoder.get_feature_names_out()[split].rsplit("_", 1)
        matches = features[column].eq(rating).to_numpy()
        name = f"{RATINGS.get(rating, rating)} {DRIVERS.get(column, column)}"
        if (column, rating) == ("time", "n"):
            matches = features[column].isin(["h", "vh", "xh"]).to_numpy()
            name = "a tighter-than-nominal execution-time constraint"
        high_count, low_count = (matches & high).sum(), (matches & low).sum()
        print(f"  The strongest single rating split was {name}. It appeared in "
              f"{high_count}/{high.sum()} high-group records ({high_count / high.sum():.0%}) "
              f"and {low_count}/{low.sum()} comparison records ({low_count / low.sum():.0%}).")
    else:
        print("  No single rating split separated the groups with enough records on each side.")

    score, count = center_check(projects, features, metric, effort)
    print(f"  Relearning the rule while holding out each NASA center in turn gave {score:.0%} "
          f"balanced accuracy across {count} records (50% for a rule that always picks one group).")
    print("  Balanced accuracy averages how often the rule correctly identifies each group.")
    if score <= 0.5:
        print("  The ratings offered little guidance for identifying the high group at a different center.")


def main():
    projects = read_projects()
    sized = projects[SIZE].gt(0) & projects["centerX"].notna()
    effort_projects = projects.loc[sized & projects[EFFORT].gt(0)]
    defect_projects = projects.loc[sized & projects[DEFECTS].ge(0)]
    print("1. Which projects ran highest above typical staff effort?")
    print(f"  The {len(effort_projects)} usable records give actual staff-months. Approved "
          "budgets are unavailable, so actual budget overruns are unknown.")
    print("  I estimated typical staff-months from code size alone. The high group is the "
          "top quarter by actual-to-typical effort ratio. The comparison group is at or below typical.")
    report(effort_projects, effort_ratios, effort=True)

    print("\n2. What distinguishes projects with much higher defect estimates per thousand lines?")
    print(f"  In {len(defect_projects)} usable records, I divided expected defects by thousands "
          "of lines and compared the highest quarter with the lower half.")
    print("  The dataset archive says JPL experts added the expected defect counts. "
          "Actual bugs at shipment are unknown.")
    report(defect_projects, defect_rates, effort=False)
    print("  These historical rating patterns describe differences in the records. "
          "They cannot establish what caused extra effort or bugs.")
    print(f"  Dataset archive — {SOURCE}")


if __name__ == "__main__":
    main()
