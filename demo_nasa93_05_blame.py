"""Explain unusually high effort and expected defect density in NASA93."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_predict,
                                     cross_val_score)
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from demo_nasa93_01_remember import PROFILE_FIELDS, RATINGS, load_customers
from demo_nasa93_04_flow import proposal_inputs


LABELS = {
    **PROFILE_FIELDS,
    "prec": "experience with similar projects", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "data": "database size rating",
    "ruse": "required reusability", "docu": "documentation requirements",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcon": "personnel continuity", "apex": "application experience",
    "plex": "platform experience", "ltex": "language and tool experience",
    "tool": "software tool support", "site": "multisite support",
    "sced": "schedule allowance",
}


def report_profile(inputs, high, group, comparison):
    model = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        DecisionTreeClassifier(max_depth=2, min_samples_leaf=8, random_state=42),
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    score = cross_val_score(model, inputs, high, cv=folds,
                            scoring="balanced_accuracy").mean()
    model.fit(inputs, high)
    imputer, tree = model.named_steps.values()
    values = imputer.transform(inputs)
    leaves = tree.apply(values)
    leaf = high.groupby(leaves).mean().idxmax()
    matches = leaves == leaf
    example = values[matches][:1]
    conditions = []
    for node in tree.decision_path(example).indices:
        if node == leaf:
            continue
        feature = tree.tree_.feature[node]
        cutoff = int(tree.tree_.threshold[node])
        lower = example[0, feature] <= tree.tree_.threshold[node]
        direction = "or lower" if lower else "or higher"
        level = list(RATINGS.values())[cutoff if lower else cutoff + 1]
        conditions.append(f"{LABELS[inputs.columns[feature]]} rated {level} {direction}")
    if conditions:
        print("The strongest profile in these records had " + " and ".join(conditions) + ".")
        print(f"  It fit {matches[high].sum()} of {high.sum()} {group} and "
              f"{matches[~high].sum()} of {(~high).sum()} {comparison}.")
    else:
        print("The ratings yielded no distinct profile.")
    print(f"  On held-out projects, rating-based rules averaged {score:.0%} accuracy "
          "when both groups counted equally (50% is the chance benchmark).")


def main():
    projects = load_customers("nasa93dem.csv")
    projects = projects.loc[projects["Kloc+"].gt(0)]
    inputs = proposal_inputs(projects)

    effort = projects.loc[projects["Effort-"].gt(0)]
    expected = np.exp(cross_val_predict(
        LinearRegression(), np.log(effort[["Kloc+"]]), np.log(effort["Effort-"]),
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
    ))
    ratio = effort["Effort-"] / expected
    cutoff = ratio.quantile(.75)
    high = ratio.ge(cutoff) & ratio.gt(1)
    within = ratio.le(1)

    print("What do projects with the biggest apparent effort overruns have in common?")
    print("Approved budgets are missing. The benchmark predicts staff-months from "
          "delivered code size using other projects.")
    print(f"The highest-effort group used at least {cutoff:.2f} times its benchmark. "
          "The comparison group met or beat its benchmark. Projects between those "
          "groups are left out of this comparison.")
    report_profile(inputs.loc[high | within], high.loc[high | within],
                   "projects with the largest gaps", "projects within benchmark")

    print("\nWhat is associated with more bugs per thousand lines?")
    density = (projects["Defects-"] / projects["Kloc+"]).dropna()
    high = density.ge(density.quantile(.75))
    print(f"The highest quarter had a median of {density[high].median():.1f} "
          f"expected defects per thousand lines, versus {density[~high].median():.1f} "
          "for the other projects.")
    report_profile(inputs.loc[density.index], high, "high-density projects", "other projects")
    print("JPL experts estimated the defect counts. These patterns show associations, "
          "and the records cannot establish why bugs escaped into shipped software.")
    print("Dataset source https://openscience.us/repo/effort/cocomo/nasa93.html")


if __name__ == "__main__":
    main()
