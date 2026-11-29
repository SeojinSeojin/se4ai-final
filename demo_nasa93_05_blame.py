"""Explain unusually high effort and recorded defect density in NASA93."""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from demo_nasa93_01_remember import GOALS, load_customers
from demo_nasa93_02_guess import proposal_model


RATINGS = dict(zip(
    "prec flex resl team pmat rely data cplx ruse docu time stor pvol acap pcap "
    "pcon apex plex ltex tool site sced".split(),
    ("precedent for the work", "development flexibility", "risk resolution",
     "team cohesion", "process maturity", "required reliability", "data demands",
     "product complexity", "required reuse", "documentation needs", "runtime constraints",
     "memory constraints", "platform volatility", "analyst capability",
     "programmer capability", "staff continuity", "application experience",
     "platform experience", "language and tool experience", "tool support",
     "multisite coordination", "schedule rating"),
))
LEVELS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                  ("very low", "low", "nominal", "high", "very high", "extra high")))


def explain(projects, metric, high, unit):
    inputs, proposal = proposal_model(projects)
    model = make_pipeline(
        proposal[0], DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.12,
                                            random_state=42),
    )
    scores = cross_val_score(model, inputs, high, cv=5, scoring="balanced_accuracy")
    model.fit(inputs, high)
    encoded = model[0].transform(inputs)
    names = model[0].get_feature_names_out()
    leaves = model[1].apply(encoded)
    leaf = high.groupby(leaves).mean().idxmax()
    tree = model[1].tree_
    conditions = []
    node = leaf
    while node != 0:
        left = tree.children_left == node
        parent = np.flatnonzero(left | (tree.children_right == node))[0]
        feature = names[tree.feature[parent]]
        if feature.startswith("size__"):
            operator = "at most" if left[parent] else "more than"
            condition = f"{operator} {tree.threshold[parent]:,.1f} thousand lines of code"
        else:
            rating, level = feature.removeprefix("ratings__").split("_", 1)
            value = LEVELS.get(level, level.lower())
            condition = (f"{RATINGS[rating]} rated something other than {value}" if left[parent]
                         else f"{RATINGS[rating]} rated {value}")
        conditions.append(condition)
        node = parent

    matched = leaves == leaf
    if conditions:
        print("The group with the highest share of flagged projects had "
              + " and ".join(reversed(conditions)) + ".")
        print(f"It contained {high[matched].sum()} of the {high.sum()} flagged projects "
              f"and {int((~high[matched]).sum())} of the {int((~high).sum())} comparison projects.")
        print(f"The median was {metric[matched].median():,.1f} {unit} in that group "
              f"and {metric[~matched].median():,.1f} {unit} elsewhere in this comparison.")
    print(f"On held-out projects, the rule model averaged {scores.mean():.0%} accuracy "
          "when both groups counted equally (chance benchmark 50%).")
    if scores.mean() <= 0.5:
        print("Treat the pattern as tentative because it did not predict well on held-out projects.")


def main():
    size, effort, defects = GOALS
    projects = load_customers("nasa93dem.csv")
    projects = projects.loc[projects[size].gt(0)]

    costs = projects.loc[projects[effort].gt(0)]
    expected = np.exp(cross_val_predict(
        LinearRegression(), np.log(costs[[size]]), np.log(costs[effort]),
        cv=KFold(n_splits=5, shuffle=True, random_state=42),
    ))
    ratio = costs[effort] / expected
    cutoff = ratio.quantile(0.75)
    comparable = (ratio <= 1) | (ratio >= cutoff)
    print("1. What do the most over-budget projects have in common?")
    print("The archive has no approved budgets. The benchmark is typical effort for the "
          "same code size, estimated from other projects.")
    print(f"The comparison uses the highest quarter of actual-to-expected effort ratios "
          f"({cutoff:.2f} times expected or more) and projects at or below expected effort.")
    explain(costs.loc[comparable], ratio[comparable], ratio[comparable].ge(cutoff),
            "times the expected effort")

    quality = projects.loc[projects[defects].ge(0)]
    density = quality[defects] / quality[size]
    cutoff = density.quantile(0.75)
    print("\n2. Why do some projects have far more bugs per thousand lines?")
    print(f"The high-density group starts at {cutoff:,.1f} recorded defects per thousand "
          "lines, the upper-quarter cutoff. The comparison includes all lower-density projects.")
    explain(quality, density, density.ge(cutoff), "recorded defects per thousand lines")
    print("These are historical associations. The archive cannot establish what caused "
          "the defects or how many were found after release.")


if __name__ == "__main__":
    main()
