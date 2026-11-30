"""Find small planning changes for two example NASA software projects."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from demo_nasa93_04_flow import TARGETS, load_customers, proposal_inputs
from demo_nasa93_05_blame import LABELS
from demo_nasa93_07_choose import LEVELS, SETUP


def report(question, examples, estimates, limits, model, bundles, projects,
           target, unit):
    print(f"\n{question}")
    over = estimates[target] > limits
    if not over.any():
        print(f"None of the example projects exceeds its {unit} benchmark.")
        return

    # Pick the closest miss as a reproducible example when no project is named.
    line = (estimates[target] - limits).where(over).idxmin()
    profile = examples.loc[line]
    before, limit = estimates.at[line, target], limits.loc[line]
    print(f"Example project {projects.at[line, 'idX']} (CSV line {line}), "
          f"with {projects.at[line, 'Kloc+']:g} thousand lines of code.")
    print(f"The estimate is {before:,.2f} {unit}. The target is {limit:,.2f}.")

    steps = bundles.sub(profile[SETUP], axis="columns")
    candidates = bundles.loc[steps.ge(0).all(axis=1) & steps.gt(0).any(axis=1)]
    if not candidates.empty:
        scenarios = candidates.assign(**profile.drop(labels=SETUP).to_dict())[examples.columns]
        after = np.maximum(0, np.expm1(model.predict(scenarios)))[:, TARGETS.index(target)]
        ranked = candidates.assign(cost=steps.loc[candidates.index].sum(axis=1), after=after)
        feasible = ranked.loc[ranked["after"].le(limit)].sort_values(["cost", "after"])
        if not feasible.empty:
            row = feasible.iloc[0]
            for field in SETUP:
                if row[field] != profile[field]:
                    print(f"  Raise {LABELS[field]} from {LEVELS[int(profile[field])]} "
                          f"to {LEVELS[int(row[field])]}.")
            print(f"That is {row['cost']:.0f} rating steps in total. The new estimate "
                  f"is {row['after']:,.2f} {unit}.")
            return
    print("None of the historical setup options tested reaches the target.")


def main():
    projects = load_customers("nasa93dem.csv").dropna(subset=["Kloc+", *TARGETS])
    projects = projects.loc[projects["Kloc+"].gt(0)]
    ratings = proposal_inputs(projects).assign(log_size=np.log(projects["Kloc+"]))
    history = projects.loc[projects["YearX"].le(1984)]
    examples = ratings.loc[projects["YearX"].gt(1984)].dropna(subset=SETUP)
    training = ratings.loc[history.index]
    bundles = training[SETUP].dropna().drop_duplicates()
    density = history["Defects-"] / history["Kloc+"]
    model = make_pipeline(SimpleImputer(strategy="median"), Ridge())
    model.fit(training, np.log1p(history[TARGETS].assign(**{"Defects-": density})))
    estimates = pd.DataFrame(np.maximum(0, np.expm1(model.predict(examples))),
                             index=examples.index, columns=TARGETS)
    budgets = examples["log_size"].map(lambda size: history.loc[
        (training["log_size"] - size).abs().nsmallest(15).index, "Effort-"
    ].median())
    quality = pd.Series(density.quantile(.25), index=examples.index)

    print("The examples come from projects after 1984. The estimates and benchmarks "
          "use projects from 1984 or earlier. Each example is the closest miss "
          "above its benchmark.")
    print("The budget is the median effort of the 15 earlier projects closest in code "
          "size. The quality target is the cutoff for the best quarter of earlier "
          "projects by expected defects per thousand lines.")
    print("Each option keeps size and project requirements fixed and improves only "
          "team and process ratings, using combinations recorded in earlier projects. "
          "Each rating step counts equally because implementation costs are unavailable.")
    report("What is the smallest change that brings the proposal within budget?",
           examples, estimates, budgets, model, bundles, projects, "Effort-", "staff-months")
    report("What is the cheapest change that brings the team up to the quality benchmark?",
           examples, estimates, quality, model, bundles, projects, "Defects-",
           "expected defects per thousand lines")
    print("\nThe predicted changes reflect historical associations. Defect counts in "
          "the source are expert estimates of expected defects.")


if __name__ == "__main__":
    main()
