"""Choose software setups with a limited number of historical outcome lookups."""

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.impute import SimpleImputer

from demo_nasa93_04_flow import START, TARGETS, load_customers, proposal_inputs
from demo_nasa93_05_blame import LABELS, RATINGS


GOALS = ["Kloc+", *TARGETS]
SETUP = ["team", "pmat", "resl", "acap", "pcap", "tool"]
LEVELS = list(RATINGS.values())


def surrogate():
    return GaussianProcessRegressor(
        kernel=RBF(length_scale=3), optimizer=None, alpha=0.25, normalize_y=True
    )


def review_files(inputs, outcomes, critical):
    """Simulate opening a file only when its outcomes are requested."""
    seed = critical.sample(n=4, random_state=42).index
    rest = inputs.drop(index=critical.index).sample(n=6, random_state=42).index
    reviewed = outcomes.loc[seed.append(rest)].copy()
    signed = np.array([1, -1, -1])
    initial = np.log1p(reviewed) * signed
    center, scale = initial.mean(), initial.std().replace(0, 1)

    def scores(records):
        return ((np.log1p(records) * signed - center) / scale).mean(axis=1)

    model = surrogate()
    for _ in range(START - len(reviewed)):
        remaining = inputs.drop(index=reviewed.index)
        if remaining.empty:
            break
        model.fit(inputs.loc[reviewed.index], scores(reviewed))
        mean, spread = model.predict(remaining, return_std=True)
        next_file = remaining.index[np.argmax(mean + spread)]
        reviewed = pd.concat([reviewed, outcomes.loc[[next_file]]])
    return reviewed, scores(reviewed).idxmax()


def describe_setup(profile):
    return ", ".join(f"{LEVELS[int(profile[field])]} {LABELS[field]}" for field in SETUP)


def choose_flight(inputs, reviewed, critical):
    precedents = reviewed.loc[reviewed.index.intersection(critical.index)]
    size = precedents["Kloc+"].median()
    budget = precedents["Effort-"].median()

    # Keep the project context fixed and substitute complete historical setup bundles.
    context = critical.drop(columns=SETUP).mode().iloc[0]
    candidates = critical[SETUP].drop_duplicates().assign(**context.to_dict())
    training = inputs.loc[reviewed.index].assign(log_size=np.log1p(reviewed["Kloc+"]))
    candidates = candidates.assign(log_size=np.log1p(size))[training.columns]
    model = surrogate().fit(training, np.log1p(reviewed[TARGETS]))
    estimates = pd.DataFrame(
        np.expm1(model.predict(candidates)), index=candidates.index, columns=TARGETS
    )
    feasible = estimates.loc[estimates["Effort-"].le(budget)]

    print("\nWhich setup should Morgan consider for a critical flight project?")
    print(f"Assume very high required reliability and {size:,.1f} thousand lines of code. "
          f"The provisional ceiling is {budget:,.1f} staff-months. Both figures use "
          f"medians from the {len(precedents)} very-high-reliability files reviewed.")
    print(f"The model compares {len(candidates)} historical team and process setups for "
          "the same assumed project, using the most common remaining ratings "
          "among very-high-reliability projects.")
    if feasible.empty:
        line = estimates["Effort-"].idxmin()
        print("No setup fits the provisional ceiling. The lowest-effort option is")
    else:
        line = feasible.sort_values(["Defects-", "Effort-"]).index[0]
        print(f"Of {len(feasible)} setups within the ceiling, the fewest expected defects "
              "come from")
    effort, defects = estimates.loc[line]
    print(f"  {describe_setup(candidates.loc[line])}.")
    print(f"  Estimated effort is {effort:,.1f} staff-months, with {defects:,.0f} expected defects.")


def main():
    projects = load_customers("nasa93dem.csv")
    ratings = proposal_inputs(projects)
    inputs = SimpleImputer(strategy="most_frequent").set_output(transform="pandas").fit_transform(ratings)
    critical = inputs.loc[ratings["rely"].eq(list(RATINGS).index("vh"))]
    reviewed, winner = review_files(inputs, projects[GOALS], critical)

    size, effort, defects = reviewed.loc[winner]
    print("Which historical setup delivered the best balance with a small file review?")
    print(f"Opened {len(reviewed)} of {len(projects)} project files in a simulated review. "
          "Started with ten sampled files, including four with very high required "
          "reliability, then looked up projects the model rated promising or uncertain.")
    print(f"The best balance among reviewed files came from project "
          f"{projects.at[winner, 'idX']} (CSV line {winner}).")
    print(f"  {describe_setup(inputs.loc[winner])}.")
    print(f"  It delivered {size:,.1f} thousand lines, used {effort:,.1f} staff-months, "
          f"and had {defects:,.0f} expected defects.")
    print("The comparison gives equal weight to more code, less effort and fewer defects "
          "after adjusting for the spread in each measure in the first ten files.")

    choose_flight(inputs, reviewed, critical)
    print("\nReliability ratings stand in for flight criticality. Defect counts are "
          "historical expert estimates. The comparison cannot establish actual "
          "shipped bugs or guarantee that the new project will meet its budget.")


if __name__ == "__main__":
    main()
