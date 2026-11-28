"""Estimate software effort and defects from historical NASA projects."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.neighbors import NearestNeighbors


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
OUTCOMES = ("Effort-", "Defects-")


def planning_estimate(history, outcome, kloc):
    projects = history.dropna(subset=[outcome])
    if kloc is not None:
        projects = projects.loc[projects["Kloc+"] > 0]

    if projects.empty:
        raise ValueError(f"No usable historical projects for {outcome}.")

    if kloc is not None:
        # Log size compares projects by size ratios rather than absolute gaps.
        sizes = np.log(projects[["Kloc+"]].to_numpy())
        neighbors = NearestNeighbors(n_neighbors=min(15, len(projects)))
        neighbors.fit(sizes)
        indices = neighbors.kneighbors([[np.log(kloc)]], return_distance=False)[0]
        projects = projects.iloc[indices]

    model = DummyRegressor(strategy="median")
    model.fit(np.zeros((len(projects), 1)), projects[outcome])
    return model.predict([[0]])[0], len(projects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kloc", type=float, help="estimated thousands of lines of code")
    args = parser.parse_args()
    if args.kloc is not None and (not np.isfinite(args.kloc) or args.kloc <= 0):
        parser.error("--kloc must be a positive, finite number")

    # Kloc+ is a size input here. Effort- and Defects- are the two outcomes.
    history = pd.read_csv(DATA, na_values="?", skipinitialspace=True)
    effort, effort_count = planning_estimate(history, OUTCOMES[0], args.kloc)
    defects, defect_count = planning_estimate(history, OUTCOMES[1], args.kloc)

    if args.kloc is None:
        print("No details were supplied for the proposed project. These starting estimates use historical NASA project medians.")
    else:
        print(f"For a project of {args.kloc:g} thousand lines of code, these estimates use medians from the closest historical projects by size.")
        sizes = history["Kloc+"].dropna()
        if args.kloc < sizes.min() or args.kloc > sizes.max():
            print(f"The proposed size falls outside the historical range of {sizes.min():g} to {sizes.max():g} thousand lines.")

    print(f"Budget about {effort:,.1f} staff-months (based on {effort_count} projects).")
    print(f"QA should plan for about {defects:,.0f} defects (based on {defect_count} projects).")
    print("To turn the defect estimate into a tester headcount, use your team's defect workload and available testing time.")


if __name__ == "__main__":
    main()
