"""Search a limited number of NASA93 files for staffing and process choices."""

import pandas as pd

from demo_nasa93_01_remember import LEVELS, OUTCOMES
from demo_nasa93_02_guess import effort_defect_model, load_customers, planning_ratings
from demo_nasa93_04_flow import TARGETS, estimate, fit_estimator
from demo_nasa93_06_justify import RATING_LABELS

SIZE = "Kloc+"
SETUP = ["team", "acap", "pcap", "apex", "pmat", "tool", "sced"]
LOOKUP_LIMIT = 20


def balanced_score(outcomes):
    return outcomes.assign(**{target: -outcomes[target] for target in TARGETS}).rank(
        pct=True
    ).mean(axis=1)


def search(ratings, read_outcomes):
    flight = ratings["rely"].eq("vh")
    opened = flight[flight].sample(n=4, random_state=42).index.union(
        flight[~flight].sample(n=8, random_state=42).index
    )
    outcomes = read_outcomes(opened)
    while len(outcomes) < LOOKUP_LIMIT:
        remaining = ratings.drop(index=outcomes.index)
        training = ratings.loc[outcomes.index]
        models = fit_estimator(training, outcomes)
        size_model = effort_defect_model(training).fit(training, outcomes[SIZE])
        predicted = pd.DataFrame(estimate(models, remaining), index=remaining.index,
                                 columns=TARGETS)
        predicted[SIZE] = size_model.predict(remaining)
        overall = balanced_score(predicted[list(OUTCOMES)]).idxmax()

        # Each round also reviews a very-high-reliability precedent, favoring
        # low predicted defects among the lower-effort options.
        flight_predictions = predicted.loc[flight & flight.index.isin(remaining.index)]
        flight_predictions = flight_predictions.drop(index=overall, errors="ignore")
        affordable = flight_predictions.nsmallest(3, "Effort-")
        batch = [overall, affordable["Defects-"].idxmin()] if len(affordable) else [overall]
        outcomes = pd.concat([outcomes, read_outcomes(batch[:LOOKUP_LIMIT - len(outcomes)])])
    return outcomes


def describe_setup(ratings):
    for field in SETUP:
        label = RATING_LABELS[field]
        level = ratings[field]
        detail = "compressed" if field == "sced" and level == "l" else LEVELS.get(level, level)
        print(f"  {label.capitalize()} — {detail}")


def flight_choice(ratings, outcomes):
    flight = ratings.loc[ratings["rely"].eq("vh")]
    precedents = outcomes.loc[outcomes.index.intersection(flight.index)]
    size = precedents[SIZE].median()
    cap = precedents["Effort-"].quantile(0.75)

    bundles = flight[SETUP].dropna().drop_duplicates()
    context = flight.drop(columns=SETUP).mode().iloc[0]
    proposals = bundles.assign(**context.to_dict()).reindex(columns=ratings.columns)
    # Historical delivered size serves as a proxy for planned scope here.
    models = fit_estimator(ratings.loc[outcomes.index].assign(**{SIZE: outcomes[SIZE]}),
                           outcomes)
    predictions = pd.DataFrame(estimate(models, proposals.assign(**{SIZE: size})),
                               index=proposals.index, columns=TARGETS)
    affordable = predictions.loc[predictions["Effort-"].le(cap)]

    print("\n2. Which setup should Morgan choose for a failure-critical flight project?")
    print("Use very high required reliability as the flight proxy. The archive has no flight flag.")
    print(f"Assume {size:,.1f} thousand lines and a cap of {cap:,.1f} staff-months, "
          f"using the median size and upper-quartile effort of the {len(precedents)} "
          "very-high-reliability files reviewed.")
    print(f"Compared {len(bundles)} staffing and process setups seen in very-high-reliability "
          "records, holding scope and other ratings fixed at the assumed values.")
    if affordable.empty:
        print("No setup meets the assumed staffing cap. The lowest-effort setup is:")
        choice = predictions.sort_values(TARGETS).iloc[0]
    else:
        print(f"Of the {len(affordable)} setups within the assumed cap, this one has "
              "the fewest predicted defects:")
        choice = affordable.sort_values(TARGETS[::-1]).iloc[0]
    describe_setup(proposals.loc[choice.name])
    print(f"Planning estimate — {choice['Effort-']:,.1f} staff-months "
          f"and {choice['Defects-']:,.0f} expected defects.")
    print("The defect figures are expert estimates. Treat this ranking as a planning "
          "shortlist and verify reliability through flight assurance and testing.")


def main():
    projects = load_customers("nasa93dem.csv")
    ratings = planning_ratings(projects)
    outcomes = search(ratings, lambda rows: projects.loc[rows, list(OUTCOMES)])
    best = balanced_score(outcomes).idxmax()
    size, effort, defects = outcomes.loc[best]

    print("1. Which setup had the best overall results with a small file review?")
    print(f"Reviewed outcomes from {len(outcomes)} of {len(projects)} projects. "
          "The search started with 12 randomly selected files, including four "
          "with very high required reliability, then used estimates from those "
          "files to pick promising records to open next.")
    print("The search used planning ratings from the CSV index. File reviews here "
          "count each record whose outcomes the search used.")
    print(f"Start with project {projects.at[best, 'idX']} (CSV line "
          f"{projects.at[best, 'csv_line']}). It ranked highest among the files "
          "opened, giving equal weight to more delivered code, fewer staff-months "
          "and fewer expected defects.")
    describe_setup(ratings.loc[best])
    print(f"Recorded results — {size:,.1f} thousand lines, {effort:,.1f} staff-months "
          f"and {defects:,.0f} expected defects.")
    print("Use this setup as a precedent. Project scope and constraints can affect the results.")
    flight_choice(ratings, outcomes)


if __name__ == "__main__":
    main()
