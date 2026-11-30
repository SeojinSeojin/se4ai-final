"""Explain high effort estimates and show precedents for rejected proposals."""

import pandas as pd
from sklearn.neighbors import NearestNeighbors

from demo_nasa93_04_flow import REVIEW_YEAR, TARGETS, fit_estimator, proposal_advice
from demo_nasa93_05_blame import LEVELS, RATINGS, load_customers, planning_ratings

RATING_LABELS = {
    **RATINGS,
    "prec": "familiarity with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "pcon": "personnel continuity",
    "site": "support for work across sites",
}


def explain_effort(model, proposal, typical, effort):
    alternatives = pd.concat([proposal] * len(proposal.columns), ignore_index=True)
    for i, field in enumerate(proposal.columns):
        alternatives.at[i, field] = typical[field]
    reductions = pd.Series(effort - model.predict(alternatives), index=proposal.columns)
    drivers = reductions[reductions >= 1].nlargest(3)
    if drivers.empty:
        print("  No single change to a typical rating lowered the estimate by a full staff-month.")
    for field, reduction in drivers.items():
        rating = proposal[field].iat[0]
        actual = LEVELS.get(rating, str(rating)) if pd.notna(rating) else "unknown"
        reference = LEVELS.get(typical[field], str(typical[field]))
        print(f"  With {RATING_LABELS[field]} rated {reference} instead of {actual}, "
              f"the model estimates {reduction:,.0f} fewer staff-months.")


def main():
    projects = load_customers("nasa93dem.csv")
    history = projects.loc[projects["YearX"] < REVIEW_YEAR]
    review = projects.loc[projects["YearX"] >= REVIEW_YEAR]
    ratings = planning_ratings(history)
    outcomes = history[TARGETS]
    approve_limits, reject_limits = outcomes.quantile([.50, .75]).to_numpy()
    models = fit_estimator(ratings, outcomes)
    effort_model = models[0]
    typical = ratings.mode().iloc[0].copy()
    for field in ratings.select_dtypes("number"):
        typical[field] = ratings[field].median()

    prepare = effort_model[0]
    neighbors = NearestNeighbors(n_neighbors=3).fit(prepare.transform(ratings))

    print("Budget review for Morgan")
    print(f"Use {len(history)} projects from before {REVIEW_YEAR} to review "
          f"{len(review)} later records as example proposals.")
    print(f"Reject if estimated effort exceeds {reject_limits[0]:,.0f} staff-months "
          f"or estimated defects exceed {reject_limits[1]:,.0f}.")
    print("These screening limits are the upper quartiles of the earlier records.")
    print("Defect figures in the archive are expert estimates. Release bug counts are unavailable.")
    print("The closest projects are ranked by their planning ratings. Missing ratings "
          "are filled with typical historical values.")

    for i in range(len(review)):
        record = review.iloc[[i]]
        action, (effort, defects) = proposal_advice(models, record, approve_limits, reject_limits)
        if action != "Reject":
            continue

        proposal = planning_ratings(record)
        reasons = []
        if effort > reject_limits[0]:
            reasons.append("staffing")
        if defects > reject_limits[1]:
            reasons.append("expected defects")
        print(f"\nReject project {record['idX'].iat[0]} (CSV line {record['csv_line'].iat[0]}) "
              f"for exceeding the screen on {' and '.join(reasons)}.")
        print(f"  Estimated effort is {effort:,.0f} staff-months and expected defects are {defects:,.0f}.")
        if effort > reject_limits[0]:
            print("  Why the effort estimate is high")
            print("  Each comparison changes one rating to its typical historical value. "
                  "The figures describe the model's response.")
            explain_effort(effort_model, proposal, typical, effort)

        matches = neighbors.kneighbors(prepare.transform(proposal), return_distance=False)[0]
        print("  Three closest past projects, nearest first")
        for _, past in history.iloc[matches].iterrows():
            size, used, bugs = (
                f"{past[field]:,.1f}".removesuffix(".0") if pd.notna(past[field]) else "unknown"
                for field in ("Kloc+", *TARGETS)
            )
            print(f"    Project {int(past['idX'])} (CSV line {int(past['csv_line'])}, "
                  f"{int(past['YearX'])}) used {used} staff-months, delivered "
                  f"{size} thousand lines, and had {bugs} estimated defects.")


if __name__ == "__main__":
    main()
