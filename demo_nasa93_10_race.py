"""Compare NASA93 effort estimates and staffing policies on held-out projects."""

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE
from demo_nasa93_02_guess import make_estimator, proposal_drivers
from demo_nasa93_05_blame import LEVELS, RATINGS
from demo_nasa93_08_fix import STEPS

PEOPLE = ["acap", "pcap", "pcon", "apex", "plex", "ltex"]
OUTCOMES = [EFFORT, DEFECTS]


def compare_staffing(history, check, drivers, models):
    bundles = history[PEOPLE].dropna().drop_duplicates().reset_index(drop=True)
    top = bundles.replace(STEPS).sum(axis=1).idxmax()
    scale = history[OUTCOMES].median()
    comparisons = []
    for _, profile in check[drivers].iterrows():
        candidates = bundles.assign(**profile.drop(labels=PEOPLE).to_dict())[drivers]
        predictions = pd.DataFrame({target: model.predict(candidates)
                                    for target, model in models.items()})
        pick = predictions.div(scale).mean(axis=1).idxmin()
        comparisons.append(predictions.loc[[top, pick]].set_axis(["Top-rated", "Tailored"]))

    averages = pd.concat(comparisons).groupby(level=0).mean()
    print("\n2. Is tailored staffing better than always assigning the top-rated people?")
    print(f"We tried {len(bundles)} staffing profiles seen in training on each held-out "
          "project, keeping size and all other ratings fixed.")
    print("Top-rated means the observed profile with the highest total across six "
          "capability, continuity, and experience ratings. Ties use the first such profile.")
    print("  " + ", ".join(f"{RATINGS[name]} {LEVELS[bundles.at[top, name]]}" for name in PEOPLE))
    print("Tailored staffing gives equal weight to reducing effort and defects "
          "relative to their typical levels in the training data.")
    for policy in ["Top-rated", "Tailored"]:
        effort, defects = averages.loc[policy]
        print(f"  {policy} averages {effort:,.1f} staff-months and "
              f"{defects:,.1f} expected defects per project.")

    gap = averages.loc["Tailored"] - averages.loc["Top-rated"]
    if gap.le(0).all() and gap.lt(0).any():
        print("The forecasts favor tailored staffing on these projects.")
    elif gap.ge(0).all() and gap.gt(0).any():
        print("The forecasts favor top-rated staffing on these projects.")
    elif gap.eq(0).all():
        print("The two policies tie in the forecasts.")
    else:
        print("The forecasts show a trade-off between staff-months and expected defects.")
    print("The same forecasts select and score the tailored staffing. Each historical "
          "project used one staffing profile, so any real benefit remains unverified. "
          "NASA93 defect counts are expert estimates.")


def main():
    projects = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    usable = projects.loc[projects[SIZE].gt(0)].dropna(subset=OUTCOMES)
    history, check = train_test_split(usable, test_size=0.25, random_state=42)
    drivers = [SIZE, *proposal_drivers(projects)]
    models = {target: make_estimator(drivers).fit(history[drivers], history[target])
              for target in OUTCOMES}
    model_error, defect_error = [mean_absolute_error(check[target], model.predict(check[drivers]))
                                 for target, model in models.items()]
    rate = (history[EFFORT] / history[SIZE]).median()
    size_error = mean_absolute_error(check[EFFORT], rate * check[SIZE])

    print("1. Do project ratings improve the code-size effort estimate?")
    print(f"Both methods had the recorded code size and were checked on the same "
          f"{len(check)} projects held back from training.")
    print(f"  Size alone at {rate:.1f} staff-months per 1,000 lines was off "
          f"by {size_error:,.1f} staff-months on average.")
    print(f"  Size plus project ratings was off by {model_error:,.1f} staff-months "
          "on average.")
    if model_error < size_error:
        print(f"Yes, on this check. Adding ratings cut average error by "
              f"{size_error - model_error:,.1f} staff-months.")
    elif model_error > size_error:
        print(f"No, on this check. Adding ratings raised average error by "
              f"{model_error - size_error:,.1f} staff-months.")
    else:
        print("The two methods tied on average effort error.")
    compare_staffing(history, check, drivers, models)
    print(f"At the recorded staffing levels, the model's defect forecasts were off "
          f"by {defect_error:,.1f} expected defects on average.")


if __name__ == "__main__":
    main()
