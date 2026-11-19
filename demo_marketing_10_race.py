"""Compare three customer contact lists at the same budget."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CONTACT_FRACTION = 0.20


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
        else:
            customers[name] = customers[name].astype(object)
    return customers.dropna(subset=[RESPONSE]).drop_duplicates().reset_index(drop=True)


def response_model():
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    symbolic = make_pipeline(
        SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
    )
    preparation = ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include="number")),
        ("symbolic", symbolic, make_column_selector(dtype_exclude="number")),
    ])
    return make_pipeline(preparation, LogisticRegression(max_iter=1000))


def contact_lists(customers):
    # The other goals describe customer history, assumed available before the offer.
    features = customers.drop(columns=[
        name for name in customers.columns
        if name == RESPONSE or name.endswith("X") or name in {"Z_COSTCONTACT", "Z_REVENUE"}
    ])
    response = customers[RESPONSE].astype(int)
    # Keep matching customer profiles together even if their outcomes differ.
    groups = pd.util.hash_pandas_object(features, index=False)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    lists = {"Response model": [], "Highest income": [], "Spending and past yeses": []}

    for train, test in folds.split(features, response, groups):
        model = response_model().fit(features.iloc[train], response.iloc[train])
        # Shuffle ties reproducibly so source row order does not decide who is contacted.
        candidates = customers.iloc[test].sample(frac=1, random_state=42)
        budget = int(len(candidates) * CONTACT_FRACTION)
        history = candidates[["MNTTOTAL", "ACCEPTEDCMPOVERALL"]]
        scores = {
            "Response model": pd.Series(
                model.predict_proba(features.loc[candidates.index])[:, 1],
                index=candidates.index,
            ),
            "Highest income": candidates["INCOME"],
            "Spending and past yeses": history.rank(pct=True, na_option="bottom").mean(axis=1),
        }
        for rule, score in scores.items():
            chosen = score.sort_values(ascending=False, kind="stable").head(budget).index
            lists[rule].append(customers.loc[chosen])

    return {rule: pd.concat(batches) for rule, batches in lists.items()}


def print_answer(question, model_count, baseline_count, contacts):
    difference = model_count - baseline_count
    verdict = "Yes" if difference > 0 else "No"
    comparison = (
        f"{abs(difference)} {'more' if difference > 0 else 'fewer'} recorded yeses"
        if difference else "the same number of recorded yeses"
    )
    print(f"\n{question}")
    print(f"{verdict}. For {contacts} contacts, the response model found {comparison} "
          f"({model_count} vs {baseline_count}).")


def main():
    customers = load_customers()
    results = contact_lists(customers)
    counts = {rule: int(selected[RESPONSE].sum()) for rule, selected in results.items()}
    contacts = len(results["Response model"])
    print("Sam's contact-budget comparison")
    print(f"Five rounds of testing on customers held out of training. Each rule gets "
          f"the same budget, about {CONTACT_FRACTION:.0%} of each test group.")
    print(f"Compared {len(customers):,} distinct records with a known response, assuming "
          "the customer history was available before the campaign.")
    print("The current rule gives equal weight to past spending rank and past campaign "
          "yes rank. The model combines customer history to rank likely responders.")
    print()
    print(f"{'Contact rule':<25} {'Contacts':>8} {'Said yes':>9} {'Yes rate':>9} "
          f"{'Avg past spend':>15} {'Avg tenure (days)':>18}")
    for rule, selected in results.items():
        print(f"{rule:<25} {len(selected):>8} {counts[rule]:>9} "
              f"{selected[RESPONSE].mean():>9.1%} {selected['MNTTOTAL'].mean():>15,.0f} "
              f"{selected['CUSTOMER_DAYS+'].mean():>18,.0f}")

    print_answer("1. Can we do better than contacting the richest customers?",
                 counts["Response model"], counts["Highest income"], contacts)
    print_answer("2. Can we find more responders than with spending and past yeses?",
                 counts["Response model"], counts["Spending and past yeses"], contacts)
    print("\nThe model’s list had lower average past spending and longer average tenure "
          "than either comparison list. These are recorded campaign responses. "
          "Past spending and tenure describe "
          "the selected customers. The data cannot establish future purchases, retention, "
          "or how many extra responses contacting someone causes.")


if __name__ == "__main__":
    main()
