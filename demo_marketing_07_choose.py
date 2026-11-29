"""Build two outreach shortlists with a small response lookup budget."""

from pandas import Series
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS, RESPONSE, signup_columns
from demo_marketing_05_blame import EARLIER


SHORTLIST = 10
STARTER = 40
BATCH = 10
LOOKUP_LIMIT = 150
STABLE_CHECKS = 3


def choose(customers):
    fields = signup_columns(customers) + list(CHANNELS.values()) + [
        "RECENCY", "MNTTOTAL", "CUSTOMER_DAYS+", *EARLIER,
    ]
    profiles = customers[fields]
    families = customers["KIDHOME"].gt(0) | customers["TEENHOME"].gt(0)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression())
    pending = profiles.sample(frac=1, random_state=42).index
    batch = pending[:STARTER]
    answers = {}
    looked_up = 0
    scores = previous = None
    stable = 0

    while len(batch):
        outcomes = customers.loc[batch, RESPONSE]
        answers.update(outcomes[outcomes.isin([0, 1])].items())
        looked_up += len(batch)
        pending = pending.drop(batch)
        if len(set(answers.values())) == 2:
            model.fit(profiles.loc[list(answers)], list(answers.values()))
            scores = Series(model.predict_proba(profiles)[:, 1], index=profiles.index)
            shortlists = (set(scores.nlargest(SHORTLIST).index),
                          set(scores[families].nlargest(SHORTLIST).index))
            stable = stable + 1 if shortlists == previous else 0
            if stable == STABLE_CHECKS:
                break
            previous = shortlists
            # Ask about profiles where the current classifier is least certain.
            uncertainty = scores.loc[pending].sub(0.5).abs()
            pending = uncertainty.sort_values(kind="stable").index
        batch = pending[:min(BATCH, LOOKUP_LIMIT - looked_up)]

    return scores, families, looked_up, stable == STABLE_CHECKS


def print_shortlist(title, scores):
    print(f"\n{title}")
    for rank, line in enumerate(scores.nlargest(SHORTLIST).index, start=1):
        print(f"  {rank:>2}. CSV line {line}")


def main():
    customers = load_customers()
    scores, families, looked_up, settled = choose(customers)
    print(f"Checked {looked_up:,} last-campaign records for a response out of "
          f"{len(customers):,} customer records ({looked_up / len(customers):.1%}).")
    if scores is None:
        print("The records checked did not include both responders and nonresponders, "
              "so there is too little information to rank either list.")
        return
    print(f"Started with {STARTER} randomly chosen records, then spent the remaining "
          "lookups on customers the model was most unsure about.")
    if settled:
        print(f"Stopped after the same customers stayed on both lists for "
              f"{STABLE_CHECKS} updates in a row.")
    else:
        print(f"Used a cap of {LOOKUP_LIMIT} checks, with an option to stop early "
              f"if both lists kept the same customers for {STABLE_CHECKS} updates.")
    print("Each list starts with the customer most likely to respond according to the model. "
          "CSV line 1 is the header.")
    print_shortlist("1. First contacts for a general campaign", scores)
    print_shortlist("2. First contacts for the family campaign", scores[families])
    print("\nThe family list includes households with a child or teenager at home. "
          "Estimates use shopping history and earlier offers as a guide to response "
          "for both campaigns.")


if __name__ == "__main__":
    main()
