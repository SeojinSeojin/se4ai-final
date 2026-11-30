"""Choose campaign contacts with a small budget for response lookups."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS, SIGNUP_FIELDS
from demo_marketing_04_flow import MAIL_SHARE, RESPONSE


FIELDS = [*SIGNUP_FIELDS, "RECENCY", "CUSTOMER_DAYS+", *CHANNELS, "MNTTOTAL"]
LOOKUP_BUDGET = 64
BATCH_SIZE = 16
CONTACT_SLOTS = 10


def learn_from_few_responses(pool, responses):
    """Fit on a random start, then look up responses where the ranking is uncertain."""
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(min_samples_leaf=5, random_state=42),
    )
    remaining = pool.sample(frac=1, random_state=42)
    labels = responses.iloc[:0]
    batch = remaining.head(2 * BATCH_SIZE)
    while len(batch):
        labels = pd.concat([labels, responses.loc[batch.index]])
        remaining = remaining.drop(batch.index)
        slots = min(BATCH_SIZE, LOOKUP_BUDGET - len(labels))
        known = labels[labels.isin([0, 1])]
        if known.nunique() < 2:
            batch = remaining.head(slots)
            continue

        model.fit(pool.loc[known.index], known)
        if slots == 0 or remaining.empty:
            return model, labels.index

        # Refine the ranking near the cutoff for a limited outreach budget.
        scores = score(model, remaining)
        cutoff = scores.quantile(1 - MAIL_SHARE)
        batch = remaining.loc[(scores - cutoff).abs().nsmallest(slots).index]

    raise ValueError("The response lookups did not find both yes and no answers.")


def score(model, features):
    return pd.Series(model.predict_proba(features)[:, 1], index=features.index)


def show_contacts(title, ranking, check_scores, check_responses):
    print(f"\n{title}")
    contacts = ranking.nlargest(CONTACT_SLOTS)
    print(f"First {len(contacts)} contacts in priority order, out of "
          f"{len(ranking):,} eligible records.")
    print("  CSV lines: " + ", ".join(map(str, contacts.index)))
    known = check_responses[check_responses.isin([0, 1])]
    checked = check_scores.loc[known.index]
    top = checked.nlargest(max(1, int(len(checked) * MAIL_SHARE)))
    if len(top):
        print(f"In the historical check, {known.loc[top.index].mean():.1%} of the "
              f"top {len(top)} ranked customers accepted, compared with "
              f"{known.mean():.1%} of all {len(known)} in this group.")


def main():
    customers = load_customers()
    features = customers[FIELDS]
    pool, check = train_test_split(features, test_size=0.25, random_state=42)
    model, looked_up = learn_from_few_responses(pool, customers[RESPONSE])
    ranking = score(model, features.drop(looked_up))
    check_scores = ranking.loc[check.index]
    check_responses = customers.loc[check.index, RESPONSE]
    families = customers[["KIDHOME", "TEENHOME"]].gt(0).any(axis=1)

    print(f"Built the ranking using {len(looked_up)} last-offer response lookups "
          f"from a pool of {len(pool):,} customers. Customer profiles and shopping "
          "history were available for scoring.")
    print(f"Used another {len(check):,} past responses only to check the ranking. "
          "The CSV header is line 1.")
    show_contacts("Who should Sam contact first?", ranking, check_scores, check_responses)
    show_contacts(
        "Who should Sam contact for the family campaign?",
        ranking.loc[families], check_scores.loc[families], check_responses.loc[families],
    )
    print("\nThe family list includes households with a recorded child or teen at home. "
          "It uses acceptance of the last offer to rank prospects for the new campaign.")


if __name__ == "__main__":
    main()
