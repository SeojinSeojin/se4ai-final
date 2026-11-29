"""Explain example outreach decisions using historical campaign records."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CATALOG, DATA, RESPONSE, STORE, TENURE, WEB
from demo_marketing_04_flow import COUPON_SHARE
from demo_marketing_05_blame import EARLIER, PROFILE


FIELDS = {
    "RECENCY": PROFILE["RECENCY"],
    TENURE: PROFILE[TENURE],
    "Purchases": "Purchases across store, web and catalog",
    "Earlier offers": "Earlier offers accepted",
}


def describe(row):
    return ", ".join(
        f"{label.lower()} {row[field]:,.0f}" if pd.notna(row[field])
        else f"{label.lower()} unknown"
        for field, label in FIELDS.items()
    )


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2  # CSV line numbers include the header.
    customers["Purchases"] = customers[[STORE, WEB, CATALOG]].sum(axis=1, min_count=3)
    customers["Earlier offers"] = customers[EARLIER].sum(axis=1, min_count=len(EARLIER))
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])]
    history, candidates = train_test_split(
        campaign, test_size=0.25, random_state=42, stratify=campaign[RESPONSE]
    )
    columns = list(FIELDS)
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(history[columns], history[RESPONSE])
    scores = pd.Series(
        model.predict_proba(candidates[columns])[:, 1], index=candidates.index
    ).sort_values(ascending=False, kind="stable")
    slots = max(1, int(len(scores) * COUPON_SHARE))
    cutoff = scores.iloc[slots - 1]

    print(f"Example mail and phone budget covers {slots} of {len(scores)} customers.")
    print(f"Start with the highest estimated offer response. The last slot scored {cutoff:.1%}.")
    print("The estimates use shopping history, time as a customer and earlier offers.")
    print("The data track offer acceptance. Purchases and tenure describe past behavior.")

    # Compare each feature with its median in history on the model's log-odds scale.
    skipped = scores.index[-1]
    transform = model[:-1]
    medians = history[columns].median().to_frame().T
    difference = transform.transform(candidates.loc[[skipped], columns])[0]
    difference -= transform.transform(medians)[0]
    effects = difference * model[-1].coef_[0]
    print(f"\nSkip CSV line {skipped} for this round. Estimated response {scores[skipped]:.1%}.")
    print("The strongest clues that lowered this customer's estimate were:")
    for field, effect in sorted(zip(columns, effects), key=lambda pair: pair[1])[:2]:
        if effect < 0:
            print(f"  {FIELDS[field]} was {candidates.at[skipped, field]:,.0f} "
                  f"versus a typical {medians[field].iloc[0]:,.0f} in past records.")

    recommended = scores.index[0]
    neighbors = NearestNeighbors(n_neighbors=5).fit(transform.transform(history[columns]))
    positions = neighbors.kneighbors(
        transform.transform(candidates.loc[[recommended], columns]), return_distance=False
    )[0]
    similar = history.iloc[positions]
    print(f"\nContact CSV line {recommended}. Estimated response {scores[recommended]:.1%}.")
    print(f"  Customer history ({describe(candidates.loc[recommended])}).")
    print(f"  Of the five closest customers in past records, "
          f"{int(similar[RESPONSE].sum())} accepted the last offer.")
    for line, row in similar.iterrows():
        outcome = "accepted" if row[RESPONSE] == 1 else "did not accept"
        print(f"  CSV line {line} {outcome} the last offer ({describe(row)}).")


if __name__ == "__main__":
    main()
