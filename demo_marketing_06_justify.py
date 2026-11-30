"""Explain paid outreach decisions using historical marketing records."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, TENURE
from demo_marketing_04_flow import COUPON_SHARE
from demo_marketing_05_blame import LABELS

PURCHASES = "purchases"
FEATURES = [PURCHASES, TENURE, "RECENCY", "MNTTOTAL", "ACCEPTEDCMPOVERALL"]
PLAIN_NAMES = {
    **LABELS,
    PURCHASES: "Recorded purchases",
    "ACCEPTEDCMPOVERALL": "Earlier offers accepted",
}


def show_profile(line, row, response):
    values = ["Unknown" if pd.isna(value) else f"{value:,.0f}"
              for value in row[FEATURES]]
    print("    " + " | ".join([str(line + 2), *values, response]))


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates().copy()
    customers[PURCHASES] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    history, candidates = train_test_split(
        customers, test_size=0.30, random_state=42
    )
    history = history.loc[history[RESPONSE].isin([0, 1])]
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(history[FEATURES], history[RESPONSE])

    # Rank all three measures within the candidates so they share a common scale.
    measures = candidates[[PURCHASES, TENURE]].copy()
    measures["response"] = model.predict_proba(candidates[FEATURES])[:, 1]
    ranks = measures.rank(pct=True).fillna(0)
    scores = ranks.mean(axis=1).sort_values(ascending=False, kind="stable")
    slots = int(len(scores) * COUPON_SHARE)
    contact, skip = scores.iloc[:slots], scores.iloc[slots:]

    print("Who should get the limited mail and phone budget?")
    print(f"  Assuming room for {slots} of {len(scores)} customers, we give equal weight")
    print("  to where each customer ranks for recorded purchases, time as a customer,")
    print("  and estimated chance of responding. Missing purchase or tenure records")
    print("  get no credit for that measure. Time as a customer is a history measure.")
    print("  Future purchases, retention and the extra sales from outreach are unknown.")
    print("  CSV line numbers identify records. The header is line 1.")
    print(f"  The last funded customer scored {contact.iloc[-1]:.1%}.")

    print("\nWhy skip paid outreach for these customers? Three examples.")
    for index, score in skip.tail(3).items():
        row = measures.loc[index]
        print(f"  CSV line {index + 2} scored {score:.1%} overall.")
        for field, label in [(PURCHASES, "recorded purchases"), (TENURE, "days as a customer")]:
            value = row[field]
            detail = (f"{value:,.0f} {label} (ranked in the bottom "
                      f"{ranks.at[index, field]:.0%})"
                      if ranks.at[index, field] <= 0.5 else f"{value:,.0f} {label}")
            if pd.isna(value):
                detail = f"No complete record for {label}"
            print(f"    {detail}.")
        print(f"    Estimated campaign response chance was {row['response']:.1%}.")
        # Logistic regression contributions show which observed values pulled the estimate down.
        scaled = model[:-1].transform(candidates.loc[[index], FEATURES])[0]
        effects = pd.Series(scaled * model[-1].coef_[0], index=FEATURES)
        for field in effects[candidates.loc[index, FEATURES].notna()].nsmallest(2).index:
            if effects[field] < 0:
                print(f"    {PLAIN_NAMES[field]} ({candidates.at[index, field]:,.0f}) "
                      "pulled the response estimate down.")

    print("\nWho looks like the customers we'd contact? Three examples.")
    print("  Matches come from separate historical records and use purchases, tenure,")
    print("  days since last purchase, spending and earlier offers accepted.")
    print("  Each measure is scaled before matching. Missing values use the historical")
    print("  median for matching. Responses are shown after matching.")
    transform = model[:-1].transform
    neighbors = NearestNeighbors(n_neighbors=5).fit(transform(history[FEATURES]))
    examples = candidates.loc[contact.head(3).index, FEATURES]
    for index, matches in zip(examples.index, neighbors.kneighbors(
        transform(examples), return_distance=False
    )):
        print(f"  Contact CSV line {index + 2} (score {scores.at[index]:.1%}).")
        print("    CSV line | Purchases | Days as customer | Days since purchase | "
              "Spending | Earlier offers accepted | Responded")

        show_profile(index, examples.loc[index], "Outcome held back")
        similar = history.iloc[matches]
        for line, row in similar.iterrows():
            show_profile(line, row, "Yes" if row[RESPONSE] == 1 else "No")
        print(f"    {int(similar[RESPONSE].sum())} of {len(similar)} responded "
              "to the recorded campaign.")


if __name__ == "__main__":
    main()
