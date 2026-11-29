"""Compare contact lists at the same budget using recorded campaign responses."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from demo_marketing_02_guess import CAMPAIGN, RESPONSE
from demo_marketing_04_flow import fit_coupon_model
from demo_marketing_07_choose import CONTACT_SLOTS, response_scores
from demo_marketing_09_spot import INCOME, SPEND


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?").dropna(subset=[RESPONSE])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_yes = richest_yes = current_yes = 0

    for train_rows, test_rows in folds.split(customers, customers[RESPONSE]):
        train, test = customers.iloc[train_rows], customers.iloc[test_rows]
        model = fit_coupon_model(train, CAMPAIGN)
        model_list = response_scores(model, test).nlargest(CONTACT_SLOTS).index
        richest_list = test[INCOME].sort_values(ascending=False, kind="stable").head(CONTACT_SLOTS).index
        # Give spending and past yeses equal weight on the same rank scale.
        current_scores = test[[SPEND, "ACCEPTEDCMPOVERALL"]].rank(
            pct=True, na_option="bottom", ascending=False
        ).mean(axis=1)
        current_list = current_scores.nsmallest(CONTACT_SLOTS).index
        model_yes += int(test.loc[model_list, RESPONSE].sum())
        richest_yes += int(test.loc[richest_list, RESPONSE].sum())
        current_yes += int(test.loc[current_list, RESPONSE].sum())

    contacts = folds.get_n_splits() * CONTACT_SLOTS
    print(f"We replayed the recorded campaign in five groups, with {CONTACT_SLOTS} "
          f"contact slots per group and {contacts} total per method.")
    print("The model learned from the other four groups before ranking each group. "
          "For your current approach, we gave total spending and past campaign yeses "
          "equal weight after ranking customers on each.")
    for question, label, baseline in [
        ("Is the model better than contacting the richest customers?", "highest-income list", richest_yes),
        ("Does the model find more responders than our current approach?", "current approach", current_yes),
    ]:
        difference = model_yes - baseline
        verdict = "Yes" if difference > 0 else "No, they tied" if difference == 0 else "No"
        print(f"\n{question}")
        print(f"{verdict}. The model found {model_yes} yeses out of {contacts} "
              f"({model_yes / contacts:.0%}), versus {baseline} out of {contacts} "
              f"({baseline / contacts:.0%}) for the {label}.")
        if difference:
            print(f"That's {abs(difference)} {'more' if difference > 0 else 'fewer'} "
                  "responders for the same number of contacts.")

    print("\nThese results measure recorded campaign yeses. Measuring extra purchases "
          "or customers retained would require tracking those outcomes in a contact trial.")


if __name__ == "__main__":
    main()
