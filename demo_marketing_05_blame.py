"""Explain campaign nonresponse and low purchasing among frequent site visitors."""

from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers


def explain_group(customers, in_group, features, group_name, comparison_name):
    train, test, train_group, test_group = train_test_split(
        customers[list(features)], in_group, test_size=0.25, random_state=42,
        stratify=in_group,
    )
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression())
    model.fit(train, train_group)
    importance = permutation_importance(
        model, test, test_group, scoring="roc_auc", n_repeats=20, random_state=42,
    )
    ranked = importance.importances_mean.argsort()[::-1]
    print("The strongest clues in the records, checked on a separate sample:")
    for index in ranked[:3]:
        if importance.importances_mean[index] <= 0:
            break
        column = test.columns[index]
        group_mean = test.loc[test_group, column].mean()
        comparison_mean = test.loc[~test_group, column].mean()
        print(f"  {features[column]} averaged {group_mean:,.1f} for {group_name} "
              f"versus {comparison_mean:,.1f} for {comparison_name}.")


def main():
    customers = load_customers()
    labeled = customers[customers["RESPONSE"].isin([0, 1])]
    ignored = labeled["RESPONSE"].eq(0)
    print("WHAT DO CUSTOMERS WHO IGNORED THE LAST CAMPAIGN HAVE IN COMMON?")
    print(f"{ignored.sum():,} of {len(ignored):,} customers "
          f"({ignored.mean():.0%}) had no recorded response.")
    explain_group(labeled, ignored, {
        "RECENCY": "Days since last purchase",
        "CUSTOMER_DAYS": "Days as a customer",
        "MNTTOTAL": "Total spending",
        "NUMSTOREPURCHASES": "Store purchases",
        "NUMWEBPURCHASES": "Website purchases",
        "NUMCATALOGPURCHASES": "Catalog purchases",
        "ACCEPTEDCMPOVERALL": "Earlier campaigns accepted",
    }, "nonresponders", "responders")

    print("\nWHY DO SOME FREQUENT WEBSITE VISITORS HARDLY EVER BUY?")
    channels = ["NUMWEBPURCHASES", "NUMSTOREPURCHASES", "NUMCATALOGPURCHASES"]
    visitors = customers.loc[customers["NUMWEBVISITSMONTH"].ge(7)].dropna(subset=channels)
    purchases = visitors[channels].sum(axis=1)
    light = purchases.le(5)
    print(f"Among {len(visitors):,} customers with at least seven website visits per month, "
          f"{light.sum():,} ({light.mean():.0%}) made five or fewer recorded purchases "
          "across the website, stores and catalog combined.")
    print("The purchase reporting window is unspecified, so these counts cannot "
          "give a per-visit conversion rate.")
    explain_group(visitors, light, {
        "INCOME": "Recorded income",
        "RECENCY": "Days since last purchase",
        "KIDHOME": "Children at home",
        "TEENHOME": "Teens at home",
        "AGE": "Age",
        "CUSTOMER_DAYS": "Days as a customer",
        "NUMWEBVISITSMONTH": "Monthly website visits",
    }, "light buyers", "other frequent visitors")
    print("These patterns describe who buys less. The records cannot show what "
          "visitors came to do or what kept them from buying.")


if __name__ == "__main__":
    main()
