"""Profile nonresponders and frequent web visitors who rarely buy online."""

from pathlib import Path

import ezr
from demo_marketing_02_guess import CHANNELS
from demo_marketing_03_certify import compare


CAMPAIGN_PROFILE = {
    "Days since last purchase": "RECENCY",
    "Total recorded spending": "MNTTOTAL",
}
BROWSER_PROFILE = {
    "In-store purchases": CHANNELS["In store"],
    "Catalog purchases": CHANNELS["By catalog"],
    "Purchases using a deal (may overlap channels)": "NUMDEALSPURCHASES+",
    "Children at home": "KIDHOME",
}
FREQUENT_VISITS = 7
FEW_WEB_PURCHASES = 2


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    columns = {name: i for i, name in enumerate(names) if not name.endswith("X")}
    response_at = columns["RESPONSE+"]
    visits_at = columns["NUMWEBVISITSMONTH+"]
    web_at = columns[CHANNELS["Online"]]

    campaign, browsers = [], []
    for row in source:
        if row[response_at] in (0, 1):
            campaign.append([*row, 1 - row[response_at]])
        visits, purchases = row[visits_at], row[web_at]
        if visits != "?" and purchases != "?" and visits >= FREQUENT_VISITS:
            browsers.append([*row, int(purchases <= FEW_WEB_PURCHASES)])

    print("What do customers who ignored the last campaign have in common?")
    ignored = sum(row[-1] for row in campaign)
    print(f"{ignored:,} of {len(campaign):,} customers with a recorded result did not respond.")
    print("Figures compare nonresponders with responders, in that order.")
    campaign_columns = {**columns, "Ignored": len(names)}
    history = compare(campaign, campaign_columns, "Ignored", 1,
                      {"Accepted at least one of five earlier campaigns": "ACCEPTEDCMPOVERALL"},
                      rates=True)
    shopping = compare(campaign, campaign_columns, "Ignored", 1, CAMPAIGN_PROFILE)
    if (history and len(shopping) == 2
            and all(clear and left < right for clear, left, right in history)
            and shopping[0][0] and shopping[0][1] > shopping[0][2]
            and shopping[1][0] and shopping[1][1] < shopping[1][2]):
        print("As a group, nonresponders were less likely to accept past offers, "
              "had gone longer since their last purchase, and spent less.")

    print("\nWhy do some frequent website visitors hardly ever buy online?")
    few = sum(row[-1] for row in browsers)
    print(f"Among {len(browsers):,} customers with at least {FREQUENT_VISITS} monthly website "
          f"visits, {few:,} had {FEW_WEB_PURCHASES} or fewer recorded online purchases.")
    print("Averages show visitors with 0–2 online purchases first, then visitors with "
          "3 or more. Both groups meet the same visit cutoff.")
    habits = compare(browsers, {**columns, "FewWebPurchases": len(names)},
                     "FewWebPurchases", 1, BROWSER_PROFILE)
    if len(habits) == len(BROWSER_PROFILE) and all(
        clear and left < right for clear, left, right in habits[:2]
    ):
        print("These visitors also bought less often in stores and by catalog. "
              "Their shopping activity was lower across all three channels.")
    print("The purchase counts cover the recorded purchase history. The file gives no "
          "purchase window or reason for an individual visit.")


if __name__ == "__main__":
    main()
