"""Compare customer groups for the last campaign and for online shopping."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FREQUENT_VISITS = 7
FEW_WEB_PURCHASES = 2
PAST_CAMPAIGNS = ("ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
                  "ACCEPTEDCMP4", "ACCEPTEDCMP5")

# Use one spending total and keep each question's defining fields out of
# its comparisons. Channel counts help distinguish channel choice from low buying.
PROFILE_FIELDS = (
    ("INCOME", "Recorded income"),
    ("RECENCY", "Days since last purchase"),
    ("CUSTOMER_DAYS+", "Days as a customer"),
    ("NUMSTOREPURCHASES+", "Store purchases"),
    ("NUMCATALOGPURCHASES+", "Catalog purchases"),
    ("MNTTOTAL", "Total recorded spend"),
    ("children", "Customers with children at home"),
    ("teens", "Customers with teenagers at home"),
    ("past_campaign", "Customers who accepted an earlier campaign"),
)


def summarize(values):
    summary = ezr.Num()
    for value in values:
        ezr.add(summary, value)
    return summary


def show_profile(index, focus, comparison, fields):
    differences = []
    for name, label in fields:
        at = index[name]
        left = summarize(row[at] for row in focus)
        right = summarize(row[at] for row in comparison)
        if not left.n or not right.n:
            continue
        spread = ((ezr.div(left) ** 2 + ezr.div(right) ** 2) / 2) ** 0.5
        first, second = ezr.mid(left), ezr.mid(right)
        score = abs(first - second) / (spread or 1)
        if name in ("children", "teens", "past_campaign"):
            values = f"{first:.1%} vs. {second:.1%}"
        else:
            values = f"{first:,.1f} vs. {second:,.1f} on average"
        differences.append((score, f"  - {label} — {values}"))
    for _, line in sorted(differences, reverse=True)[:4]:
        print(line)


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    index = {col.txt: col.at for col in table.cols.values()}
    past = [index[name] for name in PAST_CAMPAIGNS]
    rows = []
    for row in table.rows:
        kids, teens = (row[index[name]] for name in ("KIDHOME", "TEENHOME"))
        flags = [row[at] for at in past]
        accepted = 1 if 1 in flags else "?" if "?" in flags else 0
        rows.append(row + [
            "?" if kids == "?" else int(kids > 0),
            "?" if teens == "?" else int(teens > 0),
            accepted,
        ])
    index.update(zip(("children", "teens", "past_campaign"),
                     range(len(table.names), len(table.names) + 3)))

    response = index["RESPONSE+"]
    ignored = [row for row in rows if row[response] == 0]
    responded = [row for row in rows if row[response] == 1]
    print("1. What did customers who ignored the last campaign have in common?")
    known_response = len(ignored) + len(responded)
    if ignored and responded:
        print(f"{len(ignored):,} of {known_response:,} customers with a recorded "
              f"response ({len(ignored) / known_response:.1%}) did not accept.")
        print(f"Largest differences, comparing {len(ignored):,} nonresponders "
              f"with {len(responded):,} responders.")
        show_profile(index, ignored, responded, PROFILE_FIELDS + (
            ("NUMWEBPURCHASES+", "Website purchases"),
            ("NUMWEBVISITSMONTH+", "Monthly website visits"),
        ))
    else:
        print("There are too few recorded outcomes to compare responders and nonresponders.")

    visits = index["NUMWEBVISITSMONTH+"]
    purchases = index["NUMWEBPURCHASES+"]
    frequent = [row for row in rows if row[visits] != "?"
                and row[visits] >= FREQUENT_VISITS and row[purchases] != "?"]
    few = [row for row in frequent if row[purchases] <= FEW_WEB_PURCHASES]
    more = [row for row in frequent if row[purchases] > FEW_WEB_PURCHASES]

    print("\n2. Why do some frequent website visitors rarely buy online?")
    if few and more:
        print(f"Among {len(frequent):,} customers with at least {FREQUENT_VISITS} "
              f"monthly visits and a recorded web purchase count, {len(few):,} "
              f"({len(few) / len(frequent):.1%}) made {FEW_WEB_PURCHASES} or fewer "
              "recorded website purchases.")
        print(f"Largest differences, comparing those {len(few):,} customers "
              f"with {len(more):,} visitors who also met that visit threshold and bought "
              "online more often.")
        show_profile(index, few, more, PROFILE_FIELDS)
        channels = [index[name] for name in ("NUMSTOREPURCHASES+", "NUMCATALOGPURCHASES+")]
        for at in channels:
            first = summarize(row[at] for row in few)
            second = summarize(row[at] for row in more)
            if not (first.n and second.n and ezr.mid(first) < ezr.mid(second)):
                break
        else:
            print("These visitors bought less in stores and through catalogs too, "
                  "suggesting lower buying activity across channels.")
        print("These records show shopping patterns. They do not capture why "
              "customers visited or what happened during a visit.")
    else:
        print("There are too few frequent visitors with purchase counts to compare the groups.")


if __name__ == "__main__":
    main()
