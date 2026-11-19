"""Prioritize a retention discount and compare phone line options for seniors."""

from collections import Counter, defaultdict

import ezr
from demo_telco_01_remember import tenure_band
from demo_telco_03_remember import DATA, churn_summary


DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {0: "Non-senior customers", 1: "Senior citizens"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}
DISCOUNT = 0.10


def choose_discount(rows, columns):
    print("Who should get the 10% monthly discount?")
    bill, churn = (columns[name] for name in ("MonthlyCharges-", "churn"))
    ranked = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [row for row in rows if row[columns[field]] == value
                     and isinstance(row[bill], (int, float)) and row[bill] > 0]
            active = [row for row in group if row[churn] == "No"]
            if active:
                left = len(group) - len(active)
                cost = DISCOUNT * sum(row[bill] for row in active)
                # Expected saves per dollar are proportional to this score if
                # the offer prevents the same share of departures in each group.
                score = (left / len(group)) * len(active) / cost
                ranked.append((score, label, left, len(group), len(active), cost))

    if not ranked:
        print("There are no demographic groups with usable billing and churn records.")
        return
    print("If the discount prevents the same share of would-be departures in every group, "
          "these are the best options per dollar of discount. Groups can overlap.")
    for rank, (_, label, left, total, active, cost) in enumerate(sorted(ranked, reverse=True)[:3], 1):
        print(f"  {rank}. {label} — {churn_summary(left, total)} historically. "
              f"Discount averages ${cost / active:,.2f} per customer per month, "
              f"or ${cost:,.2f}/month for all {active:,} customers who stayed in the snapshot.")
    print(f"Start with {max(ranked)[1].lower()}. "
          "The ranking uses historical churn as a proxy for future risk. "
          "The records do not show who would stay because of the discount.")


def compare_senior_lines(rows, columns):
    print("\nHow much would a free second phone line reduce churn among seniors?")
    senior, lines, contract, tenure, internet, churn = (
        columns[name] for name in
        ("SeniorCitizen", "multipleLines", "contract", "tenure", "internetService", "churn")
    )
    counts = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        line_status = row[lines]
        if row[senior] != 1 or line_status not in ("No", "Yes"):
            continue
        counts[line_status][row[churn]] += 1
        key = row[contract], tenure_band(row[tenure]), row[internet]
        if "?" not in key:
            groups[key][line_status][row[churn]] += 1

    for status, label in (("No", "One line"), ("Yes", "Multiple lines")):
        print(f"  {label} — {churn_summary(counts[status]['Yes'], counts[status].total())}.")
    comparable = [group for group in groups.values() if "No" in group and "Yes" in group]
    covered = sum(group["No"].total() for group in comparable)
    if covered:
        baseline = sum(group["No"]["Yes"] for group in comparable) / covered
        comparison = sum(group["No"].total() * group["Yes"]["Yes"] / group["Yes"].total()
                         for group in comparable) / covered
        gap = comparison - baseline
        print(f"  For {covered:,} of {counts['No'].total():,} one-line seniors, we could compare "
              "customers with the same contract type, similar time with the company, and "
              f"the same internet service. Churn was {baseline:.1%} with one line versus "
              f"{comparison:.1%} with multiple lines after weighting to the one-line group "
              f"({100 * abs(gap):.1f} percentage points {'higher' if gap >= 0 else 'lower'} "
              "with multiple lines).")
    print("The effect of a free second line is unknown. The records show existing line "
          "subscriptions. A randomized offer to one-line seniors would measure the effect "
          "of making the offer.")


def main():
    source = ezr.csv(DATA)
    columns = {name: at for at, name in enumerate(next(source))}
    rows = [row for row in source if row[columns["churn"]] in ("Yes", "No")]
    choose_discount(rows, columns)
    compare_senior_lines(rows, columns)


if __name__ == "__main__":
    main()
