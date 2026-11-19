"""Choose a discount pilot and benchmark churn for a second phone line."""

from collections import defaultdict
from itertools import product

import ezr
from demo_telco_01_remember import DATA, tenure_band
from demo_telco_04_remember_guess import churn_rate
from demo_telco_05_blame import matched_comparison
from demo_telco_07_blame import MONTHLY

DEMOGRAPHICS = ("SeniorCitizen", "partner", "dependents")
ELIGIBLE_GROUPS = set(product((0, 1), ("Yes", "No"), ("Yes", "No")))
DISCOUNT = 0.10


def discount_answer(rows, column):
    demographic = [column(name) for name in DEMOGRAPHICS]
    bill, churn = map(column, (MONTHLY, "churn"))
    groups = defaultdict(ezr.Sym)
    monthly_cost = defaultdict(float)
    active = defaultdict(int)
    for row in rows:
        group = tuple(row[at] for at in demographic)
        if group not in ELIGIBLE_GROUPS or not isinstance(row[bill], (int, float)):
            continue
        ezr.add(groups[group], row[churn])
        if row[churn] == "No":
            active[group] += 1
            monthly_cost[group] += DISCOUNT * row[bill]

    print("Who should get the 10% monthly discount?")
    candidates = [group for group in groups if monthly_cost[group] > 0]
    if not candidates:
        print("  No eligible customers had usable billing records.")
        return

    winner = max(candidates, key=lambda group:
                 churn_rate(groups[group]) * active[group] / monthly_cost[group])
    senior, partner, dependents = winner
    age = "Senior customers" if senior else "Customers who are not seniors"
    household = ("with" if partner == "Yes" else "without") + " a partner"
    family = ("with" if dependents == "Yes" else "without") + " dependents"
    outcomes = groups[winner]
    cost = monthly_cost[winner]
    print(f"  Pilot the discount with {age.lower()} {household} and {family}.")
    print(f"  Historically, {churn_rate(outcomes):.1%} of {outcomes.n:,} customers "
          "in this group left.")
    print(f"  Offering it to all {active[winner]:,} customers recorded as staying "
          f"would cost about ${cost:,.0f} per month (${cost / active[winner]:.2f} each).")
    print("  We compared groups by senior status, partner status and dependents. This group")
    print("  had the most historical churn risk per discount dollar, assuming the offer")
    print("  prevents the same share of would-be departures in each group.")
    print("  Use a randomly selected comparison group to measure how many departures")
    print("  the discount actually prevents. The file has no record of this offer.")


def line_answer(rows, column):
    senior, phone, line, tenure, churn = map(
        column, ("SeniorCitizen", "phoneService", "multipleLines", "tenure", "churn")
    )
    controls = [column(name) for name in ("contract", "internetService", "partner", "dependents")]
    groups = defaultdict(lambda: defaultdict(ezr.Sym))
    for row in rows:
        if row[senior] != 1 or row[phone] != "Yes" or row[line] not in ("Yes", "No"):
            continue
        profile = tuple(row[at] for at in controls)
        if any(value in ("?", "") for value in (*profile, row[tenure])):
            continue
        ezr.add(groups[profile, tenure_band(row[tenure])][row[line]], row[churn])

    print("\nWould a free additional phone line reduce senior churn?")
    pairs = [(group["No"], group["Yes"]) for group in groups.values() if len(group) == 2]
    if not pairs:
        print("  There were no comparable seniors with and without multiple lines.")
        return

    single, multiple, p = matched_comparison(pairs)
    count = sum(a.n + b.n for a, b in pairs)
    print(f"  Among {count:,} comparable senior phone customers, {single:.1%} with one")
    print(f"  line left versus {multiple:.1%} with multiple lines "
          f"({abs(single - multiple) * 100:.1f} percentage points "
          f"{'lower' if multiple <= single else 'higher'} with multiple lines).")
    print("  We compared seniors on the same contract and internet service, with the")
    print("  same partner and dependent status and similar time as a customer.")
    if p >= 0.05:
        print("  The gap could be due to chance.")
    print("  The improvement from a free line is unknown. The records show how many")
    print("  lines customers had. A randomized offer to seniors with one line would")
    print("  measure the effect of making the second line free.")


def main():
    source = ezr.csv(str(DATA))
    column = next(source).index
    churn = column("churn")
    rows = [row for row in source if row[churn] in ("Yes", "No")]
    discount_answer(rows, column)
    line_answer(rows, column)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
