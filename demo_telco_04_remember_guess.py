"""Prioritize retention outreach and estimate churn from similar accounts."""

import argparse
import json
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
EXAMPLE = {
    "tenure": 1,
    "contract": "Month_to_month",
    "internetService": "Fiber_optic",
    "techSupport": "No",
    "onlineSecurity": "No",
    "paperlessBilling": "Yes",
    "paymentMethod": "Electronic_check",
    "MonthlyCharges": 85.0,
}
# Keep the model usable with information available for a newly opened account.
FEATURES = {
    "tenure": "Tenure",
    "contract": "contract",
    "internetService": "internetService",
    "techSupport": "techSupport",
    "onlineSecurity": "onlineSecurity",
    "paperlessBilling": "paperlessBilling",
    "paymentMethod": "paymentMethod",
    "MonthlyCharges": "MonthlyCharges",
}
HEADER = [*FEATURES.values(), "Churn+"]


def load_accounts():
    source = ezr.csv(str(DATA))
    names = next(source)
    # Monthly charges are a predictor here. The only training outcome is churn.
    positions = [names.index("MonthlyCharges-" if name == "MonthlyCharges" else name)
                 for name in FEATURES]
    id_at = names.index("customerID")
    churn_at = names.index("churn")
    return [
        (row[id_at], [*(row[at] for at in positions), int(row[churn_at] == "Yes")])
        for row in source
        if row[churn_at] in ("Yes", "No")
    ]


def fit(accounts):
    table = ezr.Tbl([HEADER, *(row for _, row in accounts)])
    return ezr.tree(table, table.rows)


def observed_rate(rows):
    return sum(row[-1] for row in rows) / len(rows)


def outreach(accounts, baseline):
    # Each historical account is scored by a tree trained on other accounts.
    shuffled = accounts.copy()
    Random(ezr.the.Seed).shuffle(shuffled)
    halves = shuffled[::2], shuffled[1::2]
    monthly_at = HEADER.index("MonthlyCharges")
    bills = sorted(row[monthly_at] for _, row in accounts if row[monthly_at] != "?")
    cutoff = bills[3 * len(bills) // 4]
    candidates = []
    for train, test in (halves, halves[::-1]):
        model = fit(train)
        for account, row in test:
            bill = row[monthly_at]
            if row[-1] == 0 and bill != "?" and bill >= cutoff:
                risk = observed_rate(ezr.leaf(model, row).rows)
                if risk > baseline:
                    candidates.append((bill * risk, account, bill, risk))

    print("Which high-paying customers should we contact first?")
    print(f"Among accounts recorded as staying, {len(candidates):,} had monthly bills")
    print(f"of at least ${cutoff:,.2f} (the top-quarter cutoff) and estimated churn")
    print(f"above the overall recorded churn rate of {baseline:.0%}.")
    print("Start with these accounts, ranked by monthly bill times estimated churn.")
    for exposure, account, bill, risk in sorted(candidates, reverse=True)[:10]:
        print(f"  {account:<12}  ${bill:6.2f}/month   {risk:3.0%} estimated churn"
              f"   ${exposure:5.2f} risk-weighted monthly bill")


def new_customer(accounts, profile, example):
    # If a profile omits a split field, compare against both branches there.
    def comparable_rows(node):
        if not node.kids:
            return node.rows
        if row[node.at] == "?":
            return [item for child in node.kids for item in comparable_rows(child)]
        return comparable_rows(node.kids[0 if node.go(row) else 1])

    row = [profile.get(name, "?") for name in FEATURES] + ["?"]
    matches = comparable_rows(fit(accounts))
    print("\nHow likely is the new customer to leave in the next year?")
    print("The file has no dated follow-up, so a 12-month probability can't be estimated.")
    if example:
        print("Example customer: one month of tenure, month-to-month fiber plan,")
        print("$85/month, no tech support or online security, paperless electronic billing.")
    left = sum(item[-1] for item in matches)
    print(f"As a reference, {left:,} of {len(matches):,} comparable accounts"
          f" ({observed_rate(matches):.0%}) were recorded as having left.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=json.loads,
                        help="JSON object with new customer fields, such as contract, tenure, "
                             "and MonthlyCharges. Omitted fields are treated as unknown.")
    args = parser.parse_args()
    if args.profile is not None:
        if not isinstance(args.profile, dict) or not args.profile.keys() <= FEATURES.keys():
            parser.error("--profile must be a JSON object using these fields: "
                         + ", ".join(FEATURES))
        for field, value in args.profile.items():
            expected = (int, float) if FEATURES[field][0].isupper() else (str,)
            if value != "?" and (isinstance(value, bool) or not isinstance(value, expected)):
                parser.error(f"invalid value for {field}: {value!r}")

    ezr.the.Leaf = 150
    accounts = load_accounts()
    baseline = observed_rate([row for _, row in accounts])
    outreach(accounts, baseline)
    new_customer(accounts, EXAMPLE if args.profile is None else args.profile,
                 args.profile is None)


if __name__ == "__main__":
    main()
