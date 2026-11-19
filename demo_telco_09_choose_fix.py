"""Use historical churn to prioritize two retention offers."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "gender": {"Female": "women", "Male": "men"},
    "SeniorCitizen": {0: "non-senior customers", 1: "senior citizens"},
    "partner": {"Yes": "customers with a partner", "No": "customers without a partner"},
    "dependents": {"Yes": "customers with dependents", "No": "customers without dependents"},
}


@dataclass
class DiscountGroup:
    customers: int = 0
    churned: int = 0
    bills: float = 0
    churned_bills: float = 0

    @property
    def break_even(self):
        # Compare next month's revenue with and without the discount.
        return (DISCOUNT * (self.bills - self.churned_bills)
                / ((1 - DISCOUNT) * self.churned_bills))


def choose_discount(records):
    groups = defaultdict(DiscountGroup)
    for row in records:
        bill = row["MonthlyCharges-"]
        if row["churn"] not in ("Yes", "No") or bill == "?":
            continue
        for field, labels in DEMOGRAPHICS.items():
            if row[field] not in labels:
                continue
            group = groups[labels[row[field]]]
            group.customers += 1
            group.bills += bill
            if row["churn"] == "Yes":
                group.churned += 1
                group.churned_bills += bill

    label, group = min(
        ((label, group) for label, group in groups.items() if group.churned_bills),
        key=lambda item: item[1].break_even,
    )
    print("10% monthly discount")
    print(f"Pilot the discount with {label}. Among the demographic groups compared, "
          "this group has the lowest break-even hurdle on monthly bill revenue.")
    print(f"Historically, {group.churned:,} of {group.customers:,} in this group churned "
          f"({group.churned / group.customers:.1%}). Discounting every current bill "
          f"in the group would cost about ${DISCOUNT * group.bills:,.0f} per month.")
    print(f"To break even on one month's bill revenue, the offer would need to save "
          f"about {group.break_even:.1%} of the group's would-be churners, assuming "
          "the customers saved by the offer have typical bills for would-be churners. "
          "The ranking assumes the offer saves the same share of would-be churners "
          "in each group. "
          "The file has no offer results, so test against a randomly selected "
          "group receiving the usual price before rolling it out.")


def estimate_free_line(records):
    strata = defaultdict(lambda: {"No": ezr.Sym(), "Yes": ezr.Sym()})
    eligible = 0
    for row in records:
        lines = row["multipleLines"]
        if (row["SeniorCitizen"] != 1 or row["phoneService"] != "Yes"
                or lines not in ("No", "Yes") or row["churn"] not in ("Yes", "No")):
            continue
        eligible += lines == "No"
        factors = row["contract"], row["internetService"], row["tenure"]
        if "?" in factors:
            continue
        contract, internet, tenure = factors
        # Bucket tenure by year so comparable plans have enough observations.
        ezr.add(strata[contract, internet, max(0, tenure - 1) // 12][lines], row["churn"])

    matched = single_churn = 0
    expected_multi_churn = 0.0
    for groups in strata.values():
        single, multi = groups["No"], groups["Yes"]
        if single.n and multi.n:
            matched += single.n
            single_churn += single.has.get("Yes", 0)
            expected_multi_churn += single.n * multi.has.get("Yes", 0) / multi.n

    print("\nFree additional phone line for seniors")
    if not matched:
        print("The data contain no comparable groups of seniors with one and multiple lines.")
        return
    single_rate = single_churn / matched
    multi_rate = expected_multi_churn / matched
    change = multi_rate - single_rate
    direction = "higher" if change > 0 else "lower"
    print(f"Among {matched:,} of {eligible:,} seniors with one phone line who had "
          f"comparable customers with multiple lines, {single_rate:.1%} churned. "
          f"The comparable multi-line churn rate was {multi_rate:.1%}, "
          f"{100 * abs(change):.1f} percentage points {direction}.")
    print("The comparison uses the same mix of contracts, internet services and "
          "years as a customer. The file records who had multiple lines, so it "
          "cannot establish how many seniors would stay because of a free line. "
          "A randomized offer to seniors with one line would measure that effect.")


def main():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    records = [dict(zip(header, row)) for row in rows]
    choose_discount(records)
    estimate_free_line(records)


if __name__ == "__main__":
    main()
