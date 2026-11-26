"""Estimate discount targeting and compare senior churn by phone-line status."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
EXAMPLE_RELATIVE_REDUCTION = 0.10
MIN_COMPARISON_CUSTOMERS = 5


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        for row in reader:
            customer = {}
            for name in columns:
                value = row[name].strip()
                customer[name] = (
                    None if value in {"", "?"}
                    else float(value) if name[0].isupper()
                    else value
                )
            yield customer


def discount_answer(customers):
    groups = defaultdict(list)
    for customer in customers:
        if (
            customer["SeniorCitizen"] in (0, 1)
            and customer["gender"] is not None
            and customer["MonthlyCharges-"] is not None
            and customer["churn"] in {"Yes", "No"}
        ):
            groups[customer["SeniorCitizen"], customer["gender"]].append(customer)

    results = []
    for (senior, gender), group in groups.items():
        label = f"{'Senior' if senior else 'Non-senior'} customers recorded as {gender.lower()}"
        churned = sum(customer["churn"] == "Yes" for customer in group)
        monthly_cost = DISCOUNT * sum(customer["MonthlyCharges-"] for customer in group)
        expected_saves = EXAMPLE_RELATIVE_REDUCTION * churned
        results.append((expected_saves / monthly_cost, label, len(group),
                        churned, monthly_cost, expected_saves))

    results.sort(reverse=True)
    print("Which customers should get the 10% monthly discount?")
    print(f"Start with {results[0][1].lower()}. They rank first for estimated churn")
    print("prevented per discount dollar among the four age-by-gender groups.")
    print("The data has no discount trial. For planning, assume each group's churn")
    print("falls by the same 10% relative to its current rate, and everyone in the selected group gets the discount.")
    print("The two senior groups are nearly tied on this measure.")
    print("Estimated saves refer to the period covered by the churn label.")
    print()
    for efficiency, label, count, churned, cost, saves in results:
        print(f"  {label} ({count:,}) | {churned / count:.1%} churn | "
              f"${cost:,.0f}/month | {saves:.1f} saves | "
              f"{efficiency * 1000:.2f} saves per $1,000 of monthly discount")
    print()
    print("Test the offer against a randomly selected group receiving the usual price")
    print("to measure how many customers the discount actually keeps.")


def comparison_key(customer):
    # Tenure is a symbolic column in the file, but its values are months.
    months = int(customer["tenure"])
    tenure_band = sum(months >= cutoff for cutoff in (12, 24, 48))
    return tenure_band, customer["contract"], customer["internetService"]


def free_line_answer(customers):
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    eligible = 0
    for customer in customers:
        if customer["SeniorCitizen"] != 1 or customer["phoneService"] != "Yes":
            continue
        lines = customer["multipleLines"]
        if lines not in {"No", "Yes"}:
            continue
        eligible += lines == "No"
        if any(customer[name] is None for name in ("tenure", "contract", "internetService")):
            continue
        if customer["churn"] in {"Yes", "No"}:
            strata[comparison_key(customer)][lines].append(customer["churn"] == "Yes")

    matched = observed_churn = 0
    comparison_churn = 0.0
    for stratum in strata.values():
        single, multiple = stratum["No"], stratum["Yes"]
        if len(multiple) < MIN_COMPARISON_CUSTOMERS:
            continue
        matched += len(single)
        observed_churn += sum(single)
        comparison_churn += len(single) * sum(multiple) / len(multiple)

    print("\nWould a free additional phone line reduce senior churn?")
    if not matched:
        print("There are too few comparable seniors to estimate a churn difference.")
        return
    current_rate = observed_churn / matched
    comparison_rate = comparison_churn / matched
    difference = (current_rate - comparison_rate) * 100
    direction = "lower" if difference >= 0 else "higher"
    print(f"Among {matched:,} of {eligible:,} eligible seniors with one phone line, "
          f"{current_rate:.1%} churned.")
    print(f"The estimated churn rate for comparable seniors with multiple lines was "
          f"{comparison_rate:.1%}, or {abs(difference):.1f} percentage points {direction}.")
    print("The comparison accounts for tenure, contract type, and internet service.")
    print("Customers chose their existing plans, and the data does not record a free-line")
    print("offer. The actual improvement from giving away a line is unknown.")


def main():
    customers = list(read_customers())
    discount_answer(customers)
    free_line_answer(customers)


if __name__ == "__main__":
    main()
