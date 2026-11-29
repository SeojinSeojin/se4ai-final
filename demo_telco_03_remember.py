"""Compare churn by line count and find a low-cost retention segment."""

import pandas as pd

from demo_telco_01_remember import DATA, MIN_GROUP_SIZE
from demo_telco_02_remember import MONTHLY_BILL
from demo_marketing_03_certify import compare


def print_line_churn(customers):
    print("Are customers with more phone lines less likely to leave?")
    multiple = customers.loc[customers["multipleLines"].eq("Yes"), ["Left"]]
    single = customers.loc[customers["multipleLines"].eq("No"), ["Left"]]
    print("  Comparing multiple lines with one line among phone customers.")
    higher, lower = compare(multiple, single, ["Share who left"], rates=True)
    if higher[0]:
        print("  No. Customers with multiple lines left more often in this dataset.")
    elif lower[0]:
        print("  Yes. Customers with multiple lines left less often in this dataset.")
    else:
        print("  The data show no clear difference in how often the two groups left.")
    print("  This comparison describes past behavior and cannot tell us what adding a line would do.")


def print_low_priority(customers):
    cutoff = customers[MONTHLY_BILL].quantile(0.25)
    low_bill = customers.loc[customers[MONTHLY_BILL].le(cutoff)]
    groups = low_bill.groupby(["contract", "internetService"])["Left"].agg(
        left="sum", total="size", rate="mean",
    )
    eligible = groups.loc[groups["total"].ge(MIN_GROUP_SIZE)]
    best = eligible.sort_values(["rate", "total"], ascending=[True, False]).head(1)
    print("\nWhich customers should be lowest priority for retention promotions?")
    print(f"  Low bills are ${cutoff:,.2f} a month or less, roughly the cheapest quarter.")
    if best.empty:
        print(f"  No contract and internet group has at least {MIN_GROUP_SIZE} low-bill customers.")
        return
    for (contract, internet), group in best.iterrows():
        contract_label = contract.replace("_", "-") + " contract"
        internet_label = "no internet service" if internet == "No" else f"{internet} internet"
        print(f"  Lowest priority: customers at that bill level with a {contract_label}"
              f" and {internet_label}.")
        print(f"  Only {group.left:,.0f} of {group.total:,.0f} left ({group.rate:.1%}),"
              f" compared with {customers['Left'].mean():.1%} overall.")
    print(f"  This group had the lowest observed rate among low-bill groups with at least"
          f" {MIN_GROUP_SIZE} customers.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["Left"] = customers["churn"].eq("Yes").astype(int)
    print_line_churn(customers)
    print_low_priority(customers)


if __name__ == "__main__":
    main()
