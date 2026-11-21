from lib import col, is_sym, make_group, percentile, read_csv

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def highest_monthly_bills(header, rows):
    target_cols = [c for c in header if is_sym(
        c) and c != 'churn' and c != 'customerID' and c != 'tenure']
    groups = make_group(header, rows, target_cols, 2)
    monthly_charges = col(header, rows, 'MonthlyCharges-')
    monthly_charges_75 = percentile(
        [c for c in monthly_charges if isinstance(c, float)], 0.75)
    res = [(k, sum(monthly_charges[i] for i in idxs) /
            len(idxs), sum(c > monthly_charges_75 for c in (monthly_charges[i] for i in idxs)) /
            len(idxs), len(idxs)) for k, idxs in groups.items() if len(idxs) >= 100]
    res.sort(key=lambda x: x[2], reverse=True)
    print(
        f"\nCustomer groups with high monthly bills (above 75th percentile ${monthly_charges_75} per month):")
    for i in range(min(len(res), 10)):
        print(f"{res[i][0]}: mean = ${res[i][1]:.2f}, {res[i][2]:.2%} among {res[i][3]} customers were above 75th percentile.")


def churn_risk(header, rows):
    groups = make_group(header, rows, ['partner', 'dependents'], 2)
    churn = col(header, rows, 'churn')
    res = [(k, sum(c == 'Yes' for c in (churn[i] for i in idxs)) /
            len(idxs), len(idxs)) for k, idxs in groups.items()]
    print(
        f"Churn Risk (total churn rate: {sum(1 for c in churn if c == 'Yes') / len(churn):.2%}):")
    print(
        "\n".join(
            f"{k}: {risk:.2%} ({n} customers)" for k,
            risk,
            n in sorted(
                res,
                key=lambda x: x[1],
                reverse=True)))


highest_monthly_bills(header, rows)
churn_risk(header, rows)
