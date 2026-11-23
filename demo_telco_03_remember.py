from lib import col, is_sym, make_group, mean, percentile, read_csv

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def lines_switch(header, rows):
    groups = make_group(header, rows, ['multipleLines'], 1)
    churn = col(header, rows, 'churn')
    mapping = {
        'multipleLines_No_phone_service': 0,
        'multipleLines_No': 1,
        'multipleLines_Yes': 2}
    churn_rates = [(k, mean(churn[i] == 'Yes' for i in idxs), len(idxs))
                   for k, idxs in groups.items()]
    churn_rates.sort(key=lambda x: mapping[x[0]])
    no, one, multiple = churn_rates
    if no[1] < one[1] and one[1] < multiple[1]:
        print(
            f"Churn rate increases with the number of lines:\n{no[0]} = {no[1]:.2%}, {one[0]} = {one[1]:.2%}, {multiple[0]} = {multiple[1]:.2%}")
    else:
        print(
            f"Churn rate does not increase with the number of lines:\n{no[0]} = {no[1]:.2%}, {one[0]} = {one[1]:.2%}, {multiple[0]} = {multiple[1]:.2%}")


def pay_little_never_leave(header, rows):
    target_cols = [c for c in header if is_sym(
        c) and c != 'churn' and c != 'customerID' and c != 'tenure']
    groups = make_group(header, rows, target_cols, 2)
    monthly_charges = col(header, rows, 'MonthlyCharges-')
    churn = col(header, rows, 'churn')
    monthly_charges_25 = percentile(
        [c for c in monthly_charges if isinstance(c, float)], 0.25)
    res = [(k,
            mean(monthly_charges[i] for i in idxs),
            sum(c < monthly_charges_25 for c in (monthly_charges[i] for i in idxs)) / len(idxs),
            mean(churn[i] == 'Yes' for i in idxs)) for k,
           idxs in groups.items() if len(idxs) >= 100]
    res.sort(key=lambda x: (-1 * x[2], x[3]))
    print(
        f"\nCustomer groups with low churn rate and low monthly bills (below 25th percentile ${monthly_charges_25} per month):")
    for i in range(min(len(res), 10)):
        print(
            f"{res[i][0]}: avg bill ${res[i][1]:.2f}, churn rate {res[i][3]:.2%}")


lines_switch(header, rows)
pay_little_never_leave(header, rows)
