from collections import Counter

from lib import col, is_sym, read_csv

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def highest_churn_group(header, rows):
    target_cols = [col for col in header if is_sym(
        col) and col != 'churn' and col != 'customerID' and col != 'tenure']
    customer_groups = dict()
    all_data = [col(header, rows, col_name) for col_name in target_cols]
    for i in range(len(target_cols)):
        for d in range(len(all_data[i])):
            customer_groups.setdefault(
                f"{target_cols[i]}_{all_data[i][d]}", []).append(d)
            for k in range(i + 1, len(target_cols)):
                customer_groups.setdefault(
                    f"{target_cols[i]}_{all_data[i][d]}__{target_cols[k]}_{all_data[k][d]}",
                    []).append(d)
    churn = col(header, rows, 'churn')
    res = [(k, sum(c == 'Yes' for c in (churn[i] for i in idxs)) / len(idxs), len(idxs))
           for k, idxs in customer_groups.items() if len(idxs) >= 100]
    res.sort(key=lambda x: x[1], reverse=True)
    print(
        f"\nTop 10 customer groups with highest churn rate: (all churn rate: {sum(c == 'Yes' for c in churn) / len(churn):.2%} among {len(churn)} customers)")
    for i in range(min(10, len(res))):
        print(
            f"{res[i][0]}: churn rate = {res[i][1]:.2%} among {res[i][2]} customers")


def loyal_customer(header, rows):
    data_churn = col(header, rows, 'churn')
    target_cols = [
        'contract',
        'phoneService',
        'multipleLines',
        'internetService',
        'onlineSecurity',
        'onlineBackup',
        'deviceProtection',
        'techSupport',
        'streamingTV',
        'streamingMovies']

    print("\nDistribution of loyal customers (churn = No) across different customer groups:")
    for i in target_cols:
        data_loyal = [v for v, c in zip(
            col(header, rows, i), data_churn) if c == 'No']
        data_not_loyal = [v for v, c in zip(
            col(header, rows, i), data_churn) if c == 'Yes']
        c_loyal, c_not_loyal = Counter(data_loyal), Counter(data_not_loyal)
        print(
            f"{i} distribution: \n{', '.join(f'{v}: {n/len(data_loyal):.2%} (percentage of churned customers: {c_not_loyal[v]/len(data_not_loyal):.2%})' for v,n in c_loyal.items())}")

    tenure_data = [int(v) for v, c in zip(
        col(header, rows, 'tenure'), data_churn) if c == 'No']
    print(
        f"tenure distribution: min = {min(tenure_data)}, max = {max(tenure_data)}, mean = {sum(tenure_data)/len(tenure_data):.2f}, median = {sorted(tenure_data)[len(tenure_data)//2]}")


highest_churn_group(header, rows)
loyal_customer(header, rows)
