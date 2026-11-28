from lib import col, make_group, mean_where, read_csv

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def _col(col_name): return col(header, rows, col_name)


def discount_group(header, rows):
    discount_rate = 0.1
    churn, mc = _col('churn'), _col('MonthlyCharges-')
    demographics = ['gender', 'SeniorCitizen', 'partner', 'dependents']
    demo_groups = make_group(header, rows, demographics, 1)
    res = []
    for h, g in demo_groups.items():
        all_mc = sum(mc[i] for i in g)
        dc = all_mc * discount_rate
        left_mc = sum(mc[i] for i in g if churn[i] == 'Yes')
        res.append((h, all_mc, dc, left_mc, dc / left_mc))
    res.sort(key=lambda x: x[4])
    print("This data has no discount experiment, so how many leavers the discount actually keeps is unknown.")
    print(
        f"Give discount to {res[0][0]}, must keep {res[0][4]:.2%} of leavers to break even.\nOther candidates:")
    for r in res[1:10]:
        print(f"{r[0]}: must keep {r[4]:.2%} of leavers to break even")


def senior_event_churn(header, rows):
    churn, senior, ml = _col('churn'), _col(
        'SeniorCitizen'), _col('multipleLines')
    churn_int = [1 if c == 'Yes' else 0 for c in churn]
    senior_x = [i for i, x in enumerate(senior) if x == 1]
    senior_ml = mean_where(churn_int, senior_x, lambda i: ml[i] == 'Yes')
    senior_no_ml = mean_where(churn_int, senior_x, lambda i: ml[i] == 'No')

    print(f"seniors with multiple lines' churn rate {senior_ml:.2%}")
    print(f"seniors without multiple lines' churn rate {senior_no_ml:.2%}")


discount_group(header, rows)
senior_event_churn(header, rows)
