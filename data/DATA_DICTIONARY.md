# LoanGuard AI – Data Dictionary

**Important:** `data/loan_data.csv` is a **synthetic (computer-generated) dataset** created by
`scripts/generate_dataset.py`. It is *not* real banking data and is not taken from the Give Me Some Credit
or Home Credit datasets. It was designed to look realistic so the project can run without downloads.
Rows: 6,025 (25 duplicate rows and some missing values are added on purpose to practise data cleaning).
Default rate ≈ 17%.

| Column | Type | Description |
|---|---|---|
| customer_id | text | Unique ID such as `LG-000123`. Not used for prediction. |
| age | integer | Applicant age in years (21–75 in the data; API accepts 18–100). |
| annual_income | number | Yearly income before tax (currency units). A few extreme values are included on purpose. |
| employment_length | number | Years in current employment. Some values are missing. |
| loan_amount | number | Amount requested. |
| loan_term | integer | Loan length in months (12, 24, 36, 48, 60). |
| interest_rate | number | Yearly interest rate in percent. Tends to be higher for lower credit scores. |
| debt_to_income | number | Monthly debt obligations divided by monthly income, in percent. |
| credit_score | integer | Generic 300–850 score (a simulated feature, not a real bureau score). Some values are missing. |
| num_existing_loans | integer | Loans the applicant already has. |
| num_credit_inquiries | integer | Recent credit checks ("hard inquiries"). |
| previous_delinquencies | integer | Count of past late/missed payments. |
| revolving_utilization | number | Share of available revolving credit in use, percent. Some values are missing. |
| monthly_debt_payments | number | Existing monthly debt payments. |
| loan_purpose | category | debt_consolidation, credit_card, home_improvement, car, major_purchase, medical, small_business, other. |
| home_ownership | category | RENT, MORTGAGE, OWN, OTHER. |
| default_status | 0/1 | **Target.** 1 = applicant defaulted, 0 = repaid. |

## Features created inside the model pipeline
| Feature | Formula |
|---|---|
| loan_to_income | loan_amount / annual_income |
| payment_to_income | monthly_debt_payments × 12 / annual_income |

## How the synthetic labels were made
Default probability for each row comes from a logistic formula that increases with debt-to-income, loan-to-income,
delinquencies, inquiries, utilization, interest rate, 60-month terms and risky purposes, and decreases with a
higher credit score, longer employment and owning a home, plus random noise. Because we wrote that formula
ourselves, model accuracy on this data says nothing about real-world lending performance.
