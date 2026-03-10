import pathlib
import pandas as pd

BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "Customer_Churn_Data_Large.xlsx"

# Load the data (expects the Excel file to be under data/)
demographics = pd.read_excel(DATA_PATH, sheet_name="Customer_Demographics")
transactions = pd.read_excel(DATA_PATH, sheet_name="Transaction_History")
interactions = pd.read_excel(DATA_PATH, sheet_name="Customer_Service")
login_activity = pd.read_excel(DATA_PATH, sheet_name="Online_Activity")
churn_status = pd.read_excel(DATA_PATH, sheet_name="Churn_Status")

# Merge all dataframes
df = demographics.merge(churn_status, on="CustomerID", how="left")
df = df.merge(login_activity, on="CustomerID", how="left")

# Aggregate transactions
transactions_agg = (
    transactions.groupby("CustomerID")
    .agg(
        {
            "AmountSpent": ["sum", "mean", "count"],
            "ProductCategory": lambda x: x.value_counts().index[0],
        }
    )
    .reset_index()
)
transactions_agg.columns = [
    "CustomerID",
    "TotalSpent",
    "AvgTransactionValue",
    "TransactionCount",
    "MostFrequentCategory",
]
df = df.merge(transactions_agg, on="CustomerID", how="left")

# Aggregate interactions
interactions_agg = (
    interactions.groupby("CustomerID")
    .agg(
        {
            "InteractionID": "count",
            "InteractionType": lambda x: x.value_counts().index[0],
            "ResolutionStatus": lambda x: (x == "Unresolved").sum(),
        }
    )
    .reset_index()
)
interactions_agg.columns = [
    "CustomerID",
    "InteractionCount",
    "MostFrequentInteraction",
    "UnresolvedIssues",
]
df = df.merge(interactions_agg, on="CustomerID", how="left")

# Convert categorical variables to dummy variables
df = pd.get_dummies(
    df,
    columns=[
        "Gender",
        "MaritalStatus",
        "IncomeLevel",
        "ServiceUsage",
        "MostFrequentCategory",
        "MostFrequentInteraction",
    ],
)

# Handle missing values
df = df.fillna(
    {
        "TotalSpent": 0,
        "AvgTransactionValue": 0,
        "TransactionCount": 0,
        "InteractionCount": 0,
        "UnresolvedIssues": 0,
        "LoginFrequency": 0,
    }
)

# Convert LastLoginDate to days since last login
df["DaysSinceLastLogin"] = (
    pd.to_datetime("today") - pd.to_datetime(df["LastLoginDate"])
).dt.days

# Drop unnecessary columns
df = df.drop(["CustomerID", "LastLoginDate"], axis=1)

# Ensure ChurnStatus is our target variable
y = df["ChurnStatus"]
X = df.drop("ChurnStatus", axis=1)

# Save the prepared data into the data/ folder
features_path = BASE_DIR / "data" / "prepared_features.csv"
target_path = BASE_DIR / "data" / "target_variable.csv"

X.to_csv(features_path, index=False)
y.to_csv(target_path, index=False)

