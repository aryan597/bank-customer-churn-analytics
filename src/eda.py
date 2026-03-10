import pathlib
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# Load the prepared data
X = pd.read_csv(DATA_DIR / "prepared_features.csv")
y = pd.read_csv(DATA_DIR / "target_variable.csv")

# Combine features and target
df = pd.concat([X, y], axis=1)

# Descriptive statistics
print(df.describe())

# Correlation matrix
plt.figure(figsize=(12, 10))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "correlation_heatmap.png")
plt.close()

# Distribution of numerical features
numerical_features = df.select_dtypes(include=["int64", "float64"]).columns
fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(20, 20))
for i, feature in enumerate(numerical_features):
    if i < 9:  # Plot only the first 9 features
        sns.histplot(
            data=df,
            x=feature,
            hue="ChurnStatus",
            kde=True,
            ax=axes[i // 3, i % 3],
        )
plt.tight_layout()
plt.savefig(REPORTS_DIR / "numerical_features_distribution.png")
plt.close()

# Churn rate by categorical features
categorical_features = df.select_dtypes(include=["object"]).columns
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(20, 15))
for i, feature in enumerate(categorical_features):
    if i < 4:  # Plot only the first 4 features
        sns.barplot(
            data=df,
            x=feature,
            y="ChurnStatus",
            ax=axes[i // 2, i % 2],
        )
        axes[i // 2, i % 2].set_xticklabels(
            axes[i // 2, i % 2].get_xticklabels(), rotation=45, ha="right"
        )
plt.tight_layout()
plt.savefig(REPORTS_DIR / "churn_rate_by_category.png")
plt.close()

# Print some key insights
print("\nKey Insights:")
if "ChurnStatus" in df.columns:
    print(f"Overall churn rate: {df['ChurnStatus'].mean():.2%}")

    # Top 5 features most correlated with ChurnStatus
    correlations = df.corr()["ChurnStatus"].abs().sort_values(ascending=False)
    print("\nTop 5 features most correlated with ChurnStatus:")
    print(correlations[1:6])  # Exclude ChurnStatus itself

    # Average values for churned vs non-churned customers
    print("\nAverage values for churned vs non-churned customers:")
    for col in df.select_dtypes(include=["int64", "float64"]).columns:
        if col != "ChurnStatus":
            churned = df[df["ChurnStatus"] == 1][col].mean()
            non_churned = df[df["ChurnStatus"] == 0][col].mean()
            print(f"{col}:")
            print(f"  Churned: {churned:.2f}")
            print(f"  Non-churned: {non_churned:.2f}")
else:
    print(
        "Note: 'ChurnStatus' column not found in the dataset. "
        "Unable to calculate churn-specific metrics."
    )

# Save the printed output to a file inside reports/
original_stdout = sys.stdout
insights_path = REPORTS_DIR / "eda_insights.txt"
with insights_path.open("w") as f:
    sys.stdout = f
    print("Descriptive Statistics:")
    print(df.describe())
    print("\nKey Insights:")
    if "ChurnStatus" in df.columns:
        print(f"Overall churn rate: {df['ChurnStatus'].mean():.2%}")
        print("\nTop 5 features most correlated with ChurnStatus:")
        print(correlations[1:6])
        print("\nAverage values for churned vs non-churned customers:")
        for col in df.select_dtypes(include=["int64", "float64"]).columns:
            if col != "ChurnStatus":
                churned = df[df["ChurnStatus"] == 1][col].mean()
                non_churned = df[df["ChurnStatus"] == 0][col].mean()
                print(f"{col}:")
                print(f"  Churned: {churned:.2f}")
                print(f"  Non-churned: {non-churned:.2f}")
    else:
        print(
            "Note: 'ChurnStatus' column not found in the dataset. "
            "Unable to calculate churn-specific metrics."
        )
sys.stdout = original_stdout

print(
    "EDA completed. Check the PNG files under 'reports/' and "
    "'reports/eda_insights.txt' for detailed insights."
)

