import pathlib

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

BASE_DIR = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# Load the prepared data
X = pd.read_csv(DATA_DIR / "prepared_features.csv")
y = pd.read_csv(DATA_DIR / "target_variable.csv").values.ravel()

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model definition (slightly tuned Random Forest)
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

# Predictions and probabilities
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# Text metrics
report = classification_report(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
print(report)
print(f"\nROC AUC: {auc:.3f}")

metrics_path = REPORTS_DIR / "model_metrics.txt"
with metrics_path.open("w") as f:
    f.write("Classification report\n")
    f.write(report)
    f.write(f"\nROC AUC: {auc:.3f}\n")

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "confusion_matrix.png")
plt.close()

# Feature importance plot
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(
    ascending=False
)
top_importances = importances.head(15)

plt.figure(figsize=(10, 8))
sns.barplot(x=top_importances.values, y=top_importances.index, orient="h")
plt.title("Top 15 Important Features Driving Churn")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "feature_importance.png")
plt.close()

# ROC curve plot
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"Random Forest (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(REPORTS_DIR / "roc_curve.png")
plt.close()

