## Customer Churn Analytics – Lloyds Style Portfolio Project

This project demonstrates an end‑to‑end **customer churn analytics** workflow on a synthetic retail banking dataset inspired by Lloyds‑style customer behavior. It is designed as a **portfolio piece** to showcase data preparation, exploratory data analysis, and predictive modeling skills rather than as a productized package.

### Problem Statement

The goal is to **predict which customers are likely to churn** and to understand **what drives churn behavior** from:

- **Customer demographics** – age, gender, marital status, income level  
- **Transaction history** – spend level, transaction counts, dominant product category  
- **Customer service** – interaction volume, type of interaction, unresolved issues  
- **Digital behavior** – login frequency, channel usage (mobile, online banking, web)  

The target variable is `ChurnStatus` (0 = retained, 1 = churned).

### Project Structure

- `src/data_prep.py` – Builds the **modeling dataset** from raw Excel sheets  
  - Uses `pandas` and `pathlib` to read multiple tabs from `data/Customer_Churn_Data_Large.xlsx`  
  - Aggregates transaction and interaction history at **customer level**  
  - Engineers features such as **total spend**, **average ticket size**, **transaction count**, **unresolved issues**, and **days since last login**  
  - One‑hot encodes key categorical variables and writes:
    - `data/prepared_features.csv` – feature matrix  
    - `data/target_variable.csv` – churn labels  

- `src/eda.py` – **Exploratory data analysis and business insights** on the prepared dataset  
  - Descriptive statistics for all numeric features  
  - **Correlation heatmap** to understand relationships between drivers and churn  
  - **Distributions of numerical features by churn status**  
  - **Churn rate by key categorical dimensions** (e.g. service usage, product category)  
  - Writes a concise text report to `reports/eda_insights.txt` with:
    - Overall churn rate  
    - Top features correlated with churn  
    - Average values of key metrics for churned vs non‑churned customers  

- `src/training.py` – **Supervised modeling and evaluation**  
  - Performs a stratified train/test split  
  - Trains a tuned `RandomForestClassifier` for churn prediction  
  - Evaluates performance with a **classification report**, **confusion matrix**, and **ROC AUC**  
  - Produces additional analytics‑focused artifacts in `reports/`:
    - `confusion_matrix.png` – visual view of model performance  
    - `feature_importance.png` – top drivers of churn according to the model  
    - `roc_curve.png` – ROC curve with AUC to evaluate ranking quality  
    - `model_metrics.txt` – textual summary of precision/recall/F1 and AUC  

- `notebooks/rough.ipynb`, `notebooks/explore.ipynb` – earlier **exploratory notebooks** used to experiment with merging logic, feature engineering, and baseline models before consolidating the final scripts.

- `data/` – raw and derived tabular data used for analysis (Excel plus prepared feature/target CSVs).  

- `reports/` – visual and textual outputs from EDA and modeling.

### Key Analytical Highlights (Entry‑Level Data Scientist Focus)

- **Overall churn rate** is approximately **20%**, which is realistic for a retail banking portfolio.  
- Features with the strongest association with churn include:
  - **Login frequency** – lower online engagement is linked with higher churn risk.  
  - **Dominant product category and interaction type** – certain product and service interaction patterns are more churn‑prone.  
  - **Average transaction value and total spend** – spending behavior differentiates stable customers from those at risk.  
- The Random Forest model achieves **high precision and recall** on both retained and churned customers, supported by:
  - A confusion matrix that shows strong separation between the two classes.  
  - An ROC curve with a high AUC, indicating robust ranking power for churn risk.  
- Feature importance analysis surfaces **actionable drivers of churn**, helping answer questions like:
  - Which customer segments should be prioritized for retention campaigns?  
  - How strongly do **digital engagement** and **service friction** (unresolved issues) influence churn?  

### Visual Evidence in This Repository

- **Correlation heatmap** of all engineered features vs `ChurnStatus`  
  - `![Correlation heatmap](reports/correlation_heatmap.png)`  
- **Model confusion matrix** for the Random Forest classifier  
  - `![Confusion matrix](reports/confusion_matrix.png)`  
- **Top feature importances** driving churn risk  
  - `![Feature importance](reports/feature_importance.png)`  

These plots are committed so reviewers can quickly see performance and interpretability without running any code.

### How to Read This Project (For Reviewers / Recruiters)

This repository is intended to be **read, not run**:

- Use the scripts to understand my approach as an **entry‑level data scientist** to:
  - **Data engineering** – joining multi‑table customer data into a clean modeling view  
  - **EDA** – extracting business‑oriented insights beyond pure statistics  
  - **Modeling** – training and evaluating a classification model with interpretable outputs  
- Focus on:
  - Code structure and clarity in `data_prep.py`, `eda.py`, and `training.py`  
  - The **EDA summary** in `eda_insights.txt`  
  - The **model diagnostics plots** (`confusion_matrix.png`, `feature_importance.png`, `roc_curve.png`) as visual evidence of the analytical workflow  

Raw data files are not included in this repository; the emphasis is on showing the **end‑to‑end analytical process and reasoning** rather than packaging a fully reproducible pipeline.

