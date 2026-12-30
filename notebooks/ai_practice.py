import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

# 1. Load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 2. Clean TotalCharges
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Keep original columns for the final customer_predictions export
raw_info = df[['customerID', 'tenure', 'MonthlyCharges', 'Contract', 'Churn']].copy()

# 3. Encode target and features
y = df['Churn'].map({'Yes': 1, 'No': 0})
X = pd.get_dummies(df.drop(columns=['customerID', 'Churn']), drop_first=True)

# 4. 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Train Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate on Test Set
y_test_pred = model.predict(X_test)
y_test_prob = model.predict_proba(X_test)[:, 1]

metrics_dict = {
    'Accuracy': accuracy_score(y_test, y_test_pred),
    'Precision': precision_score(y_test, y_test_pred),
    'Recall': recall_score(y_test, y_test_pred),
    'ROC_AUC': roc_auc_score(y_test, y_test_prob)
}

# 7. Export CSV 1: customer_predictions.csv (Full Dataset Scored)
all_preds = model.predict(X)
all_probs = model.predict_proba(X)[:, 1]

customer_predictions = pd.DataFrame({
    'Customer_ID': raw_info['customerID'],
    'Actual_Churn': raw_info['Churn'],
    'Predicted_Churn': pd.Series(all_preds).map({1: 'Yes', 0: 'No'}),
    'Churn_Probability': all_probs.round(4),
    'Tenure': raw_info['tenure'],
    'Monthly_Charges': raw_info['MonthlyCharges'],
    'Contract_Type': raw_info['Contract']
})
customer_predictions.to_csv("customer_predictions.csv", index=False)

# 8. Export CSV 2: model_metrics.csv (Metrics + Feature Importances)
metrics_rows = [
    {'Category': 'Evaluation_Metric', 'Name': k, 'Value': round(v, 4)}
    for k, v in metrics_dict.items()
]

importance_rows = [
    {'Category': 'Feature_Importance', 'Name': feat, 'Value': round(imp, 4)}
    for feat, imp in sorted(zip(X.columns, model.feature_importances_), key=lambda x: x[1], reverse=True)
]

model_metrics = pd.DataFrame(metrics_rows + importance_rows)
model_metrics.to_csv("model_metrics.csv", index=False)

print("Export complete! Created 'customer_predictions.csv' and 'model_metrics.csv'.")
