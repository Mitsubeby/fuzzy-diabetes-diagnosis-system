# train_models.py

import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# ---------------------------
# 1. Load dataset
# ---------------------------

# Tukar path/nama file kalau perlu
DATA_PATH = "D:/FYP/diabetes.csv"

df = pd.read_csv(DATA_PATH)

# Pastikan nama column sama macam ni:
# ['Pregnancies','Glucose','BloodPressure','SkinThickness',
#  'Insulin','BMI','DiabetesPedigreeFunction','Age','Outcome']

# ---------------------------
# 2. Handle invalid zeros
# ---------------------------

zero_invalid_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

for col in zero_invalid_cols:
    non_zero = df[df[col] != 0][col]
    median_value = non_zero.median()
    df.loc[df[col] == 0, col] = median_value

# ---------------------------
# 3. Train-test split
# ---------------------------

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ---------------------------
# 4. Min-max scaling
# ---------------------------

feature_mins = X_train.min()
feature_maxs = X_train.max()

def minmax_scale(df_input, mins, maxs):
    return (df_input - mins) / (maxs - mins)

X_train_scaled = minmax_scale(X_train, feature_mins, feature_maxs)
X_test_scaled = minmax_scale(X_test, feature_mins, feature_maxs)

# ---------------------------
# 5. Train ML models
# ---------------------------

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
rf_model.fit(X_train_scaled, y_train)

# ---------------------------
# 6. Evaluate (simple print – untuk check saja)
# ---------------------------

from sklearn.metrics import accuracy_score

y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_rf = rf_model.predict(X_test_scaled)

print("Logistic Regression accuracy:", accuracy_score(y_test, y_pred_lr))
print("Random Forest accuracy:", accuracy_score(y_test, y_pred_rf))

# ---------------------------
# 7. Save models & scaler params
# ---------------------------

joblib.dump(lr_model, "lr_model.joblib")
joblib.dump(rf_model, "rf_model.joblib")

scaler_params = {
    "feature_mins": feature_mins.to_dict(),
    "feature_maxs": feature_maxs.to_dict(),
    "feature_order": list(X.columns)
}

with open("scaler_params.json", "w") as f:
    json.dump(scaler_params, f, indent=4)

print("Models and scaler parameters saved successfully.")
