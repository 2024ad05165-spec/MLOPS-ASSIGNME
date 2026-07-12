# ==========================================
# Model Training
# ==========================================

import os
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from preprocess import preprocess_data

# Load Data
X_train, X_test, y_train, y_test, scaler = preprocess_data()

# -------------------------
# Logistic Regression
# -------------------------

lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

print("=" * 60)
print("Logistic Regression")
print("=" * 60)

print("Accuracy :", accuracy_score(y_test, lr_pred))
print("Precision:", precision_score(y_test, lr_pred))
print("Recall   :", recall_score(y_test, lr_pred))
print("F1 Score :", f1_score(y_test, lr_pred))
print("ROC AUC  :", roc_auc_score(y_test, lr.predict_proba(X_test)[:,1]))

# -------------------------
# Random Forest
# -------------------------

rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print("\n")

print("=" * 60)
print("Random Forest")
print("=" * 60)

print("Accuracy :", accuracy_score(y_test, rf_pred))
print("Precision:", precision_score(y_test, rf_pred))
print("Recall   :", recall_score(y_test, rf_pred))
print("F1 Score :", f1_score(y_test, rf_pred))
print("ROC AUC  :", roc_auc_score(y_test, rf.predict_proba(X_test)[:,1]))

# -------------------------
# Save Best Model
# -------------------------

os.makedirs("../models", exist_ok=True)

joblib.dump(rf, "../models/model.pkl")
joblib.dump(scaler, "../models/scaler.pkl")

print("\nBest Model Saved Successfully!")