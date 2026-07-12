import mlflow
import mlflow.sklearn
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from preprocess import preprocess_data

# Set Experiment
mlflow.set_experiment("Heart Disease Prediction")

# Load Data
X_train, X_test, y_train, y_test, scaler = preprocess_data()


# ---------------- Logistic Regression ----------------
with mlflow.start_run(run_name="Logistic Regression"):

    model = LogisticRegression(max_iter=1000)

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    mlflow.log_param("model", "Logistic Regression")

    mlflow.log_metric("accuracy", accuracy_score(y_test, pred))
    mlflow.log_metric("precision", precision_score(y_test, pred))
    mlflow.log_metric("recall", recall_score(y_test, pred))
    mlflow.log_metric("f1_score", f1_score(y_test, pred))
    mlflow.log_metric("roc_auc", roc_auc_score(y_test, model.predict_proba(X_test)[:,1]))

    mlflow.sklearn.log_model(model, "model")


# ---------------- Random Forest ----------------
with mlflow.start_run(run_name="Random Forest"):

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, pred)

    mlflow.log_param("model", "Random Forest")
    mlflow.log_param("n_estimators", 200)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision_score(y_test, pred))
    mlflow.log_metric("recall", recall_score(y_test, pred))
    mlflow.log_metric("f1_score", f1_score(y_test, pred))
    mlflow.log_metric("roc_auc", roc_auc_score(y_test, model.predict_proba(X_test)[:,1]))

    mlflow.sklearn.log_model(model, "model")

    joblib.dump(model, "../models/model.pkl")
    joblib.dump(scaler, "../models/scaler.pkl")

print("MLflow Training Completed Successfully!")