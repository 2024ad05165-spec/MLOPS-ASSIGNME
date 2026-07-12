# ==========================================
# Data Preprocessing
# ==========================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data():
    # Load cleaned dataset
    df = pd.read_csv("C:/Users\Dell\PycharmProjects\MLOPSAssignment\Data\heart_cleaned.csv")

    # Features and Target
    X = df.drop("target", axis=1)
    y = df["target"]

    return X, y


def preprocess_data():

    X, y = load_data()

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Feature Scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler