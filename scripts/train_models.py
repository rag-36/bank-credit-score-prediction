# train_models.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
import logging
import os
import pickle

# ---------------- Logging Setup ----------------
os.makedirs("logs", exist_ok=True)
os.makedirs("models", exist_ok=True)

logging.basicConfig(
    filename="logs/model_training.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logging.info("Starting model training...")

# ---------------- Load Cleaned Data ----------------
train = pd.read_csv("data/train_cleaned.csv")
logging.info("Data loaded successfully")

# ---------------- Split Data ----------------
X = train.drop(columns=[
    'ID',
    'Credit_Score_Poor',
    'Credit_Score_Standard'
])

joblib.dump(list(X.columns), "models/feature_names.pkl")

print("✅ Number of training features:", X.shape[1])
print("✅ Training feature names:")
print(list(X.columns))

def convert_credit_score(row):
    if row['Credit_Score_Poor'] == 1:
        return 0
    elif row['Credit_Score_Standard'] == 1:
        return 1
    else:
        return 2  # Good

y = train.apply(convert_credit_score, axis=1)

# ---------------- Split Train/Validation ----------------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
logging.info("Data split into train and validation sets")

# ---------------- Feature Scaling ----------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
joblib.dump(scaler, "models/scaler.pkl")
logging.info("Feature scaling done and scaler saved")

# ---------------- Models Definition ----------------
models = {
    "Logistic_Regression": LogisticRegression(max_iter=1000),
    "Random_Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient_Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = {}

# ---------------- Training and Evaluation ----------------
for name, model in models.items():
    logging.info(f"Training model: {name}")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_val_scaled)
    acc = accuracy_score(y_val, y_pred)
    logging.info(f"{name} Accuracy: {acc}")
    print(f"\n✅ {name} Accuracy: {acc:.4f}")
    print(classification_report(y_val, y_pred))
    results[name] = acc
    joblib.dump(model, f"models/{name}.pkl")

# ---------------- Best Model Selection ----------------
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
print(f"\n🏆 Best model: {best_model_name} with accuracy {results[best_model_name]:.4f}")
logging.info(f"Best model selected: {best_model_name}")

# ✅ Save the best model correctly
pickle.dump(best_model, open("models/best_model.pkl", "wb"))
print("✅ Best model saved successfully!")

print(len(feature_names))
print(feature_names)
