"""
Fraud Detection Model Training Script
--------------------------------------
Trains a RandomForestClassifier on the Kaggle Credit Card Fraud dataset
and saves the model as model.joblib for SageMaker deployment.

Make sure you run this inside the (venv_sagemaker) environment
with scikit-learn==1.2.2 installed, so the saved model is compatible
with the SageMaker SKLearn container (framework_version='1.2-1').
"""

import pandas as pd
import joblib
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

print(f"scikit-learn version: {sklearn.__version__}")

# -----------------------------
# 1. Load data
# -----------------------------
print("Loading dataset...")
df = pd.read_csv("creditcard.csv")

print(f"Dataset shape: {df.shape}")
print(f"Fraud cases: {df['Class'].sum()} / {len(df)} "
      f"({df['Class'].mean() * 100:.3f}%)")

# -----------------------------
# 2. Split features / target
# -----------------------------
X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # keeps fraud ratio consistent in train/test
)

print(f"Train size: {X_train.shape[0]} rows")
print(f"Test size:  {X_test.shape[0]} rows")

# -----------------------------
# 3. Train model
# -----------------------------
print("Training RandomForestClassifier...")
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1  # use all CPU cores to speed up training
)
model.fit(X_train, y_train)

# -----------------------------
# 4. Evaluate
# -----------------------------
print("Evaluating model...")
y_pred = model.predict(X_test)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print("Classification report:")
print(classification_report(y_test, y_pred, target_names=["Legit (0)", "Fraud (1)"]))

# -----------------------------
# 5. Save model
# -----------------------------
joblib.dump(model, "model.joblib")
print("\nModel saved as model.joblib")
print(f"(Trained with scikit-learn {sklearn.__version__} — "
      f"make sure this matches your SageMaker framework_version)")
