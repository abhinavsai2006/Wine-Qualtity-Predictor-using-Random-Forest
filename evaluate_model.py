
import pandas as pd
import pickle
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, mean_squared_error, r2_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load data
# Make sure the path and delimiter are correct
csv_path = "winequality-red.csv"
df = pd.read_csv(csv_path, sep=';')

df['quality_label'] = (df['quality'] >= 7).astype(int)
X = df.drop(['quality', 'quality_label'], axis=1)
y = df['quality_label']

# Split data (same as training)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Load scaler and model
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('rf_wine_model.pkl', 'rb') as f:
    model = pickle.load(f)

X_test_scaled = scaler.transform(X_test)

# Predict
pred = model.predict(X_test_scaled)
pred_proba = model.predict_proba(X_test_scaled)[:, 1]

# Classification metrics
print("Test Accuracy:", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall:", recall_score(y_test, pred))
print("F1 Score:", f1_score(y_test, pred))
print("ROC-AUC:", roc_auc_score(y_test, pred_proba))
print("\nClassification Report:\n", classification_report(y_test, pred))

# Regression-style metrics (using predicted probabilities)
mse = mean_squared_error(y_test, pred_proba)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, pred_proba)
print(f"\nMSE (probabilities vs. true labels): {mse:.4f}")
print(f"RMSE (probabilities vs. true labels): {rmse:.4f}")
print(f"R2 (probabilities vs. true labels): {r2:.4f}")
