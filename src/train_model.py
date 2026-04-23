import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib

# -------- LOAD DATA -------- #
data = pd.read_csv("dataset/burnout_dataset.csv")

X = data[[
    "screen_time",
    "typing_speed",
    "break_count",
    "session_length",
    "activity_ratio"
]]
y = data["burnout_level"]

# -------- SPLIT -------- #
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------- SCALING -------- #
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------- MODEL (IMPROVED) -------- #
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    random_state=42
)

model.fit(X_train_scaled, y_train)

# -------- PREDICTION -------- #
y_pred = model.predict(X_test_scaled)

# -------- ACCURACY -------- #
acc = accuracy_score(y_test, y_pred)
print(f"\n🎯 Accuracy: {acc:.4f}")

# -------- CLASSIFICATION REPORT -------- #
print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))

# -------- CONFUSION MATRIX -------- #
cm = confusion_matrix(y_test, y_pred)

os.makedirs("logs", exist_ok=True)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("logs/confusion_matrix.png")
plt.close()

print("📉 Confusion matrix saved in logs/")

# -------- CROSS VALIDATION -------- #
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)

print("\n🔁 Cross Validation Scores:", cv_scores)
print("📊 Average CV Score:", np.mean(cv_scores))

# -------- FEATURE IMPORTANCE -------- #
features = X.columns
importance = model.feature_importances_

print("\n🧠 Feature Importance:")
for f, imp in zip(features, importance):
    print(f"{f} : {round(imp, 4)}")

# -------- SAVE MODEL -------- #
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/burnout_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\n✅ Model trained and saved successfully!")