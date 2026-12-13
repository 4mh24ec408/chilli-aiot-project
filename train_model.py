import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =====================================
# FILE PATHS
# =====================================

DATASET_PATH = Path("dataset/features.csv")
MODEL_PATH = Path("models/random_forest_model.pkl")
CONFUSION_PATH = Path("dataset/confusion_matrix.png")


# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully")

X = df.drop("label", axis=1)
y = df["label"]

print("Total samples:", len(df))
print("Total features:", X.shape[1])

if X.shape[1] != 29:
    raise ValueError(
        f"Expected 29 features, but found {X.shape[1]}"
    )

print("\nFeature names:")
print(list(X.columns))


# =====================================
# TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# =====================================
# RANDOM FOREST MODEL
# =====================================

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)


# =====================================
# MODEL PREDICTION
# =====================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)


# =====================================
# RESULTS
# =====================================

print("\n================================")
print("RANDOM FOREST RESULTS")
print("================================")

print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

fig, ax = plt.subplots(figsize=(10, 8))

display.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Random Forest Confusion Matrix")
plt.tight_layout()

CONFUSION_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(CONFUSION_PATH, dpi=300)
plt.close()

print("\nConfusion matrix saved:", CONFUSION_PATH)


# =====================================
# FEATURE IMPORTANCE
# =====================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")

print(importance.head(10).to_string(index=False))


# =====================================
# SAVE MODEL
# =====================================

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(model, MODEL_PATH)


print("\n================================")
print("MODEL TRAINING COMPLETED")
print("================================")

print("Model saved:", MODEL_PATH)
print("Total features used:", X.shape[1])