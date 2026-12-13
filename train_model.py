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

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "dataset" / "features.csv"
MODEL_PATH = BASE_DIR / "models" / "random_forest_model.pkl"
CONFUSION_PATH = BASE_DIR / "dataset" / "confusion_matrix.png"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# =====================================
# FEATURE CONFIGURATION
# =====================================

FEATURE_NAMES = [
    "mean_R", "std_R",
    "mean_G", "std_G",
    "mean_B", "std_B",

    "mean_H", "std_H",
    "mean_S", "std_S",
    "mean_V", "std_V",

    "yellow_percentage",
    "dark_percentage",
    "green_percentage",
    "brown_percentage",

    "glcm_contrast",
    "glcm_energy",
    "glcm_homogeneity",
    "glcm_correlation",
    "glcm_dissimilarity",

    "edge_density",
    "vein_density",
    "vein_pattern",

    "area",
    "perimeter",
    "circularity",
    "aspect_ratio",
    "contour_area_percentage"
]


# =====================================
# LOAD DATASET
# =====================================

print("\nLoading dataset...")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

if "label" not in df.columns:
    raise ValueError("Dataset must contain a 'label' column.")

print("\nDataset shape:", df.shape)


# =====================================
# CHECK FEATURES
# =====================================

missing_features = [
    feature for feature in FEATURE_NAMES
    if feature not in df.columns
]

if missing_features:
    raise ValueError(
        f"Missing features: {missing_features}"
    )

if len(FEATURE_NAMES) != 29:
    raise ValueError("Expected exactly 29 features.")


# =====================================
# CHECK CLASS DISTRIBUTION
# =====================================

print("\nClass Distribution:")

class_counts = df["label"].value_counts()

print(class_counts)

if class_counts.get("Non_Chilli", 0) != 5000:
    raise ValueError(
        "Expected exactly 5000 Non_Chilli samples. "
        "Please check your dataset."
    )

if len(class_counts) != 7:
    raise ValueError(
        "Expected exactly 7 classes."
    )


# =====================================
# PREPARE FEATURES AND LABELS
# =====================================

X = df[FEATURE_NAMES].copy()
y = df["label"].copy()

if X.isnull().any().any():
    raise ValueError("Dataset contains missing feature values.")

if not np.isfinite(X.to_numpy(dtype=float)).all():
    raise ValueError("Dataset contains infinite feature values.")

print("\nNumber of Features:", X.shape[1])
print("Number of Samples:", X.shape[0])
print("Number of Classes:", y.nunique())


# =====================================
# TRAIN TEST SPLIT
# =====================================

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# =====================================
# RANDOM FOREST MODEL
# =====================================

print("\nTraining Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\nTraining completed!")


# =====================================
# PREDICTION
# =====================================

print("\nEvaluating model...")

y_pred = model.predict(X_test)


# =====================================
# ACCURACY
# =====================================

accuracy = accuracy_score(y_test, y_pred)

print("\n=====================================")
print("MODEL ACCURACY")
print("=====================================")

print(f"Accuracy: {accuracy * 100:.2f}%")


# =====================================
# CLASSIFICATION REPORT
# =====================================

print("\n=====================================")
print("CLASSIFICATION REPORT")
print("=====================================")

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

print("\nGenerating confusion matrix...")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

fig, ax = plt.subplots(figsize=(12, 10))

display.plot(
    ax=ax,
    cmap="Greens",
    xticks_rotation=45
)

plt.title("Chilli Leaf Disease Classification")
plt.tight_layout()

plt.savefig(
    CONFUSION_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Confusion matrix saved:", CONFUSION_PATH)


# =====================================
# SAVE TRAINED MODEL
# =====================================

print("\nSaving trained model...")

joblib.dump(model, MODEL_PATH)

print("\n=====================================")
print("MODEL SAVED SUCCESSFULLY")
print("=====================================")

print("Model Path:", MODEL_PATH)
print("Features:", model.n_features_in_)
print("Classes:", list(model.classes_))

print("\nTraining process completed successfully!")