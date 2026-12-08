"""Train the food-category classifier and save it for app.py.

Run from the Project folder:  python train_model.py
"""

import sys
from pathlib import Path

# Make sure data.py next to this file can always be imported,
# even if the script is started from another folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from data import MODEL_PATH, NUTRIENTS, load_food


def train_model():

    print("\nLoading food dataset...")

    data = load_food()

    # Check required columns
    required_columns = NUTRIENTS + ["Category"]

    missing_columns = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}"
        )

    # Convert nutrition columns into numeric values
    for col in NUTRIENTS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Remove missing values
    data = data.dropna(subset=required_columns)

    # Remove empty category names
    data["Category"] = data["Category"].astype(str).str.strip()
    data = data[data["Category"] != ""]

    if data.empty:
        raise ValueError("No valid records available for training.")

    # Check category counts
    category_counts = data["Category"].value_counts()

    print("\nCategory distribution:")
    print(category_counts)

    if data["Category"].nunique() < 2:
        raise ValueError(
            "At least two different categories are required."
        )

    X = data[NUTRIENTS]
    y = data["Category"]

    # Use stratification only when every category has enough records
    stratify_value = y if category_counts.min() >= 2 else None

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify_value
    )

    print("\nTraining model...")

    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    # Prediction
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n===== MODEL TRAINING RESULT =====")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records:  {len(X_test)}")
    print(f"Model accuracy:   {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Save model
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\nModel successfully saved!")
    print(f"Model location: {MODEL_PATH}")

    return model, accuracy


if __name__ == "__main__":
    train_model()