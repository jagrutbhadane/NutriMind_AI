"""Dataset loading, cleaning and lookup for NutriMind AI.

Used by train_model.py and cli.py. app.py has its own loader so the
Streamlit UI stays a single self-contained file.
"""
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
RAW_FOOD_PATH = DATASET_DIR / "food_nutrition.csv"
CLEAN_FOOD_PATH = DATASET_DIR / "clean_food.csv"
BENEFITS_PATH = DATASET_DIR / "food_benefits.csv"
MODEL_PATH = BASE_DIR / "models" / "food_model.pkl"

NUTRIENTS = ["Calories", "Protein", "Carbs", "Fat", "Fiber"]

VEGETARIAN_CATEGORIES = {
    "fruit", "dairy", "dairy alternative", "nuts & seeds", "dried fruits",
    "grains & cereals", "vegetables", "legumes & pulses",
}
NON_VEGETARIAN_CATEGORIES = {"eggs", "meat & seafood"}


def classify_food_type(category):
    category = str(category).strip().lower()
    if category in VEGETARIAN_CATEGORIES:
        return "Vegetarian"
    if category in NON_VEGETARIAN_CATEGORIES:
        return "Non-Vegetarian"
    return "Unknown"


def build_clean_dataset():
    """Remove duplicate and incomplete rows from the raw CSV and save it."""
    raw = pd.read_csv(RAW_FOOD_PATH)
    clean = raw.drop_duplicates().dropna()
    CLEAN_FOOD_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(CLEAN_FOOD_PATH, index=False)
    return clean


def load_food(path=CLEAN_FOOD_PATH):
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.strip()

    missing = [col for col in ["Food"] + NUTRIENTS if col not in df.columns]
    if missing:
        raise ValueError(
            f"{Path(path).name} is missing columns: {', '.join(missing)}"
        )

    df["Food"] = df["Food"].astype(str).str.strip()
    for col in NUTRIENTS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "Category" not in df.columns:
        df["Category"] = "Unknown"
    if "Food_Type" not in df.columns:
        df["Food_Type"] = df["Category"].apply(classify_food_type)

    return df


def load_benefits(path=BENEFITS_PATH):
    df = pd.read_csv(path)
    df.columns = df.columns.astype(str).str.strip()
    if "Food" not in df.columns:
        raise ValueError(f"{Path(path).name} must contain a 'Food' column.")
    df["Food"] = df["Food"].astype(str).str.strip()
    return df


def find_food(df, name):
    """Return the rows whose Food matches name, ignoring case and spaces."""
    key = str(name).strip().casefold()
    return df[df["Food"].astype(str).str.strip().str.casefold() == key]