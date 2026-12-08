from pathlib import Path
import html
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="NutriMind AI",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PROJECT PATHS
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "food_model.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

FOOD_PATH = DATASET_DIR / "clean_food.csv"
BENEFITS_PATH = DATASET_DIR / "food_benefits.csv"

NUTRIENTS = ["Calories", "Protein", "Carbs", "Fat", "Fiber"]

# =========================================================
# DARK THEME
# =========================================================
st.markdown(
    """
    <style>
    .stApp {
        background: #101820;
        color: #F1F5F9;
    }
    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        background: #17232D;
    }
    [data-testid="stSidebar"] * {
        color: #F1F5F9;
    }
    .main-title {
        color: #00D6B5;
        font-size: 44px;
        font-weight: 800;
        text-align: center;
    }
    .main-subtitle {
        color: #A7B2BD;
        font-size: 16px;
        text-align: center;
        margin-bottom: 30px;
    }
    .section-heading {
        color: #00D6B5;
        font-size: 27px;
        font-weight: 750;
        margin-top: 20px;
        margin-bottom: 15px;
    }
    .info-card {
        background: #22313D;
        border: 1px solid #344653;
        padding: 20px;
        border-radius: 15px;
        margin-bottom: 15px;
        min-height: 105px;
    }
    .info-card p {
        color: #A7B2BD;
        font-size: 14px;
        margin-bottom: 5px;
    }
    .info-card h2 {
        color: #00D6B5;
        font-size: 27px;
        font-weight: 800;
        margin: 0;
    }
    .stButton > button {
        background: #00D6B5;
        color: #101820;
        border: none;
        border-radius: 9px;
        padding: 10px 20px;
        font-weight: 750;
    }
    .stButton > button:hover {
        background: #00BFA5;
        color: #101820;
    }
    .footer {
        text-align: center;
        color: #A7B2BD;
        padding: 25px;
        font-size: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# DATASET LOADING AND CLEANING
# =========================================================
@st.cache_data
def load_datasets(food_file: str, benefits_file: str):
    food_df = pd.read_csv(food_file)
    benefits_df = pd.read_csv(benefits_file)

    food_df.columns = food_df.columns.astype(str).str.strip()
    benefits_df.columns = benefits_df.columns.astype(str).str.strip()

    # Ensure the main food dataset has expected columns.
    required_columns = ["Food"] + NUTRIENTS
    missing = [col for col in required_columns if col not in food_df.columns]
    if missing:
        raise ValueError(
            "clean_food.csv is missing these columns: " + ", ".join(missing)
        )

    if "Category" not in food_df.columns:
        food_df["Category"] = "Unknown"

    if "Food" not in benefits_df.columns:
        raise ValueError("food_benefits.csv must contain a 'Food' column.")

    for col in NUTRIENTS:
        food_df[col] = pd.to_numeric(food_df[col], errors="coerce")

    food_df["Food"] = food_df["Food"].astype(str).str.strip()
    benefits_df["Food"] = benefits_df["Food"].astype(str).str.strip()

    # Add Food_Type when it is not already supplied in the CSV.
    if "Food_Type" not in food_df.columns:
        vegetarian_categories = {
            "fruit", "dairy", "dairy alternative", "nuts & seeds",
            "dried fruits", "grains & cereals", "vegetables",
            "legumes & pulses"
        }
        non_vegetarian_categories = {"eggs", "meat & seafood"}

        def classify_food_type(category):
            category = str(category).strip().lower()
            if category in vegetarian_categories:
                return "Vegetarian"
            if category in non_vegetarian_categories:
                return "Non-Vegetarian"
            return "Unknown"

        food_df["Food_Type"] = food_df["Category"].apply(classify_food_type)

    return food_df, benefits_df


if not FOOD_PATH.is_file():
    st.error("Food dataset not found.")
    st.code(str(FOOD_PATH))
    st.info(
        "Check that clean_food.csv is inside the dataset folder "
        "next to app.py."
    )
    st.stop()

if not BENEFITS_PATH.is_file():
    st.error("Benefits dataset not found.")
    st.code(str(BENEFITS_PATH))
    st.info(
        "Check that food_benefits.csv is inside the dataset folder "
        "next to app.py."
    )
    st.stop()

try:
    data, benefits = load_datasets(str(FOOD_PATH), str(BENEFITS_PATH))
except Exception as error:
    st.error("Unable to load the CSV datasets.")
    st.exception(error)
    st.stop()


# =========================================================
# ML MODEL (train, test and measure accuracy)
# =========================================================
def make_model():
    return RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42
    )


@st.cache_resource(show_spinner="Training and testing the ML model...")
def get_model(food_file: str, benefits_file: str):
    """Return (model, metrics, message).

    metrics is a dict with the accuracy numbers shown on the ML page.
    A saved model is reused only when its metrics file is also present,
    so the accuracy shown always belongs to the model being used.
    """
    food_df, _ = load_datasets(food_file, benefits_file)
    train_df = food_df.dropna(subset=NUTRIENTS + ["Category"]).copy()
    train_df["Category"] = train_df["Category"].astype(str).str.strip()
    train_df = train_df[train_df["Category"] != ""]

    if train_df["Category"].nunique() < 2:
        return None, None, "Not enough category labels in clean_food.csv to train a model."

    # 1) Reuse the saved model and its metrics if both exist.
    if MODEL_PATH.is_file() and METRICS_PATH.is_file():
        try:
            model = joblib.load(MODEL_PATH)
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            return model, metrics, "Trained ML model loaded from models/food_model.pkl."
        except Exception:
            pass  # Corrupt or incompatible files: retrain below.

    # 2) Split the data: 80% to learn, 20% to test on unseen foods.
    X = train_df[NUTRIENTS]
    y = train_df["Category"]
    counts = y.value_counts()
    stratify = y if counts.min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    model = make_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    test_accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test, predictions, output_dict=True, zero_division=0
    )

    # 3) Cross-validation: repeat the test on several different splits.
    cv_scores = None
    cv_folds = min(5, int(counts.min()))
    if cv_folds >= 2:
        cv_scores = cross_val_score(make_model(), X, y, cv=cv_folds)

    per_category = {}
    for label, values in report.items():
        if label in ("accuracy", "macro avg", "weighted avg"):
            continue
        per_category[label] = {
            "precision": float(values["precision"]),
            "recall": float(values["recall"]),
            "support": int(values["support"]),
        }

    metrics = {
        "test_accuracy": float(test_accuracy),
        "cv_accuracy": float(cv_scores.mean()) if cv_scores is not None else None,
        "cv_std": float(cv_scores.std()) if cv_scores is not None else None,
        "cv_folds": cv_folds if cv_scores is not None else None,
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "per_category": per_category,
    }

    # 4) Save the model and metrics for next time.
    try:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        message = "ML model trained and saved to models/food_model.pkl."
    except OSError:
        message = "ML model trained for this session (could not save it to disk)."

    return model, metrics, message


def rate_accuracy(percent: float) -> str:
    if percent >= 90:
        return "Excellent ⭐"
    if percent >= 75:
        return "Good 👍"
    if percent >= 60:
        return "Fair ⚠️"
    return "Needs more data"


# =========================================================
# HELPER FUNCTIONS
# =========================================================
def find_food(dataset: pd.DataFrame, food_name: str) -> pd.DataFrame:
    if "Food" not in dataset.columns:
        return dataset.iloc[0:0]

    search_name = str(food_name).strip().casefold()
    return dataset[
        dataset["Food"].astype(str).str.strip().str.casefold() == search_name
    ]


def display_card(title, value):
    if pd.isna(value):
        value = "Not Available"

    st.markdown(
        f"""
        <div class="info-card">
            <p>{html.escape(str(title))}</p>
            <h2>{html.escape(str(value))}</h2>
        </div>
        """,
        unsafe_allow_html=True
    )


def display_optional_details(row, columns):
    for column in columns:
        if column in row.index and pd.notna(row[column]):
            st.write(f"**{column.replace('_', ' ')}:** {row[column]}")


def get_benefit_row(food_name):
    result = find_food(benefits, food_name)
    return None if result.empty else result.iloc[0]


def get_food_type_filter(food_df, requested_type):
    if "Food_Type" not in food_df.columns:
        return food_df.iloc[0:0]
    return food_df[
        food_df["Food_Type"].astype(str).str.casefold()
        == requested_type.casefold()
    ]


def smart_search(requirement: str, food_df: pd.DataFrame, benefits_df: pd.DataFrame):
    """Turn a plain-language requirement into matching foods.

    Returns (keywords, results, note). Checks run from most to least
    specific: non-vegetarian is checked before vegetarian so that
    "non veg" is not treated as "veg".
    """
    query = requirement.strip().casefold()
    keywords = query.split()

    def has(*words):
        return any(word in query for word in words)

    note = None

    if has("non-veg", "non veg", "nonveg", "non-vegetarian"):
        results = get_food_type_filter(food_df, "Non-Vegetarian")
    elif has("vegetarian", "veg "):
        results = get_food_type_filter(food_df, "Vegetarian")
    elif has("protein"):
        results = food_df[food_df["Protein"] >= 10]
    elif has("fiber", "fibre"):
        results = food_df[food_df["Fiber"] >= 3]
    elif has("calorie", "weight", "loss", "low calorie", "diet"):
        results = food_df[food_df["Calories"] <= 100]
    elif has("muscle", "gain", "gym", "strength"):
        if "Best_For" in benefits_df.columns:
            matching_names = benefits_df[
                benefits_df["Best_For"].astype(str).str.contains(
                    "muscle|gain|gym|strength", case=False, na=False
                )
            ]["Food"].astype(str).tolist()
            results = food_df[food_df["Food"].isin(matching_names)]
        else:
            results = food_df.iloc[0:0]
            note = "The Best_For column is missing from food_benefits.csv."
    else:
        # Plain food-name search. regex=False so symbols like "(" are safe.
        results = food_df[
            food_df["Food"].astype(str).str.contains(
                requirement.strip(), case=False, na=False, regex=False
            )
        ]

    return keywords, results.copy(), note


# =========================================================
# HEADER
# =========================================================
st.markdown(
    '<div class="main-title">🥗 NutriMind AI</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="main-subtitle">Food Nutrition & Health Assistant</div>',
    unsafe_allow_html=True
)

st.success(
    f"Datasets loaded successfully: {len(data)} foods and "
    f"{len(benefits)} benefit records."
)


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.markdown("# 🥗 NutriMind AI")
st.sidebar.markdown("### Your Food & Fitness Companion")
st.sidebar.divider()

menu = st.sidebar.selectbox(
    "SELECT FEATURE",
    [
        "Home",
        "Smart Food Search",
        "Nutrition Calculator",
        "Food Benefits",
        "Food Comparison",
        "Nutrition Charts",
        "ML Category Prediction"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Learn • Eat Healthy • Stay Fit")


# =========================================================
# HOME
# =========================================================
if menu == "Home":
    st.markdown(
        '<div class="section-heading">Welcome to NutriMind AI</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Explore food nutrition, understand health benefits, compare food "
        "items and discover better food choices."
    )
    st.divider()

    col1, col2, col3 = st.columns(3)
    with col1:
        display_card("Total Foods", len(data))
    with col2:
        display_card("Food Categories", data["Category"].nunique())
    with col3:
        display_card("Nutrition Features", len(NUTRIENTS))

    st.markdown(
        '<div class="section-heading">Explore Features</div>',
        unsafe_allow_html=True
    )
    left, right = st.columns(2)
    with left:
        st.markdown("### 🔍 Smart Food Search")
        st.write("Search by requirement, such as high protein or low calorie.")
        st.markdown("### 🥗 Nutrition Calculator")
        st.write("Find calories, protein, carbohydrates, fat and fiber.")
        st.markdown("### 💪 Food Benefits")
        st.write("Discover health benefits and what each food is best for.")
    with right:
        st.markdown("### ⚖️ Food Comparison")
        st.write("Compare the nutritional values of two foods.")
        st.markdown("### 📊 Nutrition Charts")
        st.write("Explore high-protein food items.")
        st.markdown("### 🤖 ML Category Prediction")
        st.write("Predict food categories and see how accurate the model is.")


# =========================================================
# SMART FOOD SEARCH
# =========================================================
elif menu == "Smart Food Search":
    st.title("🔍 Smart Food Search")
    st.write(
        "Search using simple requirements such as high protein, "
        "high fiber, weight loss, muscle gain, vegetarian or a food name."
    )

    # The form adds the Search button, and pressing Enter also submits it.
    with st.form("smart_search_form"):
        user_input = st.text_input(
            "Enter your requirement",
            placeholder="Example: High protein foods for muscle gain"
        )
        search_clicked = st.form_submit_button("Search Foods")

    if search_clicked:
        if not user_input.strip():
            st.warning("Please enter your requirement.")
        else:
            keywords, results, note = smart_search(user_input, data, benefits)

            st.write("### 🧠 Detected Keywords")
            st.success(" | ".join(keywords))

            if note:
                st.warning(note)

            if results.empty:
                st.warning(
                    "No matching foods found. Try: protein, fiber, low calorie, "
                    "muscle gain, vegetarian, non-vegetarian, or a food name."
                )
            else:
                st.success(f"{len(results)} foods found!")

                st.subheader("🍎 Food Nutrition")
                display_columns = [
                    "Food", "Calories", "Protein", "Carbs",
                    "Fat", "Fiber", "Category", "Food_Type"
                ]
                display_columns = [
                    col for col in display_columns if col in results.columns
                ]
                st.dataframe(
                    results[display_columns],
                    hide_index=True
                )

                st.subheader("💚 Food Benefits")
                benefit_rows = []
                for _, food_row in results.iterrows():
                    benefit_row = get_benefit_row(food_row["Food"])
                    benefit_rows.append({
                        "Food": food_row["Food"],
                        "Benefits": (
                            benefit_row.get("Benefits", "Not Available")
                            if benefit_row is not None else "Not Available"
                        ),
                        "Best For": (
                            benefit_row.get("Best_For", "Not Available")
                            if benefit_row is not None else "Not Available"
                        )
                    })
                st.dataframe(
                    pd.DataFrame(benefit_rows),
                    hide_index=True
                )


# =========================================================
# NUTRITION CALCULATOR
# =========================================================
elif menu == "Nutrition Calculator":
    st.markdown(
        '<div class="section-heading">🥗 Nutrition Calculator</div>',
        unsafe_allow_html=True
    )
    st.write("Nutrition values are displayed per 100 grams.")
    food_name = st.text_input(
        "Enter Food Name",
        placeholder="Example: Paneer, Banana, Apple"
    )

    if st.button("Calculate Nutrition"):
        if not food_name.strip():
            st.warning("Please enter a food name.")
        else:
            result = find_food(data, food_name)
            if result.empty:
                st.error("Food not found in your dataset.")
            else:
                row = result.iloc[0]
                st.success(f"Food found: {row['Food']}")
                st.caption("Nutrition values per 100 grams")

                c1, c2, c3 = st.columns(3)
                with c1:
                    display_card("Calories", f"{row['Calories']} kcal")
                with c2:
                    display_card("Protein", f"{row['Protein']} g")
                with c3:
                    display_card("Carbs", f"{row['Carbs']} g")

                c4, c5 = st.columns(2)
                with c4:
                    display_card("Fat", f"{row['Fat']} g")
                with c5:
                    display_card("Fiber", f"{row['Fiber']} g")

                st.markdown("### Food Category & Type")
                st.write("**Category:**", row.get("Category", "Not Available"))
                st.write("**Food Type:**", row.get("Food_Type", "Not Available"))

                benefit_row = get_benefit_row(food_name)
                st.markdown("### Health Information")
                if benefit_row is not None:
                    st.markdown("#### 💪 Benefits")
                    st.info(benefit_row.get("Benefits", "Not Available"))
                    st.markdown("#### 🎯 Best For")
                    st.info(benefit_row.get("Best_For", "Not Available"))
                    display_optional_details(
                        benefit_row, ["Food_Type", "Intent", "Data_Basis"]
                    )
                else:
                    st.warning("Benefits information is not available.")

                display_optional_details(row, ["Intent", "Data_Basis"])


# =========================================================
# FOOD BENEFITS
# =========================================================
elif menu == "Food Benefits":
    st.markdown(
        '<div class="section-heading">💪 Food Health Benefits</div>',
        unsafe_allow_html=True
    )
    food_name = st.text_input(
        "Enter Food Name",
        placeholder="Example: Milk, Egg, Paneer"
    )

    if st.button("Find Benefits"):
        if not food_name.strip():
            st.warning("Please enter a food name.")
        else:
            result = find_food(benefits, food_name)
            if result.empty:
                st.error("Benefits not found for this food.")
            else:
                row = result.iloc[0]
                st.success(f"Food found: {row['Food']}")
                st.markdown("### Health Benefits")
                st.info(row.get("Benefits", "Not Available"))
                st.markdown("### Best For")
                st.info(row.get("Best_For", "Not Available"))
                display_optional_details(
                    row, ["Category", "Food_Type", "Intent", "Data_Basis"]
                )


# =========================================================
# FOOD COMPARISON
# =========================================================
elif menu == "Food Comparison":
    st.markdown(
        '<div class="section-heading">⚖️ Food Comparison</div>',
        unsafe_allow_html=True
    )
    st.write("Compare the nutritional values of two different foods.")

    col1, col2 = st.columns(2)
    with col1:
        food1 = st.text_input("First Food", placeholder="Example: Paneer")
    with col2:
        food2 = st.text_input("Second Food", placeholder="Example: Egg")

    if st.button("Compare Foods"):
        if not food1.strip() or not food2.strip():
            st.warning("Please enter both food names.")
        else:
            result1 = find_food(data, food1)
            result2 = find_food(data, food2)

            if result1.empty or result2.empty:
                st.error("One or both foods were not found.")
            else:
                row1 = result1.iloc[0]
                row2 = result2.iloc[0]

                comparison = pd.DataFrame({
                    row1["Food"]: row1[NUTRIENTS],
                    row2["Food"]: row2[NUTRIENTS]
                })
                comparison = comparison.apply(pd.to_numeric, errors="coerce")

                st.success("Comparison completed!")
                st.dataframe(comparison)
                st.markdown("### Visual Comparison")
                st.bar_chart(comparison)


# =========================================================
# NUTRITION CHARTS
# =========================================================
elif menu == "Nutrition Charts":
    st.markdown(
        '<div class="section-heading">📊 Nutrition Analysis</div>',
        unsafe_allow_html=True
    )
    st.write("Explore the top 10 protein-rich foods in your dataset.")

    chart_data = data.dropna(subset=["Protein"]).copy()
    top_foods = chart_data.nlargest(10, "Protein")

    if top_foods.empty:
        st.warning("No valid protein data available.")
    else:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.bar(top_foods["Food"], top_foods["Protein"])
        ax.set_xlabel("Food Items")
        ax.set_ylabel("Protein (g) per 100 g")
        ax.set_title("Top 10 High Protein Foods")
        ax.tick_params(axis="x", labelrotation=40)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Top Protein Foods")
        chart_columns = [
            col for col in ["Food", "Protein", "Calories"]
            if col in top_foods.columns
        ]
        st.dataframe(
            top_foods[chart_columns],
            hide_index=True
        )


# =========================================================
# ML CATEGORY PREDICTION
# =========================================================
elif menu == "ML Category Prediction":
    st.markdown(
        '<div class="section-heading">🤖 Food Category Prediction</div>',
        unsafe_allow_html=True
    )

    model, metrics, model_message = get_model(str(FOOD_PATH), str(BENEFITS_PATH))

    if model is None:
        st.error(model_message)
    else:
        st.success(model_message)

        # ---------- Accuracy section ----------
        st.markdown("### 📈 How Accurate Is the Model?")

        test_percent = metrics["test_accuracy"] * 100
        cv_text = "Not available"
        if metrics.get("cv_accuracy") is not None:
            cv_percent = metrics["cv_accuracy"] * 100
            cv_spread = metrics["cv_std"] * 100
            cv_text = f"{cv_percent:.1f}% (±{cv_spread:.1f})"

        c1, c2, c3 = st.columns(3)
        with c1:
            display_card("Test Accuracy", f"{test_percent:.1f}%")
        with c2:
            display_card("Cross-Validation Accuracy", cv_text)
        with c3:
            display_card("Overall Rating", rate_accuracy(test_percent))

        st.write(
            f"**What this means:** out of every 100 foods the model had never "
            f"seen before, it guessed the correct category for about "
            f"**{round(test_percent)}**. It learned from "
            f"{metrics['train_records']} foods and was tested on "
            f"{metrics['test_records']} different foods."
        )
        st.info(
            "Accuracy here reflects this dataset. The categories were assigned "
            "using nutrition patterns, so the model finds those patterns easily. "
            "Accuracy on a different or real-world dataset can be lower."
        )

        with st.expander("See accuracy for each category"):
            st.write(
                "**Precision:** when the model predicts a category, how often it "
                "is right. **Recall:** of all foods in a category, how many the "
                "model found."
            )
            category_rows = []
            for category, values in metrics["per_category"].items():
                category_rows.append({
                    "Category": category,
                    "Precision (%)": round(values["precision"] * 100, 1),
                    "Recall (%)": round(values["recall"] * 100, 1),
                    "Foods Tested": values["support"],
                })
            st.dataframe(
                pd.DataFrame(category_rows).sort_values(
                    "Precision (%)", ascending=False
                ),
                hide_index=True
            )

        # ---------- Prediction section ----------
        st.markdown("### 🥗 Enter Food Nutrition Values")
        col1, col2 = st.columns(2)

        with col1:
            calories = st.number_input(
                "Calories", min_value=0.0, step=1.0, key="ml_calories"
            )
            protein = st.number_input(
                "Protein", min_value=0.0, step=0.5, key="ml_protein"
            )
            carbs = st.number_input(
                "Carbs", min_value=0.0, step=1.0, key="ml_carbs"
            )

        with col2:
            fat = st.number_input(
                "Fat", min_value=0.0, step=0.5, key="ml_fat"
            )
            fiber = st.number_input(
                "Fiber", min_value=0.0, step=0.5, key="ml_fiber"
            )

        if st.button("🔍 Predict Food Category"):
            try:
                input_data = pd.DataFrame(
                    [[calories, protein, carbs, fat, fiber]],
                    columns=NUTRIENTS
                )
                prediction = model.predict(input_data)[0]
                st.success(f"🎯 Predicted Food Category: {prediction}")

                probabilities = model.predict_proba(input_data)[0]
                top_matches = pd.DataFrame({
                    "Category": model.classes_,
                    "Probability (%)": (probabilities * 100).round(1)
                }).sort_values("Probability (%)", ascending=False).head(3)

                st.markdown("#### Most likely categories")
                st.dataframe(top_matches, hide_index=True)
            except Exception as error:
                st.error("Prediction failed.")
                st.exception(error)


# =========================================================
# FOOTER
# =========================================================
st.divider()
st.markdown(
    """
    <div class="footer">
        <h3>🥗 NutriMind AI</h3>
        Food Nutrition & Health Assistant<br>
        Learn • Eat Healthy • Stay Fit<br><br>
        Student Project
    </div>
    """,
    unsafe_allow_html=True
)