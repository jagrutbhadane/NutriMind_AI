"""NutriMind AI command-line tools.

Examples:
  python cli.py nutrition Paneer
  python cli.py benefits Egg
  python cli.py compare Paneer Egg
  python cli.py recommend protein --n 5
  python cli.py stats
  python cli.py chart
"""
import argparse

import matplotlib.pyplot as plt
import pandas as pd

from data import NUTRIENTS, find_food, load_benefits, load_food

# goal -> (description, column to sort by, ascending?)
GOALS = {
    "muscle": ("Muscle gain: highest calorie foods", "Calories", False),
    "weight-loss": ("Weight loss: lowest calorie foods", "Calories", True),
    "healthy": ("Healthy diet: highest fiber foods", "Fiber", False),
    "protein": ("High protein foods", "Protein", False),
}


def get_one(df, name):
    matches = find_food(df, name)
    if matches.empty:
        print(f"'{name}' was not found in the dataset.")
        return None
    return matches.iloc[0]


def cmd_nutrition(args):
    row = get_one(load_food(), args.food)
    if row is None:
        return
    print(f"\n{row['Food']}  ({row['Category']}, {row['Food_Type']})")
    print("Values per 100 g:")
    for nutrient in NUTRIENTS:
        unit = "kcal" if nutrient == "Calories" else "g"
        print(f"  {nutrient:<9} {row[nutrient]} {unit}")


def cmd_benefits(args):
    row = get_one(load_benefits(), args.food)
    if row is None:
        return
    print(f"\n{row['Food']}")
    print(f"  Benefits: {row.get('Benefits', 'Not available')}")
    print(f"  Best for: {row.get('Best_For', 'Not available')}")


def cmd_compare(args):
    food = load_food()
    row1 = get_one(food, args.first)
    row2 = get_one(food, args.second)
    if row1 is None or row2 is None:
        return
    table = pd.DataFrame({
        row1["Food"]: row1[NUTRIENTS],
        row2["Food"]: row2[NUTRIENTS],
    })
    print("\nNutrition comparison (per 100 g)")
    print(table.to_string())


def cmd_recommend(args):
    description, column, ascending = GOALS[args.goal]
    top = load_food().sort_values(column, ascending=ascending).head(args.n)
    print(f"\n{description}")
    print(top[["Food"] + NUTRIENTS].to_string(index=False))


def cmd_stats(args):
    food = load_food()
    print(food[NUTRIENTS].describe().round(2).to_string())
    print("\nAverage per 100 g:")
    print(food[NUTRIENTS].mean().round(2).to_string())


def cmd_chart(args):
    top = load_food().dropna(subset=["Protein"]).nlargest(10, "Protein")
    plt.figure(figsize=(11, 5))
    plt.bar(top["Food"], top["Protein"])
    plt.title("Top 10 High Protein Foods")
    plt.xlabel("Food")
    plt.ylabel("Protein (g) per 100 g")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.show()


def build_parser():
    parser = argparse.ArgumentParser(description="NutriMind AI command-line tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("nutrition", help="Show nutrition for one food")
    p.add_argument("food")
    p.set_defaults(func=cmd_nutrition)

    p = sub.add_parser("benefits", help="Show health benefits for one food")
    p.add_argument("food")
    p.set_defaults(func=cmd_benefits)

    p = sub.add_parser("compare", help="Compare two foods")
    p.add_argument("first")
    p.add_argument("second")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("recommend", help="Suggest foods for a goal")
    p.add_argument("goal", choices=GOALS.keys())
    p.add_argument("--n", type=int, default=5, help="How many foods to show")
    p.set_defaults(func=cmd_recommend)

    p = sub.add_parser("stats", help="Dataset summary statistics")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("chart", help="Chart the top 10 protein foods")
    p.set_defaults(func=cmd_chart)

    return parser


def main():
    args = build_parser().parse_args()
    try:
        args.func(args)
    except FileNotFoundError as error:
        print(f"Dataset file not found: {error.filename}")


if __name__ == "__main__":
    main()
