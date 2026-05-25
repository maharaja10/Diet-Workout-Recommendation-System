import pandas as pd


def load_and_preprocess_data(food_path: str, exercise_path: str, gym_path: str):
    """Load and standardize food, workout, and gym datasets."""
    food_df = pd.read_csv(food_path, on_bad_lines="skip")
    food_df.columns = (
        food_df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\(\)\/]+", "_", regex=True)
        .str.strip("_")
    )
    food_df = food_df.drop_duplicates().copy()

    calorie_col = next((c for c in food_df.columns if "calorie" in c), None)
    protein_col = next((c for c in food_df.columns if "protein" in c), None)
    carbs_col = next((c for c in food_df.columns if "carbohydrate" in c), None)
    fat_col = next((c for c in food_df.columns if c.startswith("fat")), None)

    rename_map = {}
    if calorie_col:
        rename_map[calorie_col] = "calories"
    if protein_col:
        rename_map[protein_col] = "protein"
    if carbs_col:
        rename_map[carbs_col] = "carbs"
    if fat_col:
        rename_map[fat_col] = "fat"
    food_df = food_df.rename(columns=rename_map)

    for col in ["calories", "protein", "carbs", "fat"]:
        if col in food_df.columns:
            food_df[col] = pd.to_numeric(food_df[col], errors="coerce")
        else:
            food_df[col] = 0.0

    food_df = food_df.fillna(food_df.median(numeric_only=True))

    if "meal_type" in food_df.columns:
        food_df["meal_type"] = food_df["meal_type"].astype(str).str.strip().str.title()

    if "food_item" not in food_df.columns:
        first_col = food_df.columns[0]
        food_df = food_df.rename(columns={first_col: "food_item"})

    exercise_df = pd.read_csv(exercise_path, on_bad_lines="skip")
    exercise_df.columns = (
        exercise_df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\(\)\/]+", "_", regex=True)
        .str.strip("_")
    )
    exercise_df = exercise_df.drop_duplicates().copy()
    if "title" in exercise_df.columns:
        exercise_df = exercise_df.dropna(subset=["title"])
    exercise_df = exercise_df.fillna("Unknown")

    for col in ["level", "goal"]:
        if col in exercise_df.columns:
            exercise_df[col] = (
                exercise_df[col]
                .astype(str)
                .str.replace(r"[\[\]']", "", regex=True)
                .str.strip()
            )

    for col in ["program_length", "time_per_workout", "total_exercises"]:
        if col in exercise_df.columns:
            exercise_df[col] = pd.to_numeric(exercise_df[col], errors="coerce")

    gym_df = pd.read_csv(gym_path, on_bad_lines="skip")
    gym_df.columns = (
        gym_df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\(\)\/]+", "_", regex=True)
        .str.strip("_")
    )
    gym_df = gym_df.drop_duplicates().copy()
    gym_df = gym_df.fillna("Unknown")

    if "goal" in gym_df.columns:
        gym_df["goal"] = gym_df["goal"].astype(str).str.strip().str.lower()
    if "bmi_category" in gym_df.columns:
        gym_df["bmi_category"] = gym_df["bmi_category"].astype(str).str.strip().str.title()

    return food_df, exercise_df, gym_df


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    if weight_kg <= 0 or height_cm <= 0:
        return 0.0
    height_m = height_cm / 100.0
    return round(weight_kg / (height_m ** 2), 2)


def classify_bmi(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25.0:
        return "Normal"
    if bmi < 30.0:
        return "Overweight"
    return "Obese"


def calculate_daily_calories(
    age: int,
    weight_kg: float,
    height_cm: float,
    gender: str,
    goal: str,
    activity_level: str,
) -> int:
    if gender.lower() == "male":
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    else:
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161

    activity_map = {
        "Sedentary": 1.2,
        "Lightly Active": 1.375,
        "Moderately Active": 1.55,
        "Very Active": 1.725,
        "Extra Active": 1.9,
    }
    tdee = bmr * activity_map.get(activity_level, 1.55)

    goal_adjustment = {
        "Weight Loss": -400,
        "Muscle Gain": 400,
        "Maintain": 0,
    }
    return int(max(1200, tdee + goal_adjustment.get(goal, 0)))


def split_calories(daily_calories: int) -> dict:
    return {
        "Breakfast": int(daily_calories * 0.30),
        "Lunch": int(daily_calories * 0.40),
        "Dinner": int(daily_calories * 0.30),
    }


def calculate_macro_targets(daily_calories: int, goal: str) -> dict:
    macro_pct = {
        "Weight Loss": {"protein": 0.35, "carbs": 0.40, "fat": 0.25},
        "Muscle Gain": {"protein": 0.30, "carbs": 0.50, "fat": 0.20},
        "Maintain": {"protein": 0.30, "carbs": 0.40, "fat": 0.30},
    }
    pct = macro_pct.get(goal, macro_pct["Maintain"])

    protein_g = round((daily_calories * pct["protein"]) / 4, 1)
    carbs_g = round((daily_calories * pct["carbs"]) / 4, 1)
    fat_g = round((daily_calories * pct["fat"]) / 9, 1)

    return {
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fat_g": fat_g,
        "protein_pct": int(pct["protein"] * 100),
        "carbs_pct": int(pct["carbs"] * 100),
        "fat_pct": int(pct["fat"] * 100),
    }


def _macro_score(meal_row: pd.Series, macro_targets: dict, meal_fraction: float) -> float:
    target_protein = macro_targets["protein_g"] * meal_fraction
    target_carbs = macro_targets["carbs_g"] * meal_fraction
    target_fat = macro_targets["fat_g"] * meal_fraction

    protein = float(meal_row.get("protein", 0) or 0)
    carbs = float(meal_row.get("carbs", 0) or 0)
    fat = float(meal_row.get("fat", 0) or 0)

    return round(
        abs(protein - target_protein)
        + abs(carbs - target_carbs)
        + abs(fat - target_fat),
        3,
    )


def recommend_meals_by_calorie(
    food_df: pd.DataFrame,
    calorie_target: float,
    meal_type: str,
    diet_preference: str,
    top_n: int = 5,
    macro_targets: dict | None = None,
    meal_fraction: float = 0.33,
) -> pd.DataFrame:
    if food_df.empty or "food_item" not in food_df.columns:
        return pd.DataFrame()

    df = food_df.copy()
    for col in ["calories", "protein", "carbs", "fat"]:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "meal_type" in df.columns:
        meal_filtered = df[df["meal_type"].str.lower() == meal_type.lower()]
        if len(meal_filtered) >= max(1, top_n):
            df = meal_filtered

    non_veg_terms = [
        "chicken", "beef", "pork", "fish", "shrimp", "salmon",
        "tuna", "turkey", "lamb", "mutton", "prawn", "meat", "bacon",
    ]
    if diet_preference == "Vegetarian":
        veg_df = df[
            ~df["food_item"].astype(str).str.lower().apply(
                lambda name: any(term in name for term in non_veg_terms)
            )
        ]
        if len(veg_df) >= max(1, top_n):
            df = veg_df

    df = df.copy()
    df["calorie_gap"] = (df["calories"] - calorie_target).abs()

    selected = df
    for tolerance in (0.10, 0.20, 0.30):
        window = df[df["calories"].between(
            calorie_target * (1 - tolerance),
            calorie_target * (1 + tolerance),
        )]
        if len(window) >= max(1, top_n):
            selected = window
            break

    if macro_targets is not None:
        selected = selected.copy()
        selected["macro_score"] = selected.apply(
            lambda row: _macro_score(row, macro_targets, meal_fraction),
            axis=1,
        )
        selected = selected.sort_values(["macro_score", "calorie_gap"])
    else:
        selected = selected.sort_values("calorie_gap")

    columns = ["food_item", "calories", "protein", "carbs", "fat", "calorie_gap"]
    if "category" in selected.columns:
        columns.insert(1, "category")
    if "macro_score" in selected.columns:
        columns.append("macro_score")

    return selected[[c for c in columns if c in selected.columns]].head(top_n).reset_index(drop=True)


def recommend_daily_meals(
    food_df: pd.DataFrame,
    calorie_split: dict,
    diet_preference: str,
    macro_targets: dict,
    top_n: int = 5,
) -> dict:
    meal_fractions = {"Breakfast": 0.30, "Lunch": 0.40, "Dinner": 0.30}
    result = {}
    for meal_name, meal_cal in calorie_split.items():
        result[meal_name] = recommend_meals_by_calorie(
            food_df,
            calorie_target=meal_cal,
            meal_type=meal_name,
            diet_preference=diet_preference,
            top_n=top_n,
            macro_targets=macro_targets,
            meal_fraction=meal_fractions.get(meal_name, 0.33),
        )
    return result


def _estimate_workout_burn(minutes: float, goal: str) -> int:
    if minutes <= 0:
        return 0
    met_map = {
        "Weight Loss": 7.0,
        "Muscle Gain": 5.5,
        "Maintain": 5.0,
    }
    met = met_map.get(goal, 5.5)
    return int(minutes * met * 70 / 60)


def recommend_workouts(
    exercise_df: pd.DataFrame,
    goal: str,
    calorie_burn_target: int,
    top_n: int = 8,
) -> pd.DataFrame:
    if exercise_df.empty:
        return pd.DataFrame()

    goal_keywords = {
        "Weight Loss": ["fat", "burn", "weight", "cardio", "endurance"],
        "Muscle Gain": ["muscle", "strength", "mass", "bodybuilding", "power"],
        "Maintain": ["fitness", "conditioning", "athletic", "general", "strength"],
    }
    keywords = goal_keywords.get(goal, [])

    working = exercise_df.copy()
    goal_col = working.get("goal", pd.Series(["" for _ in range(len(working))]))
    mask = goal_col.astype(str).str.lower().apply(
        lambda val: any(keyword in val for keyword in keywords)
    )
    filtered = working[mask]
    if filtered.empty:
        filtered = working

    filtered = filtered.copy()
    filtered["time_per_workout"] = pd.to_numeric(filtered.get("time_per_workout", 0), errors="coerce").fillna(0)
    filtered["program_length"] = pd.to_numeric(filtered.get("program_length", 0), errors="coerce").fillna(0)

    filtered["estimated_calories_burned"] = filtered["time_per_workout"].apply(
        lambda mins: _estimate_workout_burn(float(mins), goal)
    )
    filtered["calorie_alignment"] = (filtered["estimated_calories_burned"] - calorie_burn_target).abs()

    ranked = filtered.sort_values(["calorie_alignment", "time_per_workout"], ascending=[True, True]).head(top_n)

    out = pd.DataFrame(
        {
            "Workout Name": ranked.get("title", "N/A"),
            "Goal Tags": ranked.get("goal", "N/A"),
            "Duration (weeks)": ranked.get("program_length", 0),
            "Time/Workout (min)": ranked.get("time_per_workout", 0),
            "Estimated Calories Burned": ranked.get("estimated_calories_burned", 0),
            "Calorie Alignment Gap": ranked.get("calorie_alignment", 0),
        }
    )
    return out.reset_index(drop=True)


def generate_weekly_meal_plan(
    food_df: pd.DataFrame,
    calorie_split: dict,
    diet_preference: str,
    macro_targets: dict,
) -> pd.DataFrame:
    meal_fractions = {"Breakfast": 0.30, "Lunch": 0.40, "Dinner": 0.30}
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    rows = []
    for day_idx, day_name in enumerate(days):
        day_total_cal = 0.0
        day_total_protein = 0.0
        day_total_carbs = 0.0
        day_total_fat = 0.0
        row = {"Day": day_name}

        for meal_name in ["Breakfast", "Lunch", "Dinner"]:
            candidates = recommend_meals_by_calorie(
                food_df,
                calorie_target=calorie_split[meal_name],
                meal_type=meal_name,
                diet_preference=diet_preference,
                top_n=12,
                macro_targets=macro_targets,
                meal_fraction=meal_fractions[meal_name],
            )

            if candidates.empty:
                row[meal_name] = "No recommendation"
                continue

            selected_index = day_idx % len(candidates)
            selected = candidates.iloc[selected_index]

            row[meal_name] = str(selected.get("food_item", "N/A"))
            day_total_cal += float(selected.get("calories", 0) or 0)
            day_total_protein += float(selected.get("protein", 0) or 0)
            day_total_carbs += float(selected.get("carbs", 0) or 0)
            day_total_fat += float(selected.get("fat", 0) or 0)

        row["Total Calories"] = round(day_total_cal, 1)
        row["Protein (g)"] = round(day_total_protein, 1)
        row["Carbs (g)"] = round(day_total_carbs, 1)
        row["Fat (g)"] = round(day_total_fat, 1)
        rows.append(row)

    return pd.DataFrame(rows)


def calculate_health_score(
    bmi: float,
    calorie_target: float,
    total_calories: float,
    macro_targets: dict,
    actual_macros: dict,
) -> dict:
    if 18.5 <= bmi < 25:
        bmi_score = 10
    elif bmi >= 30:
        bmi_score = 5
    else:
        bmi_score = 7

    calorie_diff_pct = abs(total_calories - calorie_target) / max(calorie_target, 1) * 100
    if calorie_diff_pct < 10:
        calorie_score = 10
    elif calorie_diff_pct < 20:
        calorie_score = 7
    else:
        calorie_score = 5

    macro_diffs = []
    macro_pairs = [
        ("protein_g", "protein"),
        ("carbs_g", "carbs"),
        ("fat_g", "fat"),
    ]
    for target_key, actual_key in macro_pairs:
        target_val = float(macro_targets.get(target_key, 0) or 0)
        actual_val = float(actual_macros.get(actual_key, 0) or 0)
        diff_pct = abs(actual_val - target_val) / max(target_val, 1) * 100
        macro_diffs.append(diff_pct)

    avg_macro_diff = sum(macro_diffs) / len(macro_diffs) if macro_diffs else 100
    if avg_macro_diff < 10:
        macro_score = 10
    elif avg_macro_diff < 20:
        macro_score = 7
    else:
        macro_score = 5

    final_score = round((bmi_score + calorie_score + macro_score) / 3, 1)
    if final_score >= 8:
        status = "Good"
    elif final_score >= 6:
        status = "Moderate"
    else:
        status = "Poor"

    return {
        "health_score": final_score,
        "status": status,
        "bmi_score": bmi_score,
        "calorie_score": calorie_score,
        "macro_score": macro_score,
        "calorie_diff_pct": round(calorie_diff_pct, 1),
        "avg_macro_diff_pct": round(avg_macro_diff, 1),
    }
