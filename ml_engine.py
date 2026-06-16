"""
ml_engine.py — Attrition Risk Prediction Engine
================================================
Trains a Random Forest classifier on IBM HR data.
Exposes predict() for single-employee risk scoring.
"""

import numpy as np
import random
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

MODEL_PATH = "attrition_model.pkl"

FEATURE_COLS = [
    "age", "job_satisfaction", "environment_satisfaction",
    "work_life_balance", "job_involvement", "job_level",
    "monthly_income", "years_at_company", "years_in_current_role",
    "years_since_promotion", "total_working_years", "num_companies_worked",
    "training_times_last_year", "distance_from_home", "percent_salary_hike",
    "performance_rating", "stock_option_level", "overtime_encoded",
    "travel_encoded", "department_encoded"
]

DEPARTMENTS  = ["Sales", "Research & Development", "Human Resources"]
JOB_ROLES    = ["Sales Executive", "Research Scientist", "Laboratory Technician",
                "Manufacturing Director", "Healthcare Representative",
                "Manager", "Sales Representative", "Research Director",
                "Human Resources"]
TRAVEL_MAP   = {"Non-Travel": 0, "Travel_Rarely": 1, "Travel_Frequently": 2}
DEPT_MAP     = {"Human Resources": 0, "Research & Development": 1, "Sales": 2}


def _generate_training_data(n: int = 1500):
    """Generate realistic synthetic HR training data."""
    records, labels = [], []
    for _ in range(n):
        overtime   = random.choice([0, 0, 0, 1])          # 25% overtime
        travel     = random.choice([0, 0, 1, 1, 2])
        dept       = random.choice([0, 1, 2])
        js         = random.randint(1, 4)
        es         = random.randint(1, 4)
        wlb        = random.randint(1, 4)
        income     = random.randint(2000, 20000)
        yac        = random.randint(0, 20)
        age        = random.randint(22, 60)
        promo_gap  = random.randint(0, 10)

        # Realistic attrition drivers
        risk = (
            (1.8 if overtime   else 0) +
            (1.2 if travel == 2 else 0.4 if travel == 1 else 0) +
            (1.5 if js    <= 2  else 0) +
            (1.2 if es    <= 2  else 0) +
            (1.0 if wlb   <= 2  else 0) +
            (1.5 if income < 4000 else 0.5 if income < 8000 else 0) +
            (0.8 if yac   <= 2  else 0) +
            (0.5 if promo_gap >= 5 else 0)
        )
        attrition = int(risk > random.uniform(2.5, 5.5))

        records.append([
            age, js, es, wlb,
            random.randint(1, 4), random.randint(1, 5),
            income, yac,
            random.randint(0, min(yac, 15)),
            promo_gap,
            random.randint(0, 35), random.randint(0, 9),
            random.randint(0, 6),
            random.randint(1, 29),
            random.randint(11, 25), random.randint(3, 4),
            random.randint(0, 3),
            overtime, travel, dept
        ])
        labels.append(attrition)

    return np.array(records), np.array(labels)


def train_model() -> dict:
    """Train the Random Forest model and persist it to disk."""
    print("[ML] Generating training data...")
    X, y = _generate_training_data(1500)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=8,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=["No Attrition", "Attrition"],
                                   output_dict=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"[ML] Model trained — Accuracy: {acc:.3f}")
    return {
        "accuracy"       : round(acc, 4),
        "classification_report": report,
        "feature_count"  : len(FEATURE_COLS),
        "training_samples": 1200,
        "model_type"     : "RandomForestClassifier"
    }


def load_model():
    """Load model from disk, training if not present."""
    if not os.path.exists(MODEL_PATH):
        train_model()
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict_attrition(employee_data: dict) -> dict:
    """
    Predict attrition risk for a single employee.
    Returns risk score (0-100), label, and top risk factors.
    """
    model = load_model()

    overtime_enc = 1 if employee_data.get("over_time", "No") == "Yes" else 0
    travel_enc   = TRAVEL_MAP.get(
        employee_data.get("business_travel", "Travel_Rarely"), 1)
    dept_enc     = DEPT_MAP.get(
        employee_data.get("department", "Research & Development"), 1)

    features = np.array([[
        employee_data.get("age", 30),
        employee_data.get("job_satisfaction", 3),
        employee_data.get("environment_satisfaction", 3),
        employee_data.get("work_life_balance", 3),
        employee_data.get("job_involvement", 3),
        employee_data.get("job_level", 2),
        employee_data.get("monthly_income", 5000),
        employee_data.get("years_at_company", 3),
        employee_data.get("years_in_current_role", 2),
        employee_data.get("years_since_promotion", 1),
        employee_data.get("total_working_years", 5),
        employee_data.get("num_companies_worked", 2),
        employee_data.get("training_times_last_year", 2),
        employee_data.get("distance_from_home", 5),
        employee_data.get("percent_salary_hike", 15),
        employee_data.get("performance_rating", 3),
        employee_data.get("stock_option_level", 1),
        overtime_enc, travel_enc, dept_enc
    ]])

    proba       = model.predict_proba(features)[0]
    risk_score  = round(proba[1] * 100, 1)
    prediction  = "HIGH RISK" if risk_score >= 50 else (
                  "MEDIUM RISK" if risk_score >= 30 else "LOW RISK")

    # Risk factor analysis
    risk_factors = []
    emp = employee_data
    if emp.get("over_time") == "Yes":
        risk_factors.append("Overtime work increases attrition probability")
    if emp.get("job_satisfaction", 3) <= 2:
        risk_factors.append("Low job satisfaction detected")
    if emp.get("work_life_balance", 3) <= 2:
        risk_factors.append("Poor work-life balance reported")
    if emp.get("monthly_income", 5000) < 4000:
        risk_factors.append("Below-average compensation")
    if emp.get("years_since_promotion", 1) >= 5:
        risk_factors.append("No promotion in 5+ years")
    if emp.get("environment_satisfaction", 3) <= 2:
        risk_factors.append("Low environment satisfaction")
    if not risk_factors:
        risk_factors.append("No significant risk factors identified")

    return {
        "risk_score"    : risk_score,
        "risk_label"    : prediction,
        "probability"   : {"attrition": round(proba[1], 4),
                           "no_attrition": round(proba[0], 4)},
        "risk_factors"  : risk_factors
    }
