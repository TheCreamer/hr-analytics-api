"""
app.py — AI-Powered HR Analytics REST API
==========================================
Author : Kareem Kassamia
Stack  : Python, Flask, SQLAlchemy, SQLite,
         scikit-learn (Random Forest), Anthropic Claude API

REST API serving HR employee data, ML attrition predictions,
and AI-generated workforce insights via the Anthropic API.

Endpoints
─────────
GET    /                          — API health check and endpoint map
GET    /api/employees             — List all employees (paginated)
GET    /api/employees/<id>        — Get single employee profile
POST   /api/employees             — Create new employee record
PUT    /api/employees/<id>        — Update employee record
DELETE /api/employees/<id>        — Remove employee record
GET    /api/analytics/summary     — Workforce-wide statistics
GET    /api/analytics/attrition   — Attrition analysis by department/role
GET    /api/analytics/department/<name> — Department health report (AI)
POST   /api/predict/attrition     — ML attrition risk prediction
POST   /api/ai/recommend          — AI retention recommendation
POST   /api/ai/query              — Natural language workforce query
GET    /api/model/train           — Retrain the ML model
GET    /api/model/info            — Model metadata and accuracy
"""

from flask import Flask, jsonify, request, abort
from database import db, Employee
from ml_engine import predict_attrition, train_model, load_model, MODEL_PATH
from ai_engine import (generate_attrition_recommendation,
                       generate_workforce_insights,
                       natural_language_query,
                       generate_department_report)
import random
import os


# ─────────────────────────────────────────────
# APP FACTORY
# ─────────────────────────────────────────────
def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///hr_analytics.db"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
    app.config["JSON_SORT_KEYS"] = False
    db.init_app(app)
    return app


app = create_app()


# ─────────────────────────────────────────────
# SEED DATA
# ─────────────────────────────────────────────
DEPARTMENTS  = ["Sales", "Research & Development", "Human Resources"]
JOB_ROLES    = {
    "Sales"                  : ["Sales Executive", "Sales Representative", "Manager"],
    "Research & Development" : ["Research Scientist", "Laboratory Technician",
                                "Manufacturing Director", "Healthcare Representative",
                                "Research Director", "Manager"],
    "Human Resources"        : ["Human Resources", "Manager"]
}
TRAVEL       = ["Non-Travel", "Travel_Rarely", "Travel_Frequently"]


def seed_database(n: int = 200):
    """Seed the database with synthetic employee records."""
    if Employee.query.count() > 0:
        return

    for i in range(1, n + 1):
        dept     = random.choice(DEPARTMENTS)
        role     = random.choice(JOB_ROLES[dept])
        overtime = random.choice(["No", "No", "No", "Yes"])
        js       = random.randint(1, 4)
        income   = random.randint(2000, 20000)
        yac      = random.randint(0, 20)

        # Realistic attrition label
        risk = (1.5 if overtime == "Yes" else 0) + \
               (1.2 if js <= 2 else 0) + \
               (1.0 if income < 4000 else 0)
        attrition = "Yes" if risk > random.uniform(1, 3) else "No"

        emp = Employee(
            employee_number          = 1000 + i,
            age                      = random.randint(22, 60),
            department               = dept,
            job_role                 = role,
            gender                   = random.choice(["Male", "Female"]),
            education                = random.randint(1, 5),
            marital_status           = random.choice(["Single", "Married", "Divorced"]),
            monthly_income           = income,
            hourly_rate              = random.randint(30, 100),
            daily_rate               = random.randint(100, 1500),
            job_satisfaction         = js,
            environment_satisfaction = random.randint(1, 4),
            work_life_balance        = random.randint(1, 4),
            job_involvement          = random.randint(1, 4),
            job_level                = random.randint(1, 5),
            years_at_company         = yac,
            years_in_current_role    = random.randint(0, min(yac, 15)),
            years_since_promotion    = random.randint(0, min(yac, 10)),
            years_with_curr_manager  = random.randint(0, min(yac, 12)),
            total_working_years      = random.randint(yac, 35),
            num_companies_worked     = random.randint(0, 9),
            training_times_last_year = random.randint(0, 6),
            over_time                = overtime,
            business_travel          = random.choice(TRAVEL),
            distance_from_home       = random.randint(1, 29),
            percent_salary_hike      = random.randint(11, 25),
            performance_rating       = random.randint(3, 4),
            stock_option_level       = random.randint(0, 3),
            attrition                = attrition
        )
        db.session.add(emp)

    db.session.commit()
    print(f"[DB] Seeded {n} employee records.")


# ─────────────────────────────────────────────
# ROUTES — CORE
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return jsonify({
        "api"     : "AI-Powered HR Analytics REST API",
        "author"  : "Kareem Kassamia",
        "version" : "1.0.0",
        "stack"   : ["Flask", "SQLAlchemy", "SQLite",
                     "scikit-learn (Random Forest)", "Anthropic Claude API"],
        "endpoints": {
            "employees"  : [
                "GET  /api/employees",
                "GET  /api/employees/<id>",
                "POST /api/employees",
                "PUT  /api/employees/<id>",
                "DELETE /api/employees/<id>"
            ],
            "analytics"  : [
                "GET /api/analytics/summary",
                "GET /api/analytics/attrition",
                "GET /api/analytics/department/<name>"
            ],
            "ml_predict" : ["POST /api/predict/attrition"],
            "ai_insights": [
                "POST /api/ai/recommend",
                "POST /api/ai/query"
            ],
            "model"      : [
                "GET /api/model/train",
                "GET /api/model/info"
            ]
        }
    })


# ─────────────────────────────────────────────
# ROUTES — EMPLOYEES (CRUD)
# ─────────────────────────────────────────────
@app.route("/api/employees", methods=["GET"])
def get_employees():
    """List employees with optional filtering and pagination."""
    page       = request.args.get("page", 1, type=int)
    per_page   = request.args.get("per_page", 20, type=int)
    dept       = request.args.get("department")
    attrition  = request.args.get("attrition")

    query = Employee.query
    if dept:
        query = query.filter(Employee.department.ilike(f"%{dept}%"))
    if attrition:
        query = query.filter(Employee.attrition == attrition)

    paginated = query.paginate(page=page, per_page=per_page, error_out=False)

    return jsonify({
        "total"      : paginated.total,
        "page"       : page,
        "per_page"   : per_page,
        "pages"      : paginated.pages,
        "employees"  : [e.to_dict() for e in paginated.items]
    })


@app.route("/api/employees/<int:emp_id>", methods=["GET"])
def get_employee(emp_id):
    """Get a single employee profile by ID."""
    emp = Employee.query.get_or_404(emp_id)
    return jsonify(emp.to_dict())


@app.route("/api/employees", methods=["POST"])
def create_employee():
    """Create a new employee record."""
    data = request.get_json()
    if not data:
        abort(400, "JSON body required")

    emp = Employee(**{k: v for k, v in data.items()
                    if hasattr(Employee, k) and k != "id"})
    db.session.add(emp)
    db.session.commit()

    return jsonify({"message": "Employee created", "id": emp.id,
                    "employee": emp.to_dict()}), 201


@app.route("/api/employees/<int:emp_id>", methods=["PUT"])
def update_employee(emp_id):
    """Update an existing employee record."""
    emp  = Employee.query.get_or_404(emp_id)
    data = request.get_json()
    if not data:
        abort(400, "JSON body required")

    for key, value in data.items():
        if hasattr(emp, key) and key not in ("id", "employee_number"):
            setattr(emp, key, value)

    db.session.commit()
    return jsonify({"message": "Employee updated", "employee": emp.to_dict()})


@app.route("/api/employees/<int:emp_id>", methods=["DELETE"])
def delete_employee(emp_id):
    """Remove an employee record."""
    emp = Employee.query.get_or_404(emp_id)
    db.session.delete(emp)
    db.session.commit()
    return jsonify({"message": f"Employee {emp_id} deleted"})


# ─────────────────────────────────────────────
# ROUTES — ANALYTICS
# ─────────────────────────────────────────────
@app.route("/api/analytics/summary")
def workforce_summary():
    """Return aggregate workforce statistics."""
    total      = Employee.query.count()
    attrition  = Employee.query.filter_by(attrition="Yes").count()
    overtime   = Employee.query.filter_by(over_time="Yes").count()

    dept_counts = {}
    for d in DEPARTMENTS:
        total_d = Employee.query.filter_by(department=d).count()
        attr_d  = Employee.query.filter_by(department=d, attrition="Yes").count()
        dept_counts[d] = {
            "total"          : total_d,
            "attrition_count": attr_d,
            "attrition_rate" : round(attr_d / total_d * 100, 1) if total_d else 0
        }

    avg_income = db.session.query(
        db.func.avg(Employee.monthly_income)).scalar() or 0
    avg_tenure = db.session.query(
        db.func.avg(Employee.years_at_company)).scalar() or 0

    stats = {
        "total_employees"     : total,
        "attrition_count"     : attrition,
        "attrition_rate_pct"  : round(attrition / total * 100, 1) if total else 0,
        "overtime_count"      : overtime,
        "overtime_rate_pct"   : round(overtime / total * 100, 1) if total else 0,
        "avg_monthly_income"  : round(avg_income, 2),
        "avg_tenure_years"    : round(avg_tenure, 1),
        "by_department"       : dept_counts
    }
    return jsonify(stats)


@app.route("/api/analytics/attrition")
def attrition_analysis():
    """Detailed attrition breakdown by department and job role."""
    results = []
    for dept in DEPARTMENTS:
        roles = JOB_ROLES[dept]
        for role in roles:
            total = Employee.query.filter_by(
                department=dept, job_role=role).count()
            attr  = Employee.query.filter_by(
                department=dept, job_role=role, attrition="Yes").count()
            if total > 0:
                results.append({
                    "department"    : dept,
                    "job_role"      : role,
                    "total"         : total,
                    "attrition"     : attr,
                    "retention_rate": round((total - attr) / total * 100, 1)
                })

    results.sort(key=lambda x: x["attrition"], reverse=True)
    return jsonify({"attrition_by_role": results})


@app.route("/api/analytics/department/<dept_name>")
def department_report(dept_name):
    """AI-generated department health report using Claude."""
    total = Employee.query.filter(
        Employee.department.ilike(f"%{dept_name}%")).count()
    if total == 0:
        abort(404, f"Department '{dept_name}' not found")

    attr  = Employee.query.filter(
        Employee.department.ilike(f"%{dept_name}%"),
        Employee.attrition == "Yes").count()
    ot    = Employee.query.filter(
        Employee.department.ilike(f"%{dept_name}%"),
        Employee.over_time == "Yes").count()
    avg_js = db.session.query(db.func.avg(Employee.job_satisfaction)).filter(
        Employee.department.ilike(f"%{dept_name}%")).scalar() or 0
    avg_in = db.session.query(db.func.avg(Employee.monthly_income)).filter(
        Employee.department.ilike(f"%{dept_name}%")).scalar() or 0

    stats = {
        "department"         : dept_name,
        "total_employees"    : total,
        "attrition_count"    : attr,
        "attrition_rate_pct" : round(attr / total * 100, 1),
        "overtime_count"     : ot,
        "avg_job_satisfaction": round(avg_js, 2),
        "avg_monthly_income" : round(avg_in, 2)
    }

    ai_report = generate_department_report(dept_name, stats)
    stats["ai_health_summary"] = ai_report
    return jsonify(stats)


# ─────────────────────────────────────────────
# ROUTES — ML PREDICTION
# ─────────────────────────────────────────────
@app.route("/api/predict/attrition", methods=["POST"])
def predict():
    """
    Predict attrition risk for an employee using Random Forest model.

    POST body (JSON): Employee profile fields
    Returns: risk_score (0-100), risk_label, probability, risk_factors
    """
    data = request.get_json()
    if not data:
        abort(400, "JSON body with employee data required")

    result = predict_attrition(data)
    return jsonify({
        "input"      : data,
        "prediction" : result,
        "model"      : "RandomForestClassifier"
    })


# ─────────────────────────────────────────────
# ROUTES — AI INSIGHTS (Anthropic Claude)
# ─────────────────────────────────────────────
@app.route("/api/ai/recommend", methods=["POST"])
def ai_recommend():
    """
    Generate AI-powered retention recommendation for an employee.
    Uses Anthropic Claude API to produce plain-language HR guidance.

    POST body: { "employee": {...}, "prediction": {...} }
    """
    data       = request.get_json()
    employee   = data.get("employee", {})
    prediction = data.get("prediction") or predict_attrition(employee)

    recommendation = generate_attrition_recommendation(employee, prediction)
    return jsonify({
        "employee_snapshot" : {
            "department"    : employee.get("department"),
            "job_role"      : employee.get("job_role"),
            "risk_score"    : prediction.get("risk_score")
        },
        "ai_recommendation" : recommendation,
        "ai_model"          : "claude-sonnet-4-20250514"
    })


@app.route("/api/ai/query", methods=["POST"])
def ai_query():
    """
    Natural language workforce query endpoint.
    HR managers can ask questions in plain English.

    POST body: { "question": "Which department has the highest attrition?" }
    """
    data     = request.get_json()
    question = data.get("question", "")
    if not question:
        abort(400, "A 'question' field is required")

    # Build context from live database
    total   = Employee.query.count()
    attr    = Employee.query.filter_by(attrition="Yes").count()
    dept_stats = {}
    for d in DEPARTMENTS:
        total_d = Employee.query.filter_by(department=d).count()
        attr_d  = Employee.query.filter_by(department=d, attrition="Yes").count()
        dept_stats[d] = {
            "total": total_d,
            "attrition": attr_d,
            "rate": round(attr_d / total_d * 100, 1) if total_d else 0
        }

    context = {
        "total_employees"   : total,
        "overall_attrition" : round(attr / total * 100, 1) if total else 0,
        "departments"       : dept_stats
    }

    answer = natural_language_query(question, context)
    return jsonify({
        "question": question,
        "answer"  : answer,
        "context_used": context,
        "ai_model": "claude-sonnet-4-20250514"
    })


# ─────────────────────────────────────────────
# ROUTES — MODEL MANAGEMENT
# ─────────────────────────────────────────────
@app.route("/api/model/train")
def retrain_model():
    """Retrain the Random Forest attrition prediction model."""
    metrics = train_model()
    return jsonify({"message": "Model retrained successfully", "metrics": metrics})


@app.route("/api/model/info")
def model_info():
    """Return model metadata and training configuration."""
    trained = os.path.exists(MODEL_PATH)
    return jsonify({
        "model_type"     : "RandomForestClassifier",
        "framework"      : "scikit-learn",
        "target"         : "Employee Attrition (Binary)",
        "feature_count"  : 20,
        "trained"        : trained,
        "features"       : [
            "age", "job_satisfaction", "environment_satisfaction",
            "work_life_balance", "job_involvement", "job_level",
            "monthly_income", "years_at_company", "years_in_current_role",
            "years_since_promotion", "total_working_years",
            "num_companies_worked", "training_times_last_year",
            "distance_from_home", "percent_salary_hike",
            "performance_rating", "stock_option_level",
            "overtime_encoded", "travel_encoded", "department_encoded"
        ],
        "ai_integration" : "Anthropic Claude claude-sonnet-4-20250514"
    })


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        seed_database(200)
        load_model()  # Ensure model is trained on startup
    print("\n[*] AI-Powered HR Analytics API running on http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
