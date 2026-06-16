"""
database.py — SQLAlchemy models and DB setup
"""

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class Employee(db.Model):
    __tablename__ = "employees"

    id                       = db.Column(db.Integer, primary_key=True)
    employee_number          = db.Column(db.Integer, unique=True, nullable=False)
    age                      = db.Column(db.Integer)
    department               = db.Column(db.String(50))
    job_role                 = db.Column(db.String(60))
    gender                   = db.Column(db.String(10))
    education                = db.Column(db.Integer)   # 1-5
    marital_status           = db.Column(db.String(20))
    monthly_income           = db.Column(db.Float)
    hourly_rate              = db.Column(db.Float)
    daily_rate               = db.Column(db.Float)
    job_satisfaction         = db.Column(db.Integer)   # 1-4
    environment_satisfaction = db.Column(db.Integer)   # 1-4
    work_life_balance        = db.Column(db.Integer)   # 1-4
    job_involvement          = db.Column(db.Integer)   # 1-4
    job_level                = db.Column(db.Integer)   # 1-5
    years_at_company         = db.Column(db.Integer)
    years_in_current_role    = db.Column(db.Integer)
    years_since_promotion    = db.Column(db.Integer)
    years_with_curr_manager  = db.Column(db.Integer)
    total_working_years      = db.Column(db.Integer)
    num_companies_worked     = db.Column(db.Integer)
    training_times_last_year = db.Column(db.Integer)
    over_time                = db.Column(db.String(5))
    business_travel          = db.Column(db.String(30))
    distance_from_home       = db.Column(db.Integer)
    percent_salary_hike      = db.Column(db.Integer)
    performance_rating       = db.Column(db.Integer)
    stock_option_level       = db.Column(db.Integer)
    attrition                = db.Column(db.String(5))   # Yes/No

    def to_dict(self):
        return {c.name: getattr(self, c.name)
                for c in self.__table__.columns}
