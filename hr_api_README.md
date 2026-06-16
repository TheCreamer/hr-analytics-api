# AI-Powered HR Analytics REST API

**Author:** Kareem Kassamia  
**Stack:** Python, Flask, SQLAlchemy, SQLite, scikit-learn, Anthropic Claude API  
**GitHub:** github.com/TheCreamer

---

## Overview

A production-style RESTful API that combines machine learning and generative AI to deliver intelligent workforce analytics. Built with Flask and SQLite, the API serves employee data through full CRUD endpoints, predicts attrition risk using a trained Random Forest classifier, and generates natural language HR insights using the Anthropic Claude API.

---

## Features

**Software Engineering:**
- Full REST API with 12 endpoints following RESTful conventions
- Full CRUD operations for employee records (GET, POST, PUT, DELETE)
- Pagination, filtering, and query parameter support
- SQLAlchemy ORM with SQLite backend
- Clean modular architecture across 4 Python modules

**Machine Learning:**
- Random Forest classifier trained on synthetic IBM HR dataset
- Predicts employee attrition risk with probability scores (0-100)
- Identifies top risk factors driving each prediction
- Model persistence with pickle serialization
- Retraining endpoint for model lifecycle management

**Generative AI (Anthropic Claude API):**
- AI-powered retention recommendations for at-risk employees
- Natural language query endpoint — ask HR questions in plain English
- AI-generated department health reports
- Executive workforce intelligence summaries

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API health check and endpoint map |
| GET | `/api/employees` | List all employees (paginated) |
| GET | `/api/employees/<id>` | Get single employee profile |
| POST | `/api/employees` | Create new employee record |
| PUT | `/api/employees/<id>` | Update employee record |
| DELETE | `/api/employees/<id>` | Remove employee record |
| GET | `/api/analytics/summary` | Workforce-wide statistics |
| GET | `/api/analytics/attrition` | Attrition by department and role |
| GET | `/api/analytics/department/<name>` | AI department health report |
| POST | `/api/predict/attrition` | ML attrition risk prediction |
| POST | `/api/ai/recommend` | AI retention recommendation |
| POST | `/api/ai/query` | Natural language workforce query |

---

## How to Run

```bash
# Clone the repo
git clone https://github.com/TheCreamer/hr-analytics-api
cd hr-analytics-api

# Install dependencies
pip install -r requirements.txt

# Run the API
python app.py
```

The API will be available at `http://127.0.0.1:5000`

---

## Example API Calls

**Predict attrition risk:**
```bash
curl -X POST http://localhost:5000/api/predict/attrition \
  -H "Content-Type: application/json" \
  -d '{"age": 28, "job_satisfaction": 2, "over_time": "Yes",
       "monthly_income": 3200, "years_at_company": 1,
       "department": "Sales", "work_life_balance": 2}'
```

**Natural language query:**
```bash
curl -X POST http://localhost:5000/api/ai/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Which department has the highest attrition rate?"}'
```

**Get AI retention recommendation:**
```bash
curl -X POST http://localhost:5000/api/ai/recommend \
  -H "Content-Type: application/json" \
  -d '{"employee": {"department": "Sales", "job_role": "Sales Representative",
       "monthly_income": 3000, "over_time": "Yes", "job_satisfaction": 2}}'
```

---

## Architecture

```
hr_analytics_api/
├── app.py          — Flask application, all route handlers
├── database.py     — SQLAlchemy models (Employee)
├── ml_engine.py    — Random Forest training and prediction
├── ai_engine.py    — Anthropic Claude API integration
├── requirements.txt
└── README.md
```

---

## Relevance to Federal Roles

- **DISA IT Project Manager** — REST API design, software lifecycle, integration patterns
- **CISA Cybersecurity** — Secure API development, data protection, system design
- **Census / CBP Data Scientist** — ML model development, data pipeline architecture
- **WHS Program Analyst** — HR analytics, workforce intelligence, data-driven recommendations
