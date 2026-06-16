"""
ai_engine.py — Anthropic AI Workforce Intelligence Engine
==========================================================
Uses the Anthropic Claude API to generate natural language
insights, recommendations, and analysis from workforce data.
"""

import json
import requests


ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
MODEL         = "claude-sonnet-4-20250514"


def _call_claude(prompt: str, system: str, max_tokens: int = 600) -> str:
    """Call the Anthropic API and return the text response."""
    response = requests.post(
        ANTHROPIC_URL,
        headers={"Content-Type": "application/json"},
        json={
            "model"     : MODEL,
            "max_tokens": max_tokens,
            "system"    : system,
            "messages"  : [{"role": "user", "content": prompt}]
        }
    )
    data = response.json()
    if "content" in data and data["content"]:
        return data["content"][0]["text"].strip()
    return "AI analysis unavailable. Please check API configuration."


def generate_attrition_recommendation(employee_data: dict,
                                       prediction: dict) -> str:
    """
    Generate a plain-language retention recommendation for a
    specific employee based on their profile and risk prediction.
    """
    system = (
        "You are a federal HR analytics AI assistant specializing in "
        "workforce retention strategy. Provide concise, actionable "
        "recommendations in 3-4 sentences. Be specific and data-driven."
    )
    prompt = f"""
An HR analyst needs a retention recommendation for the following employee:

Employee Profile:
- Department     : {employee_data.get('department', 'Unknown')}
- Job Role       : {employee_data.get('job_role', 'Unknown')}
- Age            : {employee_data.get('age', 'Unknown')}
- Monthly Income : ${employee_data.get('monthly_income', 0):,.0f}
- Job Satisfaction (1-4): {employee_data.get('job_satisfaction', 'Unknown')}
- Work-Life Balance (1-4): {employee_data.get('work_life_balance', 'Unknown')}
- Overtime       : {employee_data.get('over_time', 'No')}
- Years at Company: {employee_data.get('years_at_company', 'Unknown')}
- Years Since Last Promotion: {employee_data.get('years_since_promotion', 'Unknown')}
- Business Travel: {employee_data.get('business_travel', 'Unknown')}

AI Risk Assessment:
- Attrition Risk Score: {prediction['risk_score']}/100
- Risk Label: {prediction['risk_label']}
- Key Risk Factors: {', '.join(prediction['risk_factors'])}

Provide a specific, actionable HR retention recommendation for this employee.
"""
    return _call_claude(prompt, system)


def generate_workforce_insights(stats: dict) -> str:
    """
    Generate executive-level workforce insights from aggregate
    department and attrition statistics.
    """
    system = (
        "You are a federal workforce analytics AI assistant. "
        "Generate concise executive-level insights from HR data. "
        "Focus on actionable findings in 4-5 sentences."
    )
    prompt = f"""
Analyze the following workforce statistics and provide executive insights:

Workforce Summary:
{json.dumps(stats, indent=2)}

Provide key workforce insights, identify the most critical attrition risks,
and recommend 2-3 strategic HR actions leadership should consider.
"""
    return _call_claude(prompt, system, max_tokens=500)


def natural_language_query(question: str, context: dict) -> str:
    """
    Answer a natural language question about the workforce dataset.
    Enables non-technical HR managers to query data conversationally.
    """
    system = (
        "You are an HR data analyst AI. Answer workforce questions "
        "clearly and concisely using the provided data context. "
        "Be specific with numbers and percentages. Keep answers to 3-4 sentences."
    )
    prompt = f"""
HR Manager Question: {question}

Available Workforce Data:
{json.dumps(context, indent=2)}

Answer the question using only the data provided above.
"""
    return _call_claude(prompt, system, max_tokens=400)


def generate_department_report(dept_name: str, dept_stats: dict) -> str:
    """Generate a natural language department health report."""
    system = (
        "You are a federal HR analytics AI. Write a brief department "
        "health summary in 3-4 sentences covering attrition risk, "
        "key concerns, and one recommendation."
    )
    prompt = f"""
Generate a workforce health report for the {dept_name} department:

Department Statistics:
{json.dumps(dept_stats, indent=2)}

Write a concise department health summary with one specific recommendation.
"""
    return _call_claude(prompt, system, max_tokens=300)
