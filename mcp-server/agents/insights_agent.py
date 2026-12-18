import os
from typing import List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


class RecommendationItem(BaseModel):
    title: str = Field(description="Action title in natural language, e.g., 'Rebalance Customer Acquisition Budget toward High-Converting Channels'")
    priority: str = Field(description="Impact priority tier: 'HIGH IMPACT', 'MEDIUM IMPACT', 'QUICK WIN', or 'STRATEGIC'")
    category: str = Field(description="Business domain, e.g., 'Revenue Optimization', 'Risk Mitigation', 'Operational Efficiency', 'Customer Retention', 'Data Integrity'")
    action: str = Field(description="Clear, actionable, operational next step written in natural language")
    impact: str = Field(description="Anticipated business outcome, ROI, or risk reduction")
    evidence: str = Field(description="Concrete statistical evidence directly citing columns, means, outliers, distributions, or numbers from the dataset")


class InsightReport(BaseModel):
    summary: str = Field(description="A concise executive summary of the dataset")
    key_findings: List[str] = Field(default_factory=list, description="3-5 concise bullet points highlighting key characteristics, volume, distributions, and notable attributes")
    anomalies: List[str] = Field(default_factory=list, description="2-4 concise bullet points detailing detected outliers, missing data, duplicate records, or extreme deviations")
    recommendations: List[RecommendationItem] = Field(default_factory=list, description="3-5 business-oriented, actionable recommendations prioritized by impact and supported with dataset evidence")
    trends: List[str] = Field(default_factory=list, description="2-4 concise observations on correlations, patterns, feature interactions, or data distributions")
    insights: Optional[List[str]] = Field(default_factory=list, description="General insights list for backwards compatibility")


def generate_insights(profile, results):
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in environment.")

    model = ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0.1,
        max_retries=1,
        request_timeout=12,
        google_api_key=api_key
    )

    structured_model = model.with_structured_output(InsightReport)

    prompt = f"""
You are the DataLyze AI insights agent. Analyze the dataset profile and statistical analysis results.

Dataset profile:
{profile}

Analysis results:
{results}

Generate an executive, high-impact analytical report grouped strictly into four sections:
1. summary: A concise executive summary of the dataset (1-2 sentences).
2. key_findings: 3 to 4 concise bullet points highlighting key dimensions, scale, primary continuous metrics, and core observations.
3. anomalies: 2 to 4 concise bullet points detailing detected outliers (IQR / Z-score counts), missing values, duplicate records, or extreme variance shifts. If none, state that clearly.
4. recommendations: 3 to 5 business-oriented, actionable recommendations prioritized by impact.
   Every recommendation MUST contain:
   - title: Clear, executive action title in natural language.
   - priority: 'HIGH IMPACT', 'MEDIUM IMPACT', 'QUICK WIN', or 'STRATEGIC'.
   - category: One of 'Revenue Optimization', 'Risk Mitigation', 'Operational Efficiency', 'Customer Retention', 'Resource Allocation', or 'Data Integrity'.
   - action: Prescriptive operational steps explaining what action to execute.
   - impact: Explicit business justification, projected ROI, or risk mitigation rationale.
   - evidence: Direct statistical proof from the dataset citing exact metrics, means, counts, percentages, correlations, or IQR fences.
5. trends: 2 to 4 concise observations on correlations, categorical segment distributions, trends, or feature relationships.

Rules:
- Recommendations MUST be business-oriented, actionable, written in natural language, prioritized by impact, and supported with dataset evidence.
- Base statements strictly on provided numbers and columns.
- Do not fabricate numbers or invent columns.
"""

    report = structured_model.invoke(prompt)
    if not getattr(report, "insights", None):
        rec_strings = [f"[{r.priority}] {r.title}: {r.action} (Evidence: {r.evidence})" if hasattr(r, "title") else str(r) for r in report.recommendations]
        report.insights = list(report.key_findings) + list(report.anomalies) + list(report.trends) + rec_strings
    return report
