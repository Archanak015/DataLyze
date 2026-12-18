import os
from typing import List, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


# ============================================================
# VISUALIZATION PLAN
# ============================================================

class VisualizationPlan(BaseModel):

    chart_type: str = Field(
        description=(
            "The most appropriate visualization type. "
            "Choose only from: scatter, bar, line, histogram."
        )
    )

    x_column: Optional[str] = Field(
        default=None,
        description=(
            "Column to use on the X axis. "
            "Use null when the chart does not require an X column."
        )
    )

    y_column: Optional[str] = Field(
        default=None,
        description=(
            "Column to use on the Y axis. "
            "Use null when the chart does not require a Y column."
        )
    )

    x_axis_label: Optional[str] = Field(
        default=None,
        description=(
            "Descriptive label for the X axis (e.g., column name or dimension category)."
        )
    )

    y_axis_label: Optional[str] = Field(
        default=None,
        description=(
            "Descriptive label for the Y axis (e.g., aggregated numeric metric or Frequency)."
        )
    )

    reason: str = Field(
        description=(
            "Concise explanation for why this visualization "
            "and these columns were selected."
        )
    )


# ============================================================
# COMPLETE ANALYSIS PLAN
# ============================================================

class AnalysisPlan(BaseModel):

    selected_tools: List[str] = Field(
        description=(
            "List of MCP tools that should be executed. "
            "Only use the available MCP tools."
        )
    )

    visualization: VisualizationPlan = Field(
        description=(
            "Dynamic visualization decision based on the "
            "dataset profile."
        )
    )

    reason: str = Field(
        description=(
            "Concise explanation of the overall analysis plan."
        )
    )


# ============================================================
# GEMINI MODEL
# ============================================================

def create_gemini_model():

    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if not api_key:

        raise RuntimeError(
            "GEMINI_API_KEY not found in environment."
        )

    return ChatGoogleGenerativeAI(
        model="gemini-3.8-flash",
        temperature=0,
        max_retries=1,
        request_timeout=10,
        google_api_key=api_key
    )


# ============================================================
# CREATE DYNAMIC ANALYSIS PLAN
# ============================================================

def create_analysis_plan(profile):

    model = create_gemini_model()

    structured_model = (
        model.with_structured_output(
            AnalysisPlan
        )
    )


    prompt = f"""
You are the DataLyze Agentic AI Analysis Planner.

Your job is to analyze the dataset profile and dynamically
decide what analysis should be performed.

You are NOT allowed to assume that every dataset should use
the same analysis or visualization.

Dataset profile:

{profile}


AVAILABLE MCP TOOLS:

1. statistical_analysis
   - Calculates descriptive statistics for numeric variables.

2. correlation_analysis
   - Calculates relationships between numeric variables.

3. anomaly_detection
   - Detects statistical outliers using the IQR method.

4. visualization_data
   - Prepares data for visualization.


AVAILABLE VISUALIZATION TYPES:

- scatter
- bar
- line
- histogram


VISUALIZATION DECISION RULES:

Use your understanding of the dataset profile to choose
the most meaningful visualization.

1. SCATTER
Use when the dataset contains two meaningful numeric
variables where their relationship is useful.

2. BAR
Use when a categorical variable can be compared against
a numeric variable, such as:

department vs salary
product vs sales
region vs revenue

3. LINE
Use when the dataset contains a meaningful date/time
variable and a numeric variable representing a value
that changes over time.

Examples:

date vs sales
month vs revenue
year vs profit

4. HISTOGRAM
Use when there is one important numeric variable and
its distribution is the primary visualization.

IMPORTANT:

Do NOT treat identifier columns as analytical variables.

Columns such as:

id
ID
record_id
user_id
student_id
employee_id
customer_id
transaction_id
index

should normally be considered identifiers rather than
meaningful analytical variables.

For example, if the dataset contains:

id
name
age
salary
department

do NOT select:

id vs age

Instead, select:

age vs salary

because id is an identifier.

Do not invent columns that are not present in the profile.

Do not invent dataset values.

The selected x_column and y_column MUST exist in the
dataset profile.

Choose only tools that are genuinely useful for this
dataset.

For example:

- If there are multiple meaningful numeric variables,
  correlation analysis may be useful.
- If the dataset contains numeric variables,
  statistical analysis may be useful.
- If numeric variables exist, anomaly detection may
  be useful.
- Visualization should be selected when a meaningful
  visualization can be created.

The final plan must be based on the actual dataset profile.


DATASET PROFILE:

Rows:
{profile.get("rows")}

Columns:
{profile.get("columns")}

Column names:
{profile.get("column_names")}

Numeric columns:
{profile.get("numeric_columns")}

Categorical columns:
{profile.get("categorical_columns")}

Missing values:
{profile.get("missing_values")}

Duplicate rows:
{profile.get("duplicate_rows")}


Return a structured analysis plan containing:

1. selected_tools
2. visualization.chart_type
3. visualization.x_column
4. visualization.y_column
5. visualization.x_axis_label
6. visualization.y_axis_label
7. visualization.reason
8. overall reason
"""


    plan = structured_model.invoke(
        prompt
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    allowed_tools = {

        "statistical_analysis",

        "correlation_analysis",

        "anomaly_detection",

        "visualization_data"
    }


    allowed_chart_types = {

        "scatter",

        "bar",

        "line",

        "histogram"
    }


    # Remove invalid tools returned by the model.

    plan.selected_tools = [

        tool

        for tool in plan.selected_tools

        if tool in allowed_tools
    ]


    # Validate chart type.

    if (
        plan.visualization.chart_type
        not in allowed_chart_types
    ):

        plan.visualization.chart_type = (
            "scatter"
        )


    # Validate selected columns against
    # the actual dataset profile.

    available_columns = set(
        profile.get(
            "column_names",
            []
        )
    )


    x_column = (
        plan.visualization.x_column
    )

    y_column = (
        plan.visualization.y_column
    )


    if (
        x_column is not None
        and x_column not in available_columns
    ):

        plan.visualization.x_column = None


    if (
        y_column is not None
        and y_column not in available_columns
    ):

        plan.visualization.y_column = None


    return plan