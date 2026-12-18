import os
import re
import json
import difflib
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = (
    "You are a data analysis assistant.\n"
    "Answer ONLY from the retrieved dataset.\n"
    "Never fabricate values.\n"
    "If information is unavailable, explicitly state that it is not present.\n"
    "Use backend-computed statistics rather than performing calculations yourself."
)

INTENTS = [
    "Record Lookup",
    "Aggregation",
    "Statistics",
    "Filtering",
    "Sorting",
    "Comparison",
    "Trend",
    "Visualization Request",
    "General Dataset Question"
]

# Generic nouns referring to rows/records rather than specific column names
ENTITY_STOP_NOUNS = {
    "record", "records", "row", "rows", "entry", "entries", "item", "items",
    "data", "dataset", "table", "file", "result", "results", "list", "all",
    "patient", "patients", "student", "students", "employee", "employees",
    "staff", "worker", "workers", "booking", "bookings", "order", "orders",
    "product", "products", "customer", "customers", "client", "clients",
    "user", "users", "guest", "guests", "transaction", "transactions",
    "shipment", "shipments", "account", "accounts", "loan", "loans",
    "room", "rooms", "vehicle", "vehicles", "car", "cars", "people", "person",
    "anyone", "someone", "those", "ones", "one", "value", "values"
}

QUERY_STOPWORDS = {
    "show", "me", "list", "find", "get", "give", "tell", "display", "fetch",
    "filter", "select", "search", "lookup", "where", "with", "whose", "that",
    "have", "has", "had", "are", "is", "was", "were", "be", "the", "a", "an",
    "all", "any", "of", "in", "on", "at", "for", "from", "to", "by", "as",
    "how", "many", "much", "count", "number", "what", "which", "who", "please",
    "can", "you", "top", "bottom", "first", "last", "sort", "sorted", "order",
    "ordered", "ascending", "descending", "asc", "desc"
} | ENTITY_STOP_NOUNS

# Domain-agnostic semantic hint groups that map natural verbs/adjectives
# to whichever column exists in the active dataset schema (never hardcoded).
SEMANTIC_HINTS = {
    "age": ["age", "aged", "yrs", "years_old", "birth_year", "dob"],
    "older": ["age", "experience", "tenure", "years", "semester"],
    "younger": ["age", "experience", "tenure", "years"],
    "earning": ["salary", "wage", "wages", "income", "pay", "compensation", "ctc", "stipend", "bonus", "earnings", "revenue"],
    "earns": ["salary", "wage", "wages", "income", "pay", "compensation", "ctc", "stipend", "earnings"],
    "earn": ["salary", "wage", "wages", "income", "pay", "compensation", "ctc", "stipend", "earnings"],
    "costing": ["cost", "price", "fee", "rental_fee", "bill_amount", "bill", "charge", "charges", "amount", "fare", "rent", "rate", "total", "deposit"],
    "cost": ["cost", "unit_cost", "price", "fee", "rental_fee", "bill_amount", "amount", "expense"],
    "expensive": ["price", "cost", "fee", "rental_fee", "bill_amount", "bill", "amount", "charge", "rate", "fare", "rent", "total", "salary"],
    "cheapest": ["price", "cost", "fee", "rental_fee", "bill_amount", "bill", "amount", "charge", "rate", "fare", "rent", "total"],
    "cheaper": ["price", "cost", "fee", "rental_fee", "bill_amount", "bill", "amount", "charge", "rate", "fare", "rent"],
    "priced": ["price", "cost", "fee", "rate", "amount"],
    "bill": ["bill_amount", "bill", "fee", "charge", "charges", "amount", "total", "invoice", "cost"],
    "billed": ["bill_amount", "bill", "fee", "charge", "amount", "total"],
    "paid": ["paid", "amount", "fee", "bill_amount", "price", "salary", "deposit"],
    "worth": ["value", "price", "amount", "balance", "cost", "revenue", "salary"],
    "stock": ["stock", "quantity", "qty", "units", "inventory", "available", "in_stock"],
    "inventory": ["stock", "quantity", "qty", "units", "inventory"],
    "sales": ["sales", "revenue", "amount", "total_sales", "total", "price", "profit"],
    "profit": ["profit", "net_profit", "margin", "revenue"],
    "score": ["score", "cgpa", "gpa", "marks", "grade", "rating", "points", "percentage"],
    "scored": ["marks", "score", "cgpa", "gpa", "points", "grade"],
    "marks": ["marks", "total_marks", "score", "grade", "cgpa", "gpa"],
    "attendance": ["attendance", "attendance_pct", "present_days"],
    "experience": ["experience", "exp", "years_of_experience", "tenure"],
    "mileage": ["mileage", "distance", "km", "odometer"],
    "deposit": ["deposit", "security_deposit", "advance"],
    "balance": ["balance", "account_balance", "remaining", "outstanding"],
    "loan": ["loan_amount", "loan", "principal", "emi", "amount"],
    "discount": ["discount", "discount_pct", "off"],
    "stay": ["stay", "duration", "length_of_stay", "nights", "days"],
    "high_value": ["fee", "rental_fee", "bill_amount", "salary", "price", "amount", "revenue", "sales", "balance", "total", "marks", "cgpa", "score", "cost"]
}

NUMERIC_VALUE_PATTERN = r'(?:[₹$€£¥]|rs\.?\s*|inr\s*|usd\s*)?[+-]?\d[\d,]*(?:\.\d+)?%?(?:[kKmMbB])?'


# ============================================================
# LLM HELPER
# ============================================================

def _call_gemini_llm(prompt: str, system_prompt: str = SYSTEM_PROMPT) -> Optional[str]:
    """Calls Gemini LLM to explain retrieved data."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None

    try:
        from google import genai
        client = genai.Client(api_key=api_key)

        candidate_models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"]
        for model_name in candidate_models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config={"system_instruction": system_prompt, "temperature": 0.2}
                )
                if response and response.text:
                    return response.text.strip()
            except Exception as model_err:
                err_str = str(model_err)
                if "503" in err_str or "404" in err_str or "demand" in err_str.lower():
                    continue
                break
    except Exception as e:
        print(f"[CopilotEngine] LLM invocation warning: {e}")

    return None


# ============================================================
# DYNAMIC SCHEMA INFERENCE & NUMERIC VALUE NORMALIZATION
# ============================================================

def clean_numeric_value(val: Any) -> Optional[float]:
    """
    Converts numeric and formatted numeric strings (currency symbols, commas, %, spaces)
    into float values while rejecting non-numeric identifiers/dates like 'PAT-1001' or '2024-01-05'.
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        if pd.isna(val):
            return None
        return float(val)

    s = str(val).strip()
    if not s:
        return None
    s_low = s.lower()
    if s_low in {"nan", "null", "none", "na", "n/a", "nil", "-", "--", "true", "false", "yes", "no"}:
        return None

    # Strip common currency prefixes/symbols, commas, percent, surrounding spaces
    cleaned = re.sub(r'^(?:rs\.?|inr|usd|eur|gbp)\s*', '', s, flags=re.IGNORECASE)
    cleaned = re.sub(r'[₹$€£¥,\s]', '', cleaned)
    if cleaned.endswith('%'):
        cleaned = cleaned[:-1]

    # Support accounting negatives e.g. (5500)
    if cleaned.startswith('(') and cleaned.endswith(')'):
        cleaned = '-' + cleaned[1:-1]

    if not re.match(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$', cleaned):
        return None

    try:
        return float(cleaned)
    except Exception:
        return None


def parse_query_number(token: str) -> Optional[float]:
    """
    Parses a numeric literal from a natural language query, handling currency symbols,
    commas, percentage signs, and optional k/m/b suffixes (e.g. '₹5,500', '$5500', '50k').
    """
    if not token:
        return None
    s = str(token).strip()
    multiplier = 1.0

    suffix_match = re.match(r'^(.+?)([kKmMbB])$', s)
    if suffix_match:
        s = suffix_match.group(1).strip()
        suf = suffix_match.group(2).lower()
        if suf == 'k':
            multiplier = 1_000.0
        elif suf == 'm':
            multiplier = 1_000_000.0
        elif suf == 'b':
            multiplier = 1_000_000_000.0

    val = clean_numeric_value(s)
    if val is None:
        return None
    return val * multiplier


def _normalize_col_text(name: str) -> str:
    """Normalizes camelCase, snake_case, and hyphenated names into lowercase space-separated tokens."""
    s = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', str(name))
    s = re.sub(r'[_\-/]+', ' ', s)
    return re.sub(r'\s+', ' ', s).strip().lower()


def _singularize(word: str) -> str:
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ses") or w.endswith("xes") or w.endswith("ches") or w.endswith("shes"):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss") and w not in {"status", "marks", "days", "hours", "years", "progress", "address"}:
        return w[:-1]
    return w


def infer_dataset_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Dynamically reads any dataframe and infers:
    - numeric_cols (including numeric-looking string/currency columns)
    - text_cols
    - date_cols
    - boolean_cols
    - id_cols
    - cleaned_numeric (Dict[col, pd.Series of float])
    - cleaned_dates (Dict[col, pd.Series of datetime])
    - cleaned_booleans (Dict[col, pd.Series of Optional[bool]])
    Works identically for CSV, Excel, JSON/MongoDB, and SQL tables.
    """
    schema: Dict[str, Any] = {
        "all_columns": list(df.columns),
        "numeric_cols": [],
        "text_cols": [],
        "date_cols": [],
        "boolean_cols": [],
        "id_cols": [],
        "cleaned_numeric": {},
        "cleaned_dates": {},
        "cleaned_booleans": {},
        "col_types": {}
    }

    if df is None or df.empty:
        return schema

    bool_true = {"true", "yes", "y", "1"}
    bool_false = {"false", "no", "n", "0"}

    for col in df.columns:
        col_norm = _normalize_col_text(col).replace(" ", "_")
        is_id = col_norm in {"id", "idx", "index", "sr_no", "s_no", "sno"} or bool(re.search(r'(?:^|_)id$', col_norm))
        if is_id:
            schema["id_cols"].append(col)

        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            schema["boolean_cols"].append(col)
            schema["cleaned_booleans"][col] = series.astype("boolean")
            schema["col_types"][col] = "boolean"
            continue

        if pd.api.types.is_datetime64_any_dtype(series):
            schema["date_cols"].append(col)
            schema["cleaned_dates"][col] = pd.to_datetime(series, errors="coerce")
            schema["col_types"][col] = "date"
            continue

        if pd.api.types.is_numeric_dtype(series):
            num_s = pd.to_numeric(series, errors="coerce")
            schema["numeric_cols"].append(col)
            schema["cleaned_numeric"][col] = num_s
            schema["col_types"][col] = "numeric"
            continue

        # Object / string / mixed column inspection
        non_null = series.dropna()
        non_null_str = non_null.astype(str).str.strip()
        non_empty = non_null_str[non_null_str != ""]

        if len(non_empty) == 0:
            schema["text_cols"].append(col)
            schema["col_types"][col] = "text"
            continue

        # 1. Check strict boolean strings (non-numeric strings like true/false/yes/no)
        low_vals = set(non_empty.str.lower().unique())
        if low_vals.issubset({"true", "false", "yes", "no", "y", "n"}):
            schema["boolean_cols"].append(col)
            schema["cleaned_booleans"][col] = series.map(
                lambda x: True if str(x).strip().lower() in bool_true else (False if str(x).strip().lower() in bool_false else None)
            )
            schema["col_types"][col] = "boolean"
            continue

        # 2. Check numeric-looking strings (e.g., "5500", "65.5", "₹5,500", "$5500", "85%")
        sample = non_empty.head(500)
        parsed_sample = sample.map(clean_numeric_value)
        valid_ratio = parsed_sample.notna().mean()

        if valid_ratio >= 0.6:
            cleaned_full = series.map(clean_numeric_value)
            schema["numeric_cols"].append(col)
            schema["cleaned_numeric"][col] = pd.to_numeric(cleaned_full, errors="coerce")
            schema["col_types"][col] = "numeric"
            continue

        # 3. Check date strings (must contain date separators or month names to avoid plain text)
        date_like_ratio = sample.str.contains(
            r'(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b)',
            case=False,
            regex=True
        ).mean()
        if date_like_ratio >= 0.6:
            try:
                dt_sample = pd.to_datetime(sample, errors="coerce", format="mixed")
                if dt_sample.notna().mean() >= 0.6:
                    schema["date_cols"].append(col)
                    schema["cleaned_dates"][col] = pd.to_datetime(series, errors="coerce", format="mixed")
                    schema["col_types"][col] = "date"
                    continue
            except Exception:
                pass

        schema["text_cols"].append(col)
        schema["col_types"][col] = "text"

    return schema


# ============================================================
# SCHEMA-INDEPENDENT COLUMN MATCHER
# ============================================================

def find_column(
    df: pd.DataFrame,
    term: str,
    schema: Optional[Dict[str, Any]] = None,
    prefer_type: Optional[str] = None
) -> Optional[str]:
    """
    Finds the best matching column in df for a given search term or phrase,
    using exact normalized match, word-boundary substring match, token overlap,
    and domain-agnostic semantic hints against the inferred schema.
    """
    if df is None or df.empty or not term or not term.strip():
        return None

    if schema is None:
        schema = infer_dataset_schema(df)

    cols = list(df.columns)
    if prefer_type == "numeric" and schema["numeric_cols"]:
        candidate_cols = schema["numeric_cols"]
    elif prefer_type == "text" and schema["text_cols"]:
        candidate_cols = schema["text_cols"]
    elif prefer_type == "date" and schema["date_cols"]:
        candidate_cols = schema["date_cols"]
    else:
        candidate_cols = cols

    term_norm = _normalize_col_text(term)
    term_compact = term_norm.replace(" ", "")
    term_tokens = [_singularize(t) for t in term_norm.split() if t and t not in QUERY_STOPWORDS]

    # 1. Exact match (case-insensitive) & normalized match on preferred columns first, then all columns
    for pool in ([candidate_cols, cols] if candidate_cols != cols else [cols]):
        for col in sorted(pool, key=lambda c: len(str(c)), reverse=True):
            c_norm = _normalize_col_text(col)
            if c_norm == term_norm or c_norm.replace(" ", "") == term_compact:
                return col

    # 2. Whole-word column name present inside the term phrase (longest column first)
    for pool in ([candidate_cols, cols] if candidate_cols != cols else [cols]):
        for col in sorted(pool, key=lambda c: len(_normalize_col_text(c)), reverse=True):
            c_norm = _normalize_col_text(col)
            if not c_norm:
                continue
            if re.search(r'\b' + re.escape(c_norm) + r'\b', term_norm):
                return col
            c_sing = " ".join(_singularize(w) for w in c_norm.split())
            term_sing = " ".join(_singularize(w) for w in term_norm.split())
            if c_sing and re.search(r'\b' + re.escape(c_sing) + r'\b', term_sing):
                return col

    # 3. Token overlap scoring
    best_col = None
    best_score = 0.0
    for col in candidate_cols:
        c_tokens = set(_singularize(w) for w in _normalize_col_text(col).split() if w)
        if not c_tokens:
            continue
        overlap = c_tokens.intersection(term_tokens)
        if overlap:
            score = len(overlap) / len(c_tokens) + (0.1 * len(overlap))
            if col not in schema["id_cols"]:
                score += 0.25
            if score > best_score:
                best_score = score
                best_col = col
    if best_col and best_score >= 0.5:
        return best_col

    # 4. Semantic hints mapped strictly onto columns present in candidate_cols
    raw_words = re.findall(r'[a-zA-Z_]+', term.lower())
    for w in reversed(raw_words):
        w_clean = w.strip("_")
        hint_targets = SEMANTIC_HINTS.get(w_clean) or SEMANTIC_HINTS.get(_singularize(w_clean))
        if hint_targets:
            for target_kw in hint_targets:
                target_norm = _normalize_col_text(target_kw)
                for col in candidate_cols:
                    c_norm = _normalize_col_text(col)
                    c_words = set(c_norm.split()) | {_singularize(x) for x in c_norm.split()}
                    if target_norm == c_norm or target_norm in c_words or target_norm.replace(" ", "") in c_norm.replace(" ", ""):
                        return col

    # 5. Close fuzzy match for single-word column typos
    if len(term_tokens) == 1 and len(term_tokens[0]) >= 3:
        t0 = term_tokens[0]
        norm_map = {_normalize_col_text(c).replace(" ", ""): c for c in candidate_cols}
        close = difflib.get_close_matches(t0, list(norm_map.keys()), n=1, cutoff=0.78)
        if close:
            return norm_map[close[0]]

    return None


def _get_default_numeric_column(schema: Dict[str, Any], question: str = "") -> Optional[str]:
    """Selects the most sensible non-ID numeric column when no explicit column was named."""
    num_cols = schema.get("numeric_cols", [])
    if not num_cols:
        return None
    non_id = [c for c in num_cols if c not in schema.get("id_cols", [])]
    pool = non_id if non_id else num_cols

    q_low = question.lower()
    if any(k in q_low for k in ["expensive", "cheap", "cost", "worth", "price", "fee", "bill", "earn", "salary", "sales"]):
        for kw in SEMANTIC_HINTS["high_value"]:
            for c in pool:
                if kw in _normalize_col_text(c).replace(" ", "_"):
                    return c

    return pool[-1] if (len(pool) > 1 and any(k in _normalize_col_text(pool[-1]) for k in ["fee", "price", "salary", "amount", "total", "sales"])) else pool[0]


def _choose_best_numeric_column_for_value(
    schema: Dict[str, Any],
    val: float,
    val2: Optional[float] = None,
    context_text: str = ""
) -> Optional[str]:
    """
    Schema-independent column disambiguation when a numeric threshold is given without
    an explicit column name (e.g. 'How many patients are above 60?' or 'above 5000').
    Scores non-ID numeric columns by semantic clues and whether the threshold lies
    within the column's actual observed [min, max] range.
    """
    num_cols = schema.get("numeric_cols", [])
    if not num_cols:
        return None
    non_id = [c for c in num_cols if c not in schema.get("id_cols", [])]
    pool = non_id if non_id else num_cols

    ctx_low = context_text.lower()
    target_val = (val + val2) / 2.0 if val2 is not None else val

    best_col = None
    best_score = -1e18

    for idx, col in enumerate(pool):
        c_norm = _normalize_col_text(col)
        series = schema["cleaned_numeric"][col].dropna()
        if series.empty:
            continue

        c_min = float(series.min())
        c_max = float(series.max())
        score = 0.0

        # 1. Range containment: strong preference if target_val splits the actual distribution
        if c_min <= target_val <= c_max:
            score += 100.0
        elif c_min < target_val <= c_max * 1.5 or c_min * 0.5 <= target_val < c_min:
            score += 20.0
        else:
            scale = max(abs(c_max), abs(target_val), 1.0)
            dist = min(abs(target_val - c_min), abs(target_val - c_max))
            score -= (dist / scale) * 50.0

        # 2. Natural language entity hints (e.g. "patients/students/employees above 60" -> age)
        if any(ent in ctx_low for ent in ["patient", "student", "employee", "person", "people", "customer", "user", "driver", "guest"]):
            if "age" in c_norm.split() and 0 < target_val <= 120:
                score += 60.0

        # 3. Monetary currency hint if symbol was present in query
        if re.search(r'[₹$€£¥]|\brs\.?\b|\binr\b|\busd\b', ctx_low):
            if any(k in c_norm for k in ["fee", "price", "cost", "salary", "amount", "bill", "revenue", "sales", "deposit", "balance"]):
                score += 60.0

        score -= idx * 0.01

        if score > best_score:
            best_score = score
            best_col = col

    return best_col or _get_default_numeric_column(schema, context_text)


# ============================================================
# STRUCTURED NATURAL LANGUAGE QUERY PARSER
# ============================================================

NUMERIC_OP_SPECS = [
    (">=", [
        r'is\s+greater\s+than\s+or\s+equal\s+to', r'greater\s+than\s+or\s+equal\s+to',
        r'more\s+than\s+or\s+equal\s+to', r'higher\s+than\s+or\s+equal\s+to',
        r'at\s+least', r'not\s+less\s+than', r'no\s+less\s+than', r'minimum\s+of', r'>='
    ]),
    ("<=", [
        r'is\s+less\s+than\s+or\s+equal\s+to', r'less\s+than\s+or\s+equal\s+to',
        r'fewer\s+than\s+or\s+equal\s+to', r'lower\s+than\s+or\s+equal\s+to',
        r'at\s+most', r'not\s+more\s+than', r'no\s+more\s+than', r'maximum\s+of', r'up\s+to', r'<='
    ]),
    ("!=", [
        r'is\s+not\s+equal\s+to', r'not\s+equal\s+to', r'not\s+equals', r'does\s+not\s+equal',
        r'!=', r'<>'
    ]),
    (">", [
        r'is\s+greater\s+than', r'greater\s+than', r'is\s+more\s+than', r'more\s+than',
        r'higher\s+than', r'larger\s+than', r'bigger\s+than', r'older\s+than',
        r'exceeding', r'exceeds', r'above', r'over', r'beyond', r'>'
    ]),
    ("<", [
        r'is\s+less\s+than', r'less\s+than', r'fewer\s+than', r'lower\s+than',
        r'smaller\s+than', r'younger\s+than', r'cheaper\s+than', r'below', r'under', r'<'
    ]),
    ("=", [
        r'is\s+equal\s+to', r'equal\s+to', r'equals', r'==', r'='
    ])
]

TEXT_NOT_EQ_PAT = r'(?:is\s+not\s+equal\s+to|not\s+equal\s+to|is\s+not|isn\'t|!=|<>)'
TEXT_EQ_PAT = r'(?:is\s+equal\s+to|equal\s+to|equals|==|=|\bis\b)'
TEXT_CONTAINS_PAT = r'(?:\bcontains\b|\bincludes\b|\blike\b)'


def _strip_leading_commands(text: str) -> str:
    """Strips conversational command prefixes without losing condition content."""
    s = text.strip().rstrip("?.!")
    prefixes = [
        r'^(?:please\s+)?(?:can\s+you\s+)?(?:show|list|find|get|display|fetch|give\s+me|tell\s+me|filter|select)\s+(?:all\s+)?(?:the\s+)?',
        r'^(?:how\s+many|count\s+of|count|number\s+of|total\s+number\s+of)\s+',
    ]
    for pat in prefixes:
        s = re.sub(pat, '', s, flags=re.IGNORECASE).strip()
    return s


def _mask_between_clauses(text: str) -> str:
    """Replaces 'and' inside 'between X and Y' so logical condition splitting won't split ranges."""
    pat = re.compile(
        rf'\b(between\s+{NUMERIC_VALUE_PATTERN}\s+)and(\s+{NUMERIC_VALUE_PATTERN})',
        flags=re.IGNORECASE
    )
    return pat.sub(r'\1__BETWEEN_AND__\2', text)


def _split_logical_clauses(text: str) -> Tuple[List[str], str]:
    """
    Splits compound conditions on AND / OR connectors while preserving 'between X and Y'.
    Returns (clauses_list, logic_operator).
    """
    masked = _mask_between_clauses(text)

    has_or = bool(re.search(r'\s+\bor\b\s+|\|\|', masked, flags=re.IGNORECASE))
    has_and = bool(re.search(r'\s+\band\b\s+|&&', masked, flags=re.IGNORECASE))

    if has_or and not has_and:
        parts = re.split(r'\s+\bor\b\s+|\|\|', masked, flags=re.IGNORECASE)
        logic = "OR"
    elif has_and:
        parts = re.split(r'\s+\band\b\s+|&&', masked, flags=re.IGNORECASE)
        logic = "AND"
    else:
        parts = [masked]
        logic = "AND"

    final_parts = []
    for p in parts:
        sub = [x.strip() for x in p.split(",") if x.strip()]
        if len(sub) > 1 and sum(1 for x in sub if re.search(r'(?:>=|<=|!=|<>|=|>|<|\b(?:above|below|greater|less|more|at least|at most|equal|between|is)\b)', x, re.I)) >= 2:
            final_parts.extend(sub)
        else:
            final_parts.append(p.strip())

    return [p.replace("__BETWEEN_AND__", "and").strip() for p in final_parts if p.strip()], logic


def _parse_single_clause(clause: str, df: pd.DataFrame, schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Attempts to parse a single condition clause into a structured filter:
    {"column": col, "op": op, "value": val, "value2": val2, "raw": clause, "invalid_col": Optional[str]}
    """
    c = clause.strip().rstrip("?.!")
    c = re.split(r'\b(?:sort(?:ed)?\s+by|order(?:ed)?\s+by)\b', c, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    if not c:
        return None

    # 1. Check BETWEEN / RANGE condition
    between_pat = re.compile(
        rf'^(.*?)\b(?:is\s+)?(?:between|from)\s+({NUMERIC_VALUE_PATTERN})\s+(?:and|to|-)\s+({NUMERIC_VALUE_PATTERN})\s*$',
        flags=re.IGNORECASE
    )
    bm = between_pat.search(c)
    if bm:
        lhs = bm.group(1).strip()
        v1 = parse_query_number(bm.group(2))
        v2 = parse_query_number(bm.group(3))
        if v1 is not None and v2 is not None:
            col = find_column(df, lhs, schema=schema, prefer_type="numeric") if lhs else _choose_best_numeric_column_for_value(schema, min(v1, v2), max(v1, v2), c)
            if not col:
                return {"column": None, "op": "between", "value": min(v1, v2), "value2": max(v1, v2), "raw": c, "invalid_col": lhs or "numeric column"}
            return {"column": col, "op": "between", "value": min(v1, v2), "value2": max(v1, v2), "raw": c}

    # 2. Check Numeric Comparison Operators
    for op, aliases in NUMERIC_OP_SPECS:
        alias_group = "|".join(aliases)
        num_pat = re.compile(
            rf'^(.*?)(?:\b|\s|^)(?:{alias_group})\s*({NUMERIC_VALUE_PATTERN})\s*$',
            flags=re.IGNORECASE
        )
        if op in {">=", "<=", "!=", ">", "<", "="} and any(sym in c for sym in [">=", "<=", "!=", "<>", ">", "<", "="]):
            sym_aliases = [re.escape(a) for a in aliases if not a[0].isalpha()]
            m_sym = re.search(
                rf'^(.*?)({"|".join(sym_aliases)})\s*({NUMERIC_VALUE_PATTERN})\s*$',
                c,
                flags=re.IGNORECASE
            ) if sym_aliases else None
            m = m_sym or num_pat.search(c)
        else:
            m = num_pat.search(c)

        if m:
            lhs = m.group(1).strip()
            num_str = m.group(m.lastindex)
            val = parse_query_number(num_str)
            if val is None:
                continue

            lhs_clean = re.sub(
                r'^(?:where|with|whose|having|for|in|of|the|all|records|rows|students|patients|employees|products|bookings|orders|items|entries)\s+',
                '',
                lhs,
                flags=re.IGNORECASE
            ).strip()
            lhs_clean = re.sub(
                r'^(?:where|with|whose|having|that\s+are|are|is|have|has)\s+',
                '',
                lhs_clean,
                flags=re.IGNORECASE
            ).strip()

            col = find_column(df, lhs_clean or lhs, schema=schema, prefer_type="numeric")
            if not col:
                rem_tokens = [t for t in _normalize_col_text(lhs_clean).split() if t not in QUERY_STOPWORDS]
                if not rem_tokens:
                    col = _choose_best_numeric_column_for_value(schema, val, None, c)
                else:
                    return {"column": None, "op": op, "value": val, "value2": None, "raw": c, "invalid_col": lhs_clean}

            return {"column": col, "op": op, "value": val, "value2": None, "raw": c}

    # 3. Check Explicit "col is not val" / "col != val" / "col is val" / "col = val" / "col contains val"
    for op, pat_str in [("!=", TEXT_NOT_EQ_PAT), ("contains", TEXT_CONTAINS_PAT), ("=", TEXT_EQ_PAT)]:
        tm = re.search(rf'^(.*?)\s*{pat_str}\s*["\']?([^"\']+)["\']?\s*$', c, flags=re.IGNORECASE)
        if tm:
            lhs = tm.group(1).strip()
            rhs = tm.group(2).strip()

            lhs_clean = re.sub(
                r'^(?:where|with|whose|having|for|all|records|rows|what|which)\s+',
                '',
                lhs,
                flags=re.IGNORECASE
            ).strip()

            if not lhs_clean or lhs_clean.lower() in {"what", "which", "who", "how", "there"}:
                continue
            if re.match(r'^(?:the\s+)?(?:highest|lowest|average|mean|median|total|sum|min|max|minimum|maximum)\b', rhs, re.I):
                continue

            col = find_column(df, lhs_clean, schema=schema)
            if col:
                if schema["col_types"].get(col) == "numeric":
                    num_val = parse_query_number(rhs)
                    if num_val is not None:
                        return {"column": col, "op": op, "value": num_val, "value2": None, "raw": c}
                if schema["col_types"].get(col) == "boolean":
                    r_low = rhs.lower()
                    if r_low in {"true", "yes", "y", "1"}:
                        return {"column": col, "op": op, "value": True, "value2": None, "raw": c}
                    if r_low in {"false", "no", "n", "0"}:
                        return {"column": col, "op": op, "value": False, "value2": None, "raw": c}
                return {"column": col, "op": op, "value": rhs, "value2": None, "raw": c}

    # 4. Date comparison clauses: "<date_col> after/before/on YYYY-MM-DD"
    date_m = re.search(
        r'^(.*?)\b(after|before|since|from|on|during)\s+([0-9]{4}[-/][0-9]{1,2}(?:[-/][0-9]{1,2})?|[0-9]{1,2}[-/][0-9]{1,2}[-/][0-9]{2,4})\s*$',
        c,
        flags=re.IGNORECASE
    )
    if date_m:
        lhs = date_m.group(1).strip()
        prep = date_m.group(2).lower()
        d_str = date_m.group(3)
        col = find_column(df, lhs, schema=schema, prefer_type="date") if lhs else (schema["date_cols"][0] if schema["date_cols"] else None)
        if col:
            op = ">" if prep in {"after"} else (">=" if prep in {"since", "from"} else ("<" if prep == "before" else "="))
            return {"column": col, "op": op, "value": d_str, "value2": None, "raw": c}

    return None


def _extract_implicit_value_filters(question: str, df: pd.DataFrame, schema: Dict[str, Any], already_filtered_cols: set) -> List[Dict[str, Any]]:
    """
    Detects implicit categorical or boolean filters in natural queries such as:
    - "Count completed bookings" -> status = 'Completed'
    - "Average fee for Cardiology" -> department = 'Cardiology'
    - "Show all Neurology patients" -> department = 'Neurology'
    - "Total sales in North" -> region = 'North'
    """
    q_low = question.lower()
    implicit_filters: List[Dict[str, Any]] = []

    candidate_cols = [c for c in (schema["text_cols"] + schema["boolean_cols"]) if c not in already_filtered_cols and c not in schema["id_cols"]]
    for col in candidate_cols:
        unique_vals = df[col].dropna().unique()
        is_high_card = len(unique_vals) > max(30, len(df) * 0.7)

        sorted_vals = sorted([str(u).strip() for u in unique_vals if str(u).strip()], key=len, reverse=True)
        for val_str in sorted_vals:
            v_low = val_str.lower()
            if len(v_low) < 3 or v_low in QUERY_STOPWORDS or v_low in {"nan", "none", "null"}:
                continue
            if is_high_card and " " not in v_low:
                continue
            if re.search(r'\b' + re.escape(v_low) + r'\b', q_low):
                implicit_filters.append({
                    "column": col,
                    "op": "=",
                    "value": val_str,
                    "value2": None,
                    "raw": f"{col} = '{val_str}'",
                    "implicit": True
                })
                break

    return implicit_filters


def parse_nl_query(question: str, df: pd.DataFrame, schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Parses a natural language question into a complete structured query plan:
    filters, logical operator (AND/OR), sort specification, limit, aggregation, and unmatched columns.
    """
    q = question.strip()
    q_low = q.lower()

    plan: Dict[str, Any] = {
        "filters": [],
        "logic": "AND",
        "sort": None,
        "limit": None,
        "aggregation": None,
        "agg_column": None,
        "is_count_only": False,
        "unmatched_conditions": [],
        "has_explicit_filter": False
    }

    # --- 1. Detect LIMIT & SORTING ---
    top_m = re.search(r'\b(?:top|first)\s+(\d+)\b', q_low)
    bottom_m = re.search(r'\b(?:bottom|last)\s+(\d+)\b', q_low)
    if top_m:
        plan["limit"] = int(top_m.group(1))
    elif bottom_m:
        plan["limit"] = int(bottom_m.group(1))

    sort_explicit_m = re.search(
        r'\b(?:sort(?:ed)?|order(?:ed)?)\s+by\s+([a-zA-Z0-9_\s]+?)(?:\s+(ascending|descending|asc|desc))?(?:\s*$|\s+(?:limit|top)\b)',
        q_low
    )
    if sort_explicit_m:
        col_phrase = sort_explicit_m.group(1).strip()
        dir_str = (sort_explicit_m.group(2) or "").lower()
        sort_col = find_column(df, col_phrase, schema=schema)
        if sort_col:
            ascending = dir_str in {"asc", "ascending"} if dir_str else False
            if not dir_str and any(w in q_low for w in ["lowest", "smallest", "cheapest", "min to max", "low to high"]):
                ascending = True
            plan["sort"] = {"column": sort_col, "ascending": ascending}
    elif top_m or bottom_m or re.search(r'\b(?:sort|sorted|order|ordered)\b', q_low):
        ascending = bool(bottom_m) or any(w in q_low for w in ["lowest", "cheapest", "smallest", "ascending", "asc", "least"])
        if top_m and not any(w in q_low for w in ["lowest", "cheapest", "smallest", "ascending", "asc"]):
            ascending = False
        sort_col = find_column(df, q_low, schema=schema, prefer_type="numeric") or _get_default_numeric_column(schema, q_low)
        if sort_col:
            plan["sort"] = {"column": sort_col, "ascending": ascending}

    # --- 2. Detect AGGREGATION ---
    is_sorting_request = plan["sort"] is not None

    has_count_phrase = bool(re.search(r'\b(?:how many|count\s+of|count|number\s+of|total\s+number\s+of)\b', q_low))
    if has_count_phrase:
        plan["aggregation"] = "count"
        plan["is_count_only"] = True
    elif not is_sorting_request:
        if re.search(r'\b(?:average|mean|avg)\b', q_low):
            plan["aggregation"] = "average"
        elif re.search(r'\b(?:sum|total)\b', q_low) and not re.search(r'\btotal\s+(?:rows|records|columns)\b', q_low):
            plan["aggregation"] = "sum"
        elif re.search(r'\b(?:median)\b', q_low):
            plan["aggregation"] = "median"
        elif re.search(r'\b(?:highest|max|maximum|largest|most\s+expensive)\b', q_low):
            plan["aggregation"] = "max"
        elif re.search(r'\b(?:lowest|min|minimum|smallest|cheapest)\b', q_low):
            plan["aggregation"] = "min"

    if plan["aggregation"] and plan["aggregation"] != "count":
        metric_phrase = re.sub(
            r'\b(?:what\s+is\s+the|calculate|find|get|show|the|average|mean|avg|sum|total|median|highest|max|maximum|lowest|min|minimum|largest|smallest|of)\b',
            ' ',
            q_low
        )
        metric_head = re.split(r'\b(?:where|with|whose|for|in|when|if)\b', metric_phrase, maxsplit=1)[0].strip()
        agg_col = find_column(df, metric_head or q_low, schema=schema, prefer_type="numeric")
        if not agg_col:
            agg_col = _get_default_numeric_column(schema, q_low)
        plan["agg_column"] = agg_col

    # --- 3. Parse EXPLICIT FILTERS ---
    clause_body = _strip_leading_commands(q)
    clause_body = re.split(r'\b(?:sort(?:ed)?\s+by|order(?:ed)?\s+by)\b', clause_body, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    clause_body = re.sub(r'(?:\s+(?:and|or)|,|&&|\|\|)\s*$', '', clause_body, flags=re.IGNORECASE).strip()
    where_split = re.split(r'\b(?:where|whose)\b', clause_body, maxsplit=1, flags=re.IGNORECASE)
    if len(where_split) == 2:
        clause_body = where_split[1].strip()

    clauses, logic = _split_logical_clauses(clause_body)
    plan["logic"] = logic

    for cl in clauses:
        parsed = _parse_single_clause(cl, df, schema)
        if parsed:
            if parsed.get("invalid_col"):
                plan["unmatched_conditions"].append(parsed)
            else:
                plan["filters"].append(parsed)
                plan["has_explicit_filter"] = True

    # --- 4. Parse IMPLICIT VALUE FILTERS ---
    is_compare = bool(re.search(r'\b(?:compare|vs|versus|difference\s+between)\b', q_low))
    if not is_compare:
        existing_cols = {f["column"] for f in plan["filters"] if f.get("column")}
        implicit = _extract_implicit_value_filters(q, df, schema, existing_cols)
        plan["filters"].extend(implicit)

    return plan


# ============================================================
# STRUCTURED FILTER, SORT & AGGREGATION EXECUTION
# ============================================================

def _evaluate_clause_mask(df: pd.DataFrame, clause: Dict[str, Any], schema: Dict[str, Any]) -> Tuple[pd.Series, str]:
    """
    Evaluates a single structured filter clause against df using cleaned schema types.
    Returns (boolean_mask_series, explanation_if_zero_matches).
    """
    col = clause["column"]
    op = clause["op"]
    val = clause["value"]
    val2 = clause.get("value2")
    col_type = schema["col_types"].get(col, "text")

    if col_type == "numeric":
        series = schema["cleaned_numeric"][col]
        if op == "between":
            mask = (series >= val) & (series <= val2)
        elif op == ">":
            mask = series > val
        elif op == ">=":
            mask = series >= val
        elif op == "<":
            mask = series < val
        elif op == "<=":
            mask = series <= val
        elif op == "=":
            mask = series == val
        elif op == "!=":
            mask = series.notna() & (series != val)
        else:
            mask = pd.Series(False, index=df.index)

        mask = mask.fillna(False)
        reason = ""
        if mask.sum() == 0:
            valid = series.dropna()
            if valid.empty:
                reason = f"Column '{col}' contains no valid numeric values."
            else:
                if op == "between" and val2 is not None:
                    desc_op = f"between {val:g} and {val2:g}"
                    val_str = ""
                else:
                    op_words = {
                        ">": "greater than", ">=": "at least", "<": "less than",
                        "<=": "at most", "=": "equal to", "!=": "not equal to",
                    }
                    desc_op = op_words.get(op, op)
                    val_str = f"{val:g}"
                reason = (
                    f"0 records have `{col}` {desc_op}{' ' + val_str if val_str else ''} "
                    f"(observed `{col}` ranges from `{valid.min():,.2f}` to `{valid.max():,.2f}`)."
                )
        return mask, reason

    elif col_type == "boolean":
        series = schema["cleaned_booleans"][col]
        b_val = val if isinstance(val, bool) else str(val).strip().lower() in {"true", "yes", "y", "1"}
        if op == "!=":
            mask = series.notna() & (series != b_val)
        else:
            mask = series == b_val
        mask = mask.fillna(False)
        reason = f"0 records match `{col} {op} {b_val}`." if mask.sum() == 0 else ""
        return mask, reason

    elif col_type == "date":
        dt_series = schema["cleaned_dates"][col]
        target_dt = pd.to_datetime(val, errors="coerce")
        if pd.isna(target_dt):
            s_col = df[col].astype(str).str.strip().str.lower()
            mask = s_col.str.contains(re.escape(str(val).strip().lower()), na=False)
        else:
            if op == ">":
                mask = dt_series > target_dt
            elif op == ">=":
                mask = dt_series >= target_dt
            elif op == "<":
                mask = dt_series < target_dt
            elif op == "<=":
                mask = dt_series <= target_dt
            elif op == "!=":
                mask = dt_series.notna() & (dt_series != target_dt)
            else:
                mask = dt_series.dt.date == target_dt.date() if op == "=" else (dt_series == target_dt)
        mask = mask.fillna(False)
        reason = f"0 records match date condition `{col} {op} {val}`." if mask.sum() == 0 else ""
        return mask, reason

    else:
        s_col = df[col].fillna("").astype(str).str.strip().str.lower()
        v_low = str(val).strip().lower()
        if op == "!=":
            mask = (s_col != "") & (s_col != v_low)
        elif op == "contains":
            mask = s_col.str.contains(re.escape(v_low), na=False)
        else:
            mask = s_col == v_low
            if mask.sum() == 0 and len(v_low) >= 3:
                partial_mask = s_col.str.contains(r'\b' + re.escape(v_low) + r'\b', na=False, regex=True)
                if partial_mask.sum() > 0:
                    mask = partial_mask

        reason = ""
        if mask.sum() == 0:
            sample_vals = [str(x) for x in df[col].dropna().unique()[:5]]
            reason = (
                f"0 records have `{col}` {op} '{val}' "
                f"(available values include: {', '.join(repr(x) for x in sample_vals)})."
            )
        return mask, reason


def _format_condition_summary(clause: Dict[str, Any]) -> str:
    col = clause["column"]
    op = clause["op"]
    val = clause["value"]
    val2 = clause.get("value2")
    if op == "between":
        return f"`{col}` between `{val:g}` and `{val2:g}`"
    if isinstance(val, float) and val.is_integer():
        return f"`{col} {op} {int(val):,}`"
    return f"`{col} {op} {val}`"


def _format_markdown_table(records: List[Dict[str, Any]], max_rows: int = 20) -> str:
    """Formats a list of record dicts into a crisp GitHub-flavored Markdown table."""
    if not records:
        return ""
    subset = records[:max_rows]
    cols = list(subset[0].keys())
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for r in subset:
        row_cells = []
        for c in cols:
            v = r.get(c, "")
            if pd.isna(v) if not isinstance(v, (list, dict)) else False:
                v_str = "-"
            else:
                v_str = str(v).replace("|", "\\|").replace("\n", " ")
            row_cells.append(v_str)
        lines.append("| " + " | ".join(row_cells) + " |")
    if len(records) > max_rows:
        lines.append(f"\n*Showing top {max_rows} of {len(records)} matching records.*")
    return "\n".join(lines)


def execute_structured_plan(
    df: pd.DataFrame,
    schema: Dict[str, Any],
    plan: Dict[str, Any],
    question: str
) -> Tuple[str, str]:
    """
    Executes parsed filtering, logical AND/OR combination, sorting, limit, and aggregation.
    Returns (formatted_answer, confidence_badge).
    """
    if plan["unmatched_conditions"]:
        bad = plan["unmatched_conditions"][0]
        avail_cols = ", ".join(f"`{c}`" for c in schema["all_columns"])
        msg = (
            f"Could not find a column matching **'{bad['invalid_col']}'** in the active dataset.\n\n"
            f"Available columns: {avail_cols}."
        )
        return msg, "High (Exact Match)"

    filtered_df = df.copy()
    filters = plan["filters"]
    logic = plan["logic"]

    clause_diagnostics = []
    if filters:
        masks = []
        for cl in filters:
            m, zero_reason = _evaluate_clause_mask(df, cl, schema)
            masks.append(m)
            clause_diagnostics.append((cl, int(m.sum()), zero_reason))

        if logic == "OR":
            combined_mask = masks[0]
            for m in masks[1:]:
                combined_mask = combined_mask | m
        else:
            combined_mask = masks[0]
            for m in masks[1:]:
                combined_mask = combined_mask & m

        filtered_df = df[combined_mask].copy()

        if filtered_df.empty:
            op_verbal = {
                ">": "greater than", ">=": "at least", "<": "less than",
                "<=": "at most", "=": "equal to", "!=": "not equal to"
            }
            if len(filters) == 1:
                cl = filters[0]
                col = cl["column"]
                op = cl["op"]
                val = cl["value"]
                val_disp = int(val) if isinstance(val, float) and val.is_integer() else val
                if op == "between":
                    headline = f"No records have **{col}** between **{cl['value']:g}** and **{cl['value2']:g}**."
                else:
                    headline = f"No records have **{col}** {op_verbal.get(op, op)} **{val_disp}**."
                detail = clause_diagnostics[0][2]
                return f"{headline}\n\n{detail}", "High (Exact Match)"
            else:
                cond_desc = f" {logic} ".join(_format_condition_summary(cl) for cl in filters)
                lines = [f"No records satisfy all combined condition(s): {cond_desc}.\n", "**Condition Breakdown:**"]
                for cl, cnt, z_reason in clause_diagnostics:
                    if cnt == 0 and z_reason:
                        lines.append(f"- {z_reason}")
                    else:
                        lines.append(f"- {_format_condition_summary(cl)}: matched **{cnt}** out of {len(df)} records")
                if logic == "AND" and all(cnt > 0 for _, cnt, _ in clause_diagnostics):
                    lines.append("\nEach condition matches records individually, but no single record satisfies all conditions simultaneously.")
                return "\n".join(lines), "High (Exact Match)"

    sort_spec = plan.get("sort")
    if sort_spec and sort_spec.get("column"):
        s_col = sort_spec["column"]
        asc = sort_spec["ascending"]
        col_type = schema["col_types"].get(s_col, "text")
        if col_type == "numeric":
            sort_key = schema["cleaned_numeric"][s_col].loc[filtered_df.index]
            filtered_df = filtered_df.assign(__sort_key=sort_key).sort_values(
                by="__sort_key", ascending=asc, na_position="last"
            ).drop(columns=["__sort_key"])
        elif col_type == "date":
            sort_key = schema["cleaned_dates"][s_col].loc[filtered_df.index]
            filtered_df = filtered_df.assign(__sort_key=sort_key).sort_values(
                by="__sort_key", ascending=asc, na_position="last"
            ).drop(columns=["__sort_key"])
        else:
            sort_key = filtered_df[s_col].fillna("").astype(str).str.lower()
            filtered_df = filtered_df.assign(__sort_key=sort_key).sort_values(
                by="__sort_key", ascending=asc, na_position="last"
            ).drop(columns=["__sort_key"])

    agg = plan.get("aggregation")
    if agg:
        cond_label = f" (where {f' {logic} '.join(_format_condition_summary(c) for c in filters)})" if filters else ""

        if agg == "count":
            count = len(filtered_df)
            total = len(df)
            pct = (count / total * 100) if total > 0 else 0.0
            cond_expr = f" {logic} ".join(f"{c['column']} {c['op']} {c['value']}" for c in filters) if filters else "All Records"
            summary_line = f"**COUNT({cond_expr}) = {count:,}** record(s) out of {total:,} ({pct:.1f}%)."
            if count > 0 and filters:
                preview = filtered_df.head(10).to_dict(orient="records")
                table_md = _format_markdown_table(preview, max_rows=10)
                return f"{summary_line}\n\n{table_md}", "Medium (Aggregated Result)"
            return summary_line, "Medium (Aggregated Result)"

        agg_col = plan.get("agg_column") or _get_default_numeric_column(schema, question)
        if not agg_col or agg_col not in schema["cleaned_numeric"]:
            return "No numeric column found in the active dataset to perform that aggregation.", "Medium (Aggregated Result)"

        num_series = schema["cleaned_numeric"][agg_col].loc[filtered_df.index].dropna()
        if num_series.empty:
            return f"Column `{agg_col}` contains no valid numeric values{cond_label}.", "Medium (Aggregated Result)"

        if agg == "average":
            val = float(num_series.mean())
            return f"**Average {agg_col}{cond_label} = {val:,.2f}** *(across {len(num_series):,} records)*", "Medium (Aggregated Result)"
        elif agg == "sum":
            val = float(num_series.sum())
            return f"**Total {agg_col}{cond_label} = {val:,.2f}** *(across {len(num_series):,} records)*", "Medium (Aggregated Result)"
        elif agg == "median":
            val = float(num_series.median())
            return f"**Median {agg_col}{cond_label} = {val:,.2f}** *(across {len(num_series):,} records)*", "Medium (Aggregated Result)"
        elif agg == "max":
            max_idx = num_series.idxmax()
            max_val = float(num_series.loc[max_idx])
            rec = filtered_df.loc[max_idx].to_dict()
            details = ", ".join(f"**{k}**: `{v}`" for k, v in list(rec.items())[:6])
            return f"**Highest {agg_col}{cond_label} = {max_val:,.2f}**\n\n*Record Details:* {details}", "Medium (Aggregated Result)"
        elif agg == "min":
            min_idx = num_series.idxmin()
            min_val = float(num_series.loc[min_idx])
            rec = filtered_df.loc[min_idx].to_dict()
            details = ", ".join(f"**{k}**: `{v}`" for k, v in list(rec.items())[:6])
            return f"**Lowest {agg_col}{cond_label} = {min_val:,.2f}**\n\n*Record Details:* {details}", "Medium (Aggregated Result)"

    limit = plan.get("limit")
    display_df = filtered_df.head(limit) if limit else filtered_df
    records = display_df.to_dict(orient="records")

    header_parts = []
    if limit and sort_spec:
        dir_word = "ascending" if sort_spec["ascending"] else "descending"
        header_parts.append(f"Top **{len(records)}** records sorted by `{sort_spec['column']}` ({dir_word})")
    elif sort_spec:
        dir_word = "ascending" if sort_spec["ascending"] else "descending"
        header_parts.append(f"Sorted **{len(filtered_df):,}** records by `{sort_spec['column']}` ({dir_word})")
    else:
        header_parts.append(f"Found **{len(filtered_df):,}** matching record(s)")

    if filters:
        cond_desc = f" {logic} ".join(_format_condition_summary(c) for c in filters)
        header_parts.append(f"where {cond_desc}")

    header = " ".join(header_parts) + ":"
    table_md = _format_markdown_table(records, max_rows=limit or 20)
    confidence = "High (Exact Match)" if filters and not sort_spec else "Medium (Aggregated Result)"
    return f"{header}\n\n{table_md}", confidence


# ============================================================
# FOLLOW-UP, INTENT, ENTITY SEARCH & ANALYTICAL HELPERS
# ============================================================

def resolve_followup_context(question: str, history: Optional[List[Dict[str, Any]]]) -> Tuple[str, Optional[str]]:
    """
    Detects pronouns or follow-up references and resolves them from conversation history.
    Returns: (enriched_question, active_entity_id)
    """
    if not history or len(history) == 0:
        return question, None

    q_lower = question.lower().strip()
    pronouns = ["his", "her", "their", "him", "she", "he", "that patient", "this patient",
                "the patient", "that record", "this record", "that one", "the same"]

    needs_resolution = any(re.search(r'\b' + re.escape(p) + r'\b', q_lower) for p in pronouns)

    attribute_queries = ["who is doctor", "who is the doctor", "doctor name", "what diagnosis", "what is diagnosis",
                         "what is the diagnosis", "what fee", "what is the fee", "what treatment", "what is the treatment",
                         "what age", "how old"]
    if any(q_lower.startswith(aq) or q_lower == aq for aq in attribute_queries):
        needs_resolution = True

    active_id = None
    active_name = None

    for msg in reversed(history):
        text = str(msg.get("text", "") or msg.get("content", ""))

        id_match = re.search(r'\b(?:id|patient|record|transaction)?\s*[:#]?\s*(\d{2,6})\b', text, re.IGNORECASE)
        if id_match and not active_id:
            active_id = id_match.group(1)

        name_match = re.search(r'\bName:\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', text)
        if name_match and not active_name:
            active_name = name_match.group(1)

        if active_id or active_name:
            break

    if needs_resolution and active_id:
        enriched = f"{question} (referring to patient / record with ID {active_id})"
        return enriched, active_id
    elif needs_resolution and active_name:
        enriched = f"{question} (referring to record for {active_name})"
        return enriched, active_name

    return question, None


def classify_intent(question: str) -> str:
    """Classifies user question into query intent categories."""
    q = question.lower()

    if any(k in q for k in ["plot", "chart", "graph", "visualize", "histogram", "scatter", "bar chart", "pie chart"]):
        return "Visualization Request"

    if any(k in q for k in ["compare", "vs", "versus", "difference between", "differ between"]):
        return "Comparison"

    if any(k in q for k in ["sort by", "sorted by", "order by", "ordered by", "ascending", "descending"]) or re.search(r'\b(?:top|bottom)\s+\d+\b', q):
        return "Sorting"

    filter_ops = [
        "above", "below", "greater", "less", "more than", "older than", "younger than",
        "at least", "at most", "between", "equal to", "not equal", "exceeding",
        ">=", "<=", "!=", "<>", "==", ">", "<", "=", "where"
    ]
    if any(op in q for op in filter_ops) or any(k in q for k in ["show all", "list all", "filter", "all records"]):
        return "Filtering"

    if any(k in q for k in ["average", "mean", "avg", "highest", "maximum", "max", "lowest", "minimum", "min", "sum", "total", "how many", "count"]):
        return "Aggregation"

    if any(k in q for k in ["standard deviation", "std", "variance", "distribution", "quantile", "median", "iqr", "spread"]):
        return "Statistics"

    if any(k in q for k in ["trend", "over time", "trajectory", "change over", "growth", "progression"]):
        return "Trend"

    if re.search(r'\b(?:id|patient|record|transaction|user|order|booking|student|employee)?\s*[:#]?\s*(\d{2,6})\b', q) or \
       any(k in q for k in ["who is", "what is the diagnosis of", "patient details", "lookup", "find row", "find record"]):
        return "Record Lookup"

    if any(k in q for k in ["column", "schema", "how many rows", "row count", "dataset about", "summary", "overview", "what is this data", "missing values", "nulls"]):
        return "General Dataset Question"

    if re.search(r'\d+', q):
        return "Record Lookup"

    return "General Dataset Question"


def search_dataset_entities(df: pd.DataFrame, question: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """
    Performs case-insensitive, trimmed, partial, and fuzzy search across all columns of active dataset.
    Extracts candidate entity terms (names, IDs, services, categories, dates).
    Returns (matching_rows, matched_term).
    """
    if df is None or df.empty:
        return [], None

    stopwords = {
        'give', 'me', 'information', 'about', 'patient', 'the', 'tell', 'show', 'details',
        'record', 'for', 'row', 'rows', 'who', 'is', 'what', 'find', 'lookup', 'info',
        'please', 'search', 'data', 'all', 'a', 'an', 'in', 'on', 'at', 'to', 'from',
        'with', 'of', 'can', 'you', 'how', 'why', 'where', 'when', 'which', 'get', 'see',
        'id', 'dataset', 'file', 'table'
    }

    clean_q = re.sub(r'[^\w\s-]', ' ', question).strip()
    explicit_ids = re.findall(r'\b[A-Za-z0-9]+-[A-Za-z0-9]+\b|\b\d{3,}\b', clean_q)
    tokens = [t for t in clean_q.split() if t.lower() not in stopwords]

    candidate_terms: List[str] = []
    for eid in explicit_ids:
        if eid not in candidate_terms:
            candidate_terms.append(eid)

    if len(tokens) > 1:
        candidate_terms.append(' '.join(tokens))
    if len(tokens) >= 2:
        for i in range(len(tokens) - 1):
            candidate_terms.append(' '.join(tokens[i:i+2]))
    if len(tokens) >= 3:
        for i in range(len(tokens) - 2):
            candidate_terms.append(' '.join(tokens[i:i+3]))

    for t in tokens:
        if len(t) >= 2:
            candidate_terms.append(t)

    seen = set()
    uniq_terms: List[str] = []
    for ct in candidate_terms:
        ct_clean = ct.strip()
        if ct_clean.lower() not in seen and len(ct_clean) >= 2:
            seen.add(ct_clean.lower())
            uniq_terms.append(ct_clean)

    matched_indices: List[int] = []
    matched_term = None

    # Pass 1: Exact matches
    for term in uniq_terms:
        t_low = term.lower()
        for col in df.columns:
            s_col = df[col].astype(str).str.strip().str.lower()
            exact = df[s_col == t_low]
            if len(exact) > 0:
                for idx in exact.index:
                    if idx not in matched_indices:
                        matched_indices.append(idx)
        if matched_indices:
            matched_term = term
            break

    # Pass 2: Partial containment
    if not matched_indices:
        for term in uniq_terms:
            t_low = term.lower()
            if len(t_low) < 3:
                continue
            for col in df.columns:
                s_col = df[col].astype(str).str.strip().str.lower()
                matches = df[s_col.str.contains(re.escape(t_low), na=False)]
                if len(matches) > 0:
                    for idx in matches.index:
                        if idx not in matched_indices:
                            matched_indices.append(idx)
            if matched_indices:
                matched_term = term
                break

    # Pass 3: Fuzzy matching
    if not matched_indices:
        for term in uniq_terms:
            t_low = term.lower()
            if len(t_low) < 3:
                continue
            for col in df.columns:
                if df[col].dtype == object or str(df[col].dtype) == "string":
                    unique_vals = [str(x) for x in df[col].dropna().unique()]
                    close = difflib.get_close_matches(t_low, [v.lower() for v in unique_vals], n=2, cutoff=0.75)
                    if close:
                        matches = df[df[col].astype(str).str.lower().isin(close)]
                        for idx in matches.index:
                            if idx not in matched_indices:
                                matched_indices.append(idx)
            if matched_indices:
                matched_term = term
                break

    if matched_indices:
        return df.loc[matched_indices].to_dict(orient="records"), matched_term

    return [], None


def execute_record_lookup(df: pd.DataFrame, question: str, entity_id_override: Optional[str] = None) -> Tuple[Dict[str, Any], str, str]:
    """Searches dataset for entity/row match and returns structured JSON context."""
    search_query = entity_id_override or question
    matched_rows, matched_term = search_dataset_entities(df, search_query)

    if not matched_rows:
        id_match = re.search(r'\b(?:id|patient|record|transaction|booking|order|student|employee)?\s*[:#]?\s*(\d{2,6})\b', question, re.IGNORECASE)
        if id_match:
            target_id = id_match.group(1)
            matched_rows, matched_term = search_dataset_entities(df, target_id)

    if not matched_rows:
        not_found_msg = "The current dataset does not contain a record matching your query."
        return {}, "High (Exact Match)", not_found_msg

    q_lower = question.lower()
    requested_field = None
    for col in df.columns:
        if col.lower() in q_lower or col.lower().replace("_", " ") in q_lower:
            requested_field = col
            break

    context = {
        "record_id": matched_rows[0].get("id") or matched_rows[0].get("patient_id") or matched_term or "Record",
        "record_data": matched_rows[0],
        "all_matched_records": matched_rows,
        "match_count": len(matched_rows),
        "searched_term": matched_term,
        "requested_field": requested_field
    }
    return context, "High (Exact Match)", ""


def execute_comparison(df: pd.DataFrame, question: str, schema: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str, str]:
    """Compare categorical groups across all inferred numeric columns."""
    if schema is None:
        schema = infer_dataset_schema(df)

    q_lower = question.lower()
    cat_cols = schema["text_cols"]
    num_cols = [c for c in schema["numeric_cols"] if c not in schema["id_cols"]] or schema["numeric_cols"]

    detected_vals = []
    comparison_col = None

    for col in cat_cols:
        unique_vals = df[col].dropna().unique()
        for uval in unique_vals:
            u_str = str(uval).strip().lower()
            if u_str and len(u_str) > 2 and re.search(r'\b' + re.escape(u_str) + r'\b', q_lower):
                detected_vals.append((col, str(uval)))

    if len(detected_vals) >= 2:
        comparison_col = detected_vals[0][0]
        targets = [v for c, v in detected_vals if c == comparison_col][:5]
    elif len(detected_vals) == 1:
        comparison_col, val1 = detected_vals[0]
        targets = [val1]
    else:
        comparison_col = cat_cols[0] if cat_cols else None
        targets = [str(x) for x in df[comparison_col].dropna().unique()[:4]] if comparison_col else []

    if not comparison_col:
        return {}, "Medium (Aggregated Result)", "No categorical dimension available for comparison."

    stats_by_group = {}
    for t in targets:
        mask = df[comparison_col].astype(str).str.lower().str.strip() == t.lower().strip()
        sub_df = df[mask]
        grp_stats = {
            "count": int(len(sub_df)),
            "percentage_of_total": round(float(len(sub_df) / len(df) * 100), 1) if len(df) > 0 else 0
        }
        for ncol in num_cols[:4]:
            series = schema["cleaned_numeric"][ncol].loc[sub_df.index].dropna()
            if not series.empty:
                grp_stats[ncol] = {
                    "mean": round(float(series.mean()), 2),
                    "min": round(float(series.min()), 2),
                    "max": round(float(series.max()), 2)
                }
        stats_by_group[t] = grp_stats

    context = {
        "operation": f"compare({comparison_col})",
        "dimension": comparison_col,
        "groups": stats_by_group
    }
    return context, "Medium (Aggregated Result)", ""


def execute_statistics(df: pd.DataFrame, question: str, schema: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str, str]:
    """Computes descriptive statistical metrics (mean, std, quantiles) using cleaned numeric schema."""
    if schema is None:
        schema = infer_dataset_schema(df)

    target_col = find_column(df, question, schema=schema, prefer_type="numeric")
    if not target_col:
        target_col = _get_default_numeric_column(schema, question)

    if not target_col:
        return {}, "Medium (Aggregated Result)", "No numeric column available for statistical analysis."

    series = schema["cleaned_numeric"][target_col].dropna()
    if series.empty:
        return {}, "Medium (Aggregated Result)", f"Column '{target_col}' has no numeric observations."

    stats = {
        "column": target_col,
        "count": int(series.count()),
        "mean": round(float(series.mean()), 2),
        "std": round(float(series.std()), 2) if len(series) > 1 else 0.0,
        "median": round(float(series.median()), 2),
        "min": round(float(series.min()), 2),
        "max": round(float(series.max()), 2),
        "q25": round(float(series.quantile(0.25)), 2),
        "q75": round(float(series.quantile(0.75)), 2),
        "iqr": round(float(series.quantile(0.75) - series.quantile(0.25)), 2)
    }
    return stats, "Medium (Aggregated Result)", ""


def execute_general_dataset(df: pd.DataFrame, question: str, summary: Optional[Dict[str, Any]], schema: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str, str]:
    """Returns dataset structure, shape, inferred typed columns, and quality metrics."""
    if schema is None and df is not None and not df.empty:
        schema = infer_dataset_schema(df)

    if df is not None and not df.empty and schema:
        context = {
            "total_rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "columns": list(df.columns),
            "numeric_columns": schema["numeric_cols"],
            "categorical_columns": schema["text_cols"],
            "date_columns": schema["date_cols"],
            "boolean_columns": schema["boolean_cols"],
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum())
        }
    elif summary and "profile" in summary:
        prof = summary["profile"]
        context = {
            "total_rows": prof.get("rows", 0),
            "total_columns": prof.get("columns", 0),
            "columns": prof.get("column_names", []),
            "numeric_columns": prof.get("numeric_columns", []),
            "categorical_columns": prof.get("categorical_columns", []),
            "missing_values": prof.get("missing_values", 0),
            "duplicate_rows": prof.get("duplicate_rows", 0)
        }
    else:
        context = {"message": "Active dataset summary is currently minimal."}

    return context, "Medium (Aggregated Result)", ""


def format_deterministic_answer(intent: str, context: Dict[str, Any], question: str) -> str:
    """Converts backend-computed facts into clean markdown answers."""
    if intent == "Record Lookup":
        row = context.get("record_data", {})
        all_records = context.get("all_matched_records", [row])
        req_field = context.get("requested_field")

        if len(all_records) == 1:
            header_title = "Patient Information" if "patient" in question.lower() else "Record Information"
            lines = [f"**{header_title}**\n"]
            for k, v in row.items():
                k_fmt = k.replace("_", " ").title()
                if req_field and k.lower() == req_field.lower():
                    lines.append(f"• **{k_fmt}: {v}**")
                else:
                    lines.append(f"• {k_fmt}: {v}")
            return "\n".join(lines)
        else:
            lines = [f"Found **{len(all_records)} matching records** in current dataset:\n"]
            for idx, r in enumerate(all_records, 1):
                r_title = r.get("name") or r.get("id") or r.get("patient_id") or f"Record {idx}"
                lines.append(f"### Record {idx}: {r_title}")
                for k, v in r.items():
                    k_fmt = k.replace("_", " ").title()
                    lines.append(f"• {k_fmt}: {v}")
                lines.append("")
            return "\n".join(lines)

    elif intent == "Comparison":
        dim = context.get("dimension", "Category")
        groups = context.get("groups", {})
        out = [f"**Comparison across `{dim}`:**\n"]
        for g_name, g_stats in groups.items():
            out.append(f"### {g_name} ({g_stats.get('count')} records, {g_stats.get('percentage_of_total')}%)")
            for k, v in g_stats.items():
                if isinstance(v, dict):
                    out.append(f"- **{k}**: Mean = `{v.get('mean')}`, Min = `{v.get('min')}`, Max = `{v.get('max')}`")
            out.append("")
        return "\n".join(out)

    elif intent == "Statistics":
        col = context.get("column", "Metric")
        return (
            f"**Statistical Analysis for `{col}`:**\n\n"
            f"- **Mean**: `{context.get('mean')}`\n"
            f"- **Median**: `{context.get('median')}`\n"
            f"- **Std Deviation**: `{context.get('std')}`\n"
            f"- **Min / Max**: `[{context.get('min')}, {context.get('max')}]`\n"
            f"- **IQR**: `{context.get('iqr')}` (Q25: `{context.get('q25')}`, Q75: `{context.get('q75')}`)"
        )

    elif intent == "General Dataset Question":
        rows = context.get("total_rows", "N/A")
        cols = context.get("total_columns", "N/A")
        col_list = context.get("columns", [])
        num_cols = context.get("numeric_columns", [])
        cat_cols = context.get("categorical_columns", [])
        date_cols = context.get("date_columns", [])
        bool_cols = context.get("boolean_columns", [])
        parts = [
            f"The active dataset contains **{rows} rows** and **{cols} columns**.\n",
            f"**All Columns:** " + ", ".join(f"`{c}`" for c in col_list),
            f"- Numeric: " + (", ".join(f"`{c}`" for c in num_cols) if num_cols else "None"),
            f"- Text / Categorical: " + (", ".join(f"`{c}`" for c in cat_cols) if cat_cols else "None"),
        ]
        if date_cols:
            parts.append("- Date/Time: " + ", ".join(f"`{c}`" for c in date_cols))
        if bool_cols:
            parts.append("- Boolean: " + ", ".join(f"`{c}`" for c in bool_cols))
        parts.append(f"- Missing values: `{context.get('missing_values', 0)}`")
        parts.append(f"- Duplicate records: `{context.get('duplicate_rows', 0)}`")
        return "\n".join(parts)

    return "Analytical results retrieved successfully from the dataset."


def _load_dataframe_from_mongodb(
    dataset_id: Optional[str] = None,
    collection_name: Optional[str] = None
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Loads cleaned dataset rows directly from the persisted MongoDB collection
    instead of relying on temporary uploaded files.
    Returns (DataFrame, resolved_collection_name).
    """
    if not dataset_id and not collection_name:
        return None, None

    try:
        from pymongo import MongoClient
        mongo_uri = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017/datalyze")
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=2500)
        try:
            db = client.get_default_database()
        except Exception:
            db = client["datalyze"]

        resolved_coll = collection_name
        if not resolved_coll and dataset_id:
            reg_doc = db["ingested_datasets"].find_one(
                {"datasetId": dataset_id},
                {"collectionName": 1, "_id": 0}
            )
            if reg_doc:
                resolved_coll = reg_doc.get("collectionName")

        if not resolved_coll:
            client.close()
            return None, None

        cursor = db[resolved_coll].find(
            {"cleaned": {"$ne": None}},
            {"cleaned": 1, "_id": 0}
        ).sort("rowIndex", 1)

        cleaned_rows = [doc["cleaned"] for doc in cursor if isinstance(doc.get("cleaned"), dict)]
        client.close()

        if cleaned_rows:
            return pd.DataFrame(cleaned_rows), resolved_coll
    except Exception as mongo_err:
        print(f"[CopilotEngine] MongoDB lookup warning: {mongo_err}")

    return None, None


def _load_dataframe_from_inputs(
    file_path: Optional[str],
    dataset_summary: Optional[Dict[str, Any]]
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Loads DataFrame prioritizing persisted MongoDB storage over temporary files,
    falling back to file_path or previewRows only when no MongoDB collection exists.
    Returns (df, mongo_collection_name).
    """
    if dataset_summary and isinstance(dataset_summary, dict):
        ds_id = (
            dataset_summary.get("datasetId")
            or dataset_summary.get("data", {}).get("datasetId")
        )
        coll_name = (
            dataset_summary.get("collectionName")
            or dataset_summary.get("mongoCollection")
            or dataset_summary.get("data", {}).get("collectionName")
            or dataset_summary.get("data", {}).get("mongoCollection")
        )
        if ds_id or coll_name:
            mongo_df, resolved_coll = _load_dataframe_from_mongodb(ds_id, coll_name)
            if mongo_df is not None and not mongo_df.empty:
                return mongo_df, resolved_coll

    df = None
    if file_path and Path(file_path).exists():
        try:
            import server
            df = server.load_dataset(file_path)
        except Exception as e:
            print(f"[CopilotEngine] Error loading dataset from path: {e}")

    if (df is None or df.empty) and dataset_summary:
        candidate_rows = (
            dataset_summary.get("previewRows")
            or dataset_summary.get("data", {}).get("previewRows")
            or dataset_summary.get("results", {}).get("visualization_data", {}).get("data")
            or dataset_summary.get("data", {}).get("results", {}).get("visualization_data", {}).get("data")
        )
        if candidate_rows and isinstance(candidate_rows, list):
            df = pd.DataFrame(candidate_rows)

    return df, None


# ============================================================
# MAIN QUERY ENTRYPOINT
# ============================================================

def query_copilot(
    question: str,
    file_path: Optional[str] = None,
    dataset_summary: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, Any]]] = None
) -> str:
    """
    Schema-independent Natural Language Query Engine:
    1. Resolve follow-up pronouns from conversation history.
    2. Load dataset & dynamically infer typed schema (numeric, text, date, boolean).
    3. Parse structured NL query plan (comparison operators, AND/OR conditions,
       sorting, top-N limits, aggregations).
    4. Route accurately between Structured Query Execution, Comparison, Statistics,
       Record Lookup, and General Dataset Schema Questions.
    5. Never return generic 'No matching records' when matches exist, and explain clearly
       with observed column bounds/values when 0 rows satisfy a filter.
    """
    enriched_question, active_entity_id = resolve_followup_context(question, history)
    df, mongo_coll = _load_dataframe_from_inputs(file_path, dataset_summary)

    if df is None or df.empty:
        return (
            f"Unable to answer '{question}': No active dataset is currently loaded in DataLyze Studio.\n\n"
            "✓ Source: Current Dataset\n"
            "✓ Confidence: Medium (Aggregated Result)"
        )

    schema = infer_dataset_schema(df)
    intent = classify_intent(enriched_question)
    plan = parse_nl_query(enriched_question, df, schema)

    source_tag = f"✓ Source: Current Dataset (MongoDB: {mongo_coll})" if mongo_coll else "✓ Source: Current Dataset"

    # 1. Explicit Comparison Intent (e.g. "Compare Cardiology and Neurology")
    if intent == "Comparison":
        ctx, conf, err = execute_comparison(df, enriched_question, schema=schema)
        if err and not ctx:
            return f"{err}\n\n{source_tag}\n✓ Confidence: {conf}"
        det_ans = format_deterministic_answer("Comparison", ctx, question)
        return f"{det_ans}\n\n{source_tag}\n✓ Confidence: {conf}"

    # 2. Statistical Summary Intent (when not combined with structured filtering/sorting)
    if intent == "Statistics" and not plan["filters"] and not plan["sort"] and plan.get("aggregation") != "median":
        ctx, conf, err = execute_statistics(df, enriched_question, schema=schema)
        if err and not ctx:
            return f"{err}\n\n{source_tag}\n✓ Confidence: {conf}"
        det_ans = format_deterministic_answer("Statistics", ctx, question)
        return f"{det_ans}\n\n{source_tag}\n✓ Confidence: {conf}"

    # 3. General Schema / Overview Intent (unless it has explicit conditions like "how many patients > 60")
    if intent == "General Dataset Question" and not plan["has_explicit_filter"] and not plan["filters"] and not plan["sort"] and not plan["aggregation"]:
        ctx, conf, _ = execute_general_dataset(df, enriched_question, dataset_summary, schema=schema)
        det_ans = format_deterministic_answer("General Dataset Question", ctx, question)
        return f"{det_ans}\n\n{source_tag}\n✓ Confidence: {conf}"

    # 4. Structured Query Plan Execution (Filtering, Logical AND/OR, Sorting, Top-N, Aggregation)
    has_structured_work = bool(
        plan["filters"]
        or plan["sort"]
        or plan["aggregation"]
        or plan["unmatched_conditions"]
    )
    if has_structured_work:
        answer_text, confidence = execute_structured_plan(df, schema, plan, enriched_question)
        return f"{answer_text}\n\n{source_tag}\n✓ Confidence: {confidence}"

    # 5. Entity / Record Lookup (specific ID, name, or entity search)
    matched_rows, matched_term = search_dataset_entities(df, active_entity_id or enriched_question)
    if matched_rows:
        confidence = "High (Exact Match)"
        q_lower = enriched_question.lower()
        requested_field = None
        ordered_cols = [c for c in df.columns if c not in schema.get("id_cols", [])] + [c for c in df.columns if c in schema.get("id_cols", [])]
        for col in ordered_cols:
            if col.lower() in q_lower or col.lower().replace("_", " ") in q_lower:
                requested_field = col
                break

        retrieved_context = {
            "record_id": matched_rows[0].get("id") or matched_rows[0].get("patient_id") or matched_term or "Record",
            "record_data": matched_rows[0],
            "all_matched_records": matched_rows,
            "match_count": len(matched_rows),
            "searched_term": matched_term,
            "requested_field": requested_field
        }

        if len(matched_rows) == 1:
            retrieved_data_str = f"Retrieved Dataset Row (JSON):\n{json.dumps(matched_rows[0], indent=2, default=str)}"
        else:
            retrieved_data_str = f"Retrieved {len(matched_rows)} Dataset Rows (JSON):\n{json.dumps(matched_rows[:20], indent=2, default=str)}"
        if requested_field:
            retrieved_data_str += f"\nRequested Field: {requested_field}"

        llm_prompt = (
            f"User Question: {question}\n"
            f"Detected Intent: Record Lookup\n\n"
            f"Retrieved Dataset Context:\n{retrieved_data_str}\n\n"
            "Instructions:\n"
            "- Answer using ONLY the retrieved dataset record(s) above.\n"
            "- Never hallucinate or invent records not present in the retrieved JSON above."
        )
        explanation = _call_gemini_llm(llm_prompt, system_prompt=SYSTEM_PROMPT)
        if not explanation or len(explanation.strip()) < 5 or "does not contain" in explanation.lower():
            explanation = format_deterministic_answer("Record Lookup", retrieved_context, question)

        final_answer = explanation.strip()
        if source_tag not in final_answer:
            final_answer += f"\n\n{source_tag}\n✓ Confidence: {confidence}"
        return final_answer

    # If explicitly looking up an ID / entity that doesn't exist
    if intent == "Record Lookup" or any(k in enriched_question.lower() for k in [
        "patient", "who is", "person", "record for", "row for", "details for",
        "find patient", "give me information about", "tell me about", "details about"
    ]):
        return (
            f"The current dataset does not contain a record matching your query.\n\n"
            f"{source_tag}\n✓ Confidence: High (Exact Match)"
        )

    # 6. Fallback: General Dataset Overview
    ctx, conf, _ = execute_general_dataset(df, enriched_question, dataset_summary, schema=schema)
    det_ans = format_deterministic_answer("General Dataset Question", ctx, question)
    return f"{det_ans}\n\n{source_tag}\n✓ Confidence: {conf}"
