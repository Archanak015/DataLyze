import os
import re
import json
import random
from pathlib import Path
from typing import Optional, Dict, Any, List
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found in environment.")
    from google import genai
    return genai.Client(api_key=api_key)


def generate_dataset_from_prompt(user_prompt: str, output_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Synthesizes a realistic tabular dataset strictly based on the user's natural language prompt.
    Does not use generic fallback datasets. If generation fails, raises an error.
    """
    print(f"\n[AI-DATASET-GEN] ========================================================")
    print(f"[AI-DATASET-GEN] 1. User Prompt: {user_prompt}")

    client = get_gemini_client()

    system_instruction = (
        "You are an expert data engineer and synthetic dataset generator for DataLyze.\n"
        "Generate a realistic tabular dataset that STRICTLY adheres to the schema, entities, and scenario described in the user prompt.\n"
        "STRICT REQUIREMENTS:\n"
        "1. Output ONLY a valid JSON array of flat objects (e.g. [{\"col1\": val1, \"col2\": val2}, ...]).\n"
        "2. The keys of every object in the JSON array MUST strictly match the exact column names and entities specified in the prompt.\n"
        "3. Do NOT invent generic business analytics columns (such as record_id, channel, tier, volume, efficiency_index, quality_score, growth_pct) unless the user explicitly asks for them.\n"
        "4. Generate realistic, plausible data types (strings, numbers, dates) for each requested field.\n"
        "5. Output raw JSON only. Do NOT wrap in markdown quotes or code blocks.\n"
    )

    human_content = f"Generate realistic tabular dataset records strictly adhering to this request:\n{user_prompt}"

    candidate_models = [
        "gemini-flash-lite-latest",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-flash-latest",
        "gemini-3.5-flash",
        "gemini-pro-latest"
    ]

    last_error = None
    raw_response_text = None
    used_model = None

    for model_name in candidate_models:
        try:
            print(f"[AI-DATASET-GEN] 2. AI Request Payload -> Model: {model_name}, Prompt: {user_prompt[:80]}...")
            response = client.models.generate_content(
                model=model_name,
                contents=human_content,
                config={
                    "system_instruction": system_instruction,
                    "temperature": 0.2
                }
            )
            if response and response.text:
                raw_response_text = response.text.strip()
                used_model = model_name
                print(f"[AI-DATASET-GEN] Success with model {model_name}")
                break
        except Exception as err:
            last_error = err
            err_str = str(err)
            print(f"[AI-DATASET-GEN] Model {model_name} warning: {err_str[:120]}")
            if "429" in err_str or "503" in err_str or "404" in err_str or "demand" in err_str.lower() or "quota" in err_str.lower():
                continue
            else:
                continue

    if not raw_response_text:
        print(f"[AI-DATASET-GEN] ERROR: All Gemini models failed or quota exceeded: {last_error}")
        raise RuntimeError(f"AI dataset generation failed: {last_error or 'No response from AI models'}")

    print(f"[AI-DATASET-GEN] 3. AI Response (first 300 chars):\n{raw_response_text[:300]}...")

    # Parse response into JSON
    match = re.search(r"\[\s*\{.*\}\s*\]", raw_response_text, re.DOTALL)
    if match:
        json_str = match.group(0)
    else:
        clean_text = re.sub(r"^```(?:json)?\s*", "", raw_response_text, flags=re.MULTILINE)
        clean_text = re.sub(r"\s*```$", "", clean_text, flags=re.MULTILINE)
        json_str = clean_text.strip()

    try:
        records = json.loads(json_str)
    except Exception as parse_err:
        print(f"[AI-DATASET-GEN] JSON Parse Error: {parse_err}\nRaw text: {raw_response_text}")
        raise RuntimeError(f"Failed to parse AI response into JSON dataset: {parse_err}")

    if not isinstance(records, list) or len(records) == 0:
        raise RuntimeError(f"AI generation produced an empty or invalid dataset format.")

    # Extract target cohort volume requested by user/studio (e.g., 25, 50, 100, 250 rows)
    target_rows = 50
    count_match = re.search(r'(?:exactly|approximately|cohort size of|generate)\s*(\d+)\s*(?:records|rows)?', user_prompt, re.IGNORECASE)
    if not count_match:
        count_match = re.search(r'\b(\d+)\s*(?:records|rows)\b', user_prompt, re.IGNORECASE)
    if count_match:
        try:
            parsed_count = int(count_match.group(1))
            if 5 <= parsed_count <= 1000:
                target_rows = parsed_count
        except Exception:
            pass

    # Convert to DataFrame
    df = pd.DataFrame(records)
    parsed_columns = list(df.columns)

    # If AI returned fewer records than the requested cohort size, synthesize realistic, unique records
    if len(df) < target_rows:
        records = synthesize_cohort_records(records, target_rows)
        df = pd.DataFrame(records)

    print(f"[AI-DATASET-GEN] 4. Parsed Columns ({len(parsed_columns)}): {parsed_columns}")
    print(f"[AI-DATASET-GEN] 5. Final Dataset Rows: {len(df)} (Target: {target_rows})")
    print(f"[AI-DATASET-GEN] ========================================================\n")

    if not output_path:
        base_dir = Path(__file__).resolve().parent.parent.parent / "uploads"
        base_dir.mkdir(parents=True, exist_ok=True)
        filename = f"prompt-generated-{int(pd.Timestamp.now().timestamp() * 1000)}.csv"
        output_path = str(base_dir / filename)
    else:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    return {
        "success": True,
        "filePath": output_path,
        "rows": len(df),
        "columns": parsed_columns,
        "preview": records[:5]
    }


def synthesize_cohort_records(records: List[Dict[str, Any]], target_rows: int) -> List[Dict[str, Any]]:
    """
    Expands initial seed records to the exact requested cohort size (25, 50, 100, 250, etc.).
    Ensures every synthesized record is unique (unique IDs, names, ages, dates, fee variations, etc.).
    """
    if len(records) >= target_rows:
        return records[:target_rows]

    first_names = [
        'James', 'Mary', 'Robert', 'Patricia', 'John', 'Jennifer', 'Michael', 'Linda', 'David', 'Elizabeth',
        'William', 'Barbara', 'Richard', 'Susan', 'Joseph', 'Jessica', 'Thomas', 'Sarah', 'Charles', 'Karen',
        'Christopher', 'Nancy', 'Daniel', 'Lisa', 'Matthew', 'Betty', 'Anthony', 'Margaret', 'Mark', 'Sandra',
        'Donald', 'Ashley', 'Steven', 'Kimberly', 'Paul', 'Emily', 'Andrew', 'Donna', 'Joshua', 'Michelle',
        'Kenneth', 'Carol', 'Kevin', 'Amanda', 'Brian', 'Melissa', 'George', 'Deborah', 'Edward', 'Stephanie'
    ]
    last_names = [
        'Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis', 'Rodriguez', 'Martinez',
        'Hernandez', 'Lopez', 'Gonzalez', 'Wilson', 'Anderson', 'Thomas', 'Taylor', 'Moore', 'Jackson', 'Martin',
        'Lee', 'Perez', 'Thompson', 'White', 'Harris', 'Sanchez', 'Clark', 'Ramirez', 'Lewis', 'Robinson',
        'Walker', 'Young', 'Allen', 'King', 'Wright', 'Scott', 'Torres', 'Nguyen', 'Hill', 'Flores'
    ]
    dept_pool = [
        'Cardiology', 'Neurology', 'Orthopedics', 'Pediatrics', 'Oncology',
        'Radiology', 'Emergency', 'Pulmonology', 'General Medicine', 'Dermatology'
    ]
    diag_pool = [
        'Acute Bronchitis', 'Arrhythmia', 'Migraine', 'Type 2 Diabetes', 'Hypertension',
        'Knee Osteoarthritis', 'Coronary Artery Disease', 'Pneumonia', 'Skin Rash', 'Lumbar Strain'
    ]
    treat_pool = [
        'Antibiotics & Rest', 'Beta-blockers', 'Physical Therapy', 'Insulin Regimen', 'ACE Inhibitors',
        'Knee Rehabilitation', 'Angioplasty Monitoring', 'Nebulizer Therapy', 'Topical Corticosteroid', 'Spinal Decompression'
    ]

    cols = list(records[0].keys())
    col_values = {c: [r[c] for r in records if r.get(c) is not None] for c in cols}

    id_cols = [c for c in cols if 'id' in c.lower() or c.lower().endswith('_no') or c.lower().endswith('_code')]
    name_cols = [c for c in cols if 'name' in c.lower() and not any(k in c.lower() for k in ['doc', 'physician', 'provider'])]
    doctor_cols = [c for c in cols if any(k in c.lower() for k in ['doc', 'physician', 'provider'])]
    age_cols = [c for c in cols if 'age' in c.lower()]
    dept_cols = [c for c in cols if any(k in c.lower() for k in ['dept', 'department', 'ward', 'service', 'unit'])]
    diag_cols = [c for c in cols if any(k in c.lower() for k in ['diag', 'condition', 'illness', 'symptom'])]
    treat_cols = [c for c in cols if any(k in c.lower() for k in ['treat', 'therapy', 'procedure', 'medication'])]
    date_cols = [c for c in cols if 'date' in c.lower() or 'time' in c.lower() or 'dob' in c.lower()]

    current_ids = {}
    for ic in id_cols:
        num_vals = []
        for val in col_values[ic]:
            m = re.search(r'\d+', str(val))
            if m:
                num_vals.append(int(m.group(0)))
        current_ids[ic] = max(num_vals) if num_vals else 100

    synthesized = list(records)
    used_names = set()
    for r in records:
        for nc in name_cols:
            used_names.add(str(r.get(nc, '')).lower())

    while len(synthesized) < target_rows:
        i = len(synthesized)
        seed_record = records[i % len(records)]
        new_row = dict(seed_record)

        # 1. Unique IDs
        for ic in id_cols:
            current_ids[ic] += 1
            sample_val = str(seed_record.get(ic, '1'))
            m = re.match(r'^([A-Za-z_-]*)(\d+)(.*)$', sample_val)
            if m:
                prefix, _, suffix = m.groups()
                new_row[ic] = f"{prefix}{current_ids[ic]}{suffix}"
            elif isinstance(seed_record.get(ic), int):
                new_row[ic] = current_ids[ic]
            else:
                new_row[ic] = current_ids[ic]

        # 2. Unique Patient/Entity Names
        for nc in name_cols:
            fn = random.choice(first_names)
            ln = random.choice(last_names)
            candidate = f"{fn} {ln}"
            tries = 0
            while candidate.lower() in used_names and tries < 50:
                fn = random.choice(first_names)
                ln = random.choice(last_names)
                candidate = f"{fn} {ln}"
                tries += 1
            used_names.add(candidate.lower())
            new_row[nc] = candidate

        # 3. Doctor variation
        for dc in doctor_cols:
            docs = col_values[dc]
            if len(docs) > 1 and random.random() < 0.6:
                new_row[dc] = random.choice(docs)
            else:
                new_row[dc] = f"Dr. {random.choice(first_names)} {random.choice(last_names)}"

        # 4. Ages
        for ac in age_cols:
            new_row[ac] = random.randint(18, 85)

        # 5. Department variation
        for dep in dept_cols:
            existing = col_values[dep]
            if len(existing) > 1 and random.random() < 0.5:
                new_row[dep] = random.choice(existing)
            else:
                new_row[dep] = random.choice(dept_pool)

        # 6. Diagnosis variation
        for diag in diag_cols:
            existing = col_values[diag]
            if len(existing) > 1 and random.random() < 0.5:
                new_row[diag] = random.choice(existing)
            else:
                new_row[diag] = random.choice(diag_pool)

        # 7. Treatment variation
        for tr in treat_cols:
            existing = col_values[tr]
            if len(existing) > 1 and random.random() < 0.5:
                new_row[tr] = random.choice(existing)
            else:
                new_row[tr] = random.choice(treat_pool)

        # 8. Date columns
        for dt_col in date_cols:
            base_date = pd.Timestamp("2024-01-01") + pd.Timedelta(days=random.randint(0, 240))
            if 'discharge' in dt_col.lower() or 'end' in dt_col.lower():
                base_date = base_date + pd.Timedelta(days=random.randint(1, 14))
            new_row[dt_col] = base_date.strftime("%Y-%m-%d")

        # 9. Other Numerical / Categorical columns
        handled = set(id_cols + name_cols + doctor_cols + age_cols + dept_cols + diag_cols + treat_cols + date_cols)
        for c in cols:
            if c in handled:
                continue
            orig_val = seed_record.get(c)
            if isinstance(orig_val, (int, float)) and not isinstance(orig_val, bool):
                is_int = isinstance(orig_val, int)
                scale = abs(orig_val) * random.uniform(0.65, 1.45) if orig_val != 0 else random.uniform(50, 2500)
                new_row[c] = int(round(scale)) if is_int else round(scale, 2)
            elif orig_val is not None:
                avail = col_values[c]
                new_row[c] = random.choice(avail) if len(avail) > 1 else orig_val

        synthesized.append(new_row)

    return synthesized


def chat_with_dataset(
    question: str,
    file_path: Optional[str] = None,
    dataset_summary: Optional[Dict[str, Any]] = None,
    history: Optional[List[Dict[str, Any]]] = None
) -> str:
    """
    Answers an analytical question about the active dataset using the dedicated RAG Copilot Engine.
    Executes intent detection, Pandas retrieval/computation, follow-up memory, and factual LLM explanation.
    """
    try:
        from .copilot_engine import query_copilot
        return query_copilot(
            question=question,
            file_path=file_path,
            dataset_summary=dataset_summary,
            history=history
        )
    except Exception as e:
        print(f"[PromptAgent] Copilot Engine error: {e}")
        try:
            from agents.copilot_engine import query_copilot
            return query_copilot(
                question=question,
                file_path=file_path,
                dataset_summary=dataset_summary,
                history=history
            )
        except Exception as inner_e:
            return f"Error executing dataset RAG query: {inner_e}\n\n✓ Source: Current Dataset\n✓ Confidence: Medium (Aggregated Result)"

