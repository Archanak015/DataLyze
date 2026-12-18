import os
import sys
import tempfile
import pandas as pd
from pathlib import Path

# Add mcp-server to sys.path
sys.path.insert(0, str(Path(__file__).parent))
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from agents.copilot_engine import query_copilot

def run_tests():
    print("==================================================")
    print("TESTING AI DATA COPILOT RAG ENGINE")
    print("==================================================")

    # Create realistic test patient dataset matching user's exact scenario
    test_data = [
        {"id": 1001, "name": "James Wilson", "age": 58, "department": "Cardiology", "doctor_name": "Dr Sarah Adams", "diagnosis": "Hypertension", "treatment": "Angioplasty", "fee": 8500},
        {"id": 1002, "name": "Maria Garcia", "age": 64, "department": "Neurology", "doctor_name": "Dr Robert Chen", "diagnosis": "Migraine", "treatment": "Physical Therapy", "fee": 6200},
        {"id": 1003, "name": "David Smith", "age": 71, "department": "Cardiology", "doctor_name": "Dr Sarah Adams", "diagnosis": "Arrhythmia", "treatment": "Pacemaker", "fee": 12000},
        {"id": 1004, "name": "Emma Johnson", "age": 42, "department": "Orthopedics", "doctor_name": "Dr Emily Taylor", "diagnosis": "Fracture", "treatment": "Cast & Rehab", "fee": 4500},
        {"id": 1005, "name": "Michael Brown", "age": 67, "department": "Neurology", "doctor_name": "Dr Robert Chen", "diagnosis": "Epilepsy", "treatment": "Medication", "fee": 7800},
        {"id": 1006, "name": "Lisa Davis", "age": 53, "department": "Cardiology", "doctor_name": "Dr Kevin Patel", "diagnosis": "Coronary Artery Disease", "treatment": "Stent Placement", "fee": 9500},
        {"id": 1007, "name": "Thomas Miller", "age": 35, "department": "Orthopedics", "doctor_name": "Dr Emily Taylor", "diagnosis": "Sprain", "treatment": "Bracing", "fee": 3100},
        {"id": 1008, "name": "Jennifer Wilson", "age": 62, "department": "Neurology", "doctor_name": "Dr Robert Chen", "diagnosis": "Stroke Recovery", "treatment": "Neuro Rehab", "fee": 11500}
    ]

    df = pd.DataFrame(test_data)
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w", encoding="utf-8") as f:
        df.to_csv(f, index=False)
        temp_csv_path = f.name

    print(f"Created test dataset with {len(df)} rows at: {temp_csv_path}")

    # TEST 1: Record Lookup
    print("\n--- TEST 1: Record Lookup ('What is the diagnosis of patient with ID 1001?') ---")
    ans1 = query_copilot("What is the diagnosis of patient with ID 1001?", file_path=temp_csv_path)
    print(ans1)
    assert "hypertension" in ans1.lower() or "1001" in ans1, "Failed: Should find patient 1001 diagnosis"
    assert "✓ Source: Current Dataset" in ans1, "Failed: Missing Source tag"
    assert "High (Exact Match)" in ans1, "Failed: Missing High Confidence tag"
    print(">> TEST 1 PASSED")

    # TEST 2: Follow-up Pronoun Question
    print("\n--- TEST 2: Follow-up Context ('Who is his doctor?') ---")
    history = [
        {"role": "user", "text": "What is the diagnosis of patient with ID 1001?"},
        {"role": "assistant", "text": ans1}
    ]
    ans2 = query_copilot("Who is his doctor?", file_path=temp_csv_path, history=history)
    print(ans2)
    assert "sarah adams" in ans2.lower() or "adams" in ans2.lower(), "Failed: Should resolve 'his' to patient 1001 and Dr Sarah Adams"
    assert "✓ Source: Current Dataset" in ans2
    print(">> TEST 2 PASSED")

    # TEST 3: Non-existent Record (Zero Hallucination)
    print("\n--- TEST 3: Non-existent Record ('What is the diagnosis of patient with ID 9999?') ---")
    ans3 = query_copilot("What is the diagnosis of patient with ID 9999?", file_path=temp_csv_path)
    print(ans3)
    assert ("9999" in ans3 or "current dataset does not contain" in ans3.lower()) and ("no patient" in ans3.lower() or "not exist" in ans3.lower() or "does not exist" in ans3.lower() or "does not contain a record" in ans3.lower()), "Failed: Should state record does not exist"
    assert "High (Exact Match)" in ans3
    print(">> TEST 3 PASSED")

    # TEST 4: Aggregation - Average fee
    print("\n--- TEST 4: Aggregation ('Average fee') ---")
    expected_avg = df["fee"].mean()
    print(f"Ground Truth Average Fee: {expected_avg:.2f}")
    ans4 = query_copilot("Average fee", file_path=temp_csv_path)
    print(ans4)
    assert f"{expected_avg:,.2f}" in ans4 or f"{expected_avg:.0f}" in ans4 or "7,887" in ans4 or "7887" in ans4, "Failed: Should compute exact average fee"
    assert "Medium (Aggregated Result)" in ans4
    print(">> TEST 4 PASSED")

    # TEST 5: Aggregation - Highest fee
    print("\n--- TEST 5: Aggregation ('Highest fee') ---")
    expected_max = df["fee"].max()
    print(f"Ground Truth Highest Fee: {expected_max}")
    ans5 = query_copilot("Highest fee", file_path=temp_csv_path)
    print(ans5)
    assert f"{expected_max:,}" in ans5 or f"{expected_max}" in ans5 or "12,000" in ans5, "Failed: Should compute exact highest fee"
    print(">> TEST 5 PASSED")

    # TEST 6: Filtering - Count threshold ('How many patients are above 60?')
    print("\n--- TEST 6: Filtering Count ('How many patients are above 60?') ---")
    expected_count = len(df[df["age"] > 60])
    print(f"Ground Truth Count age > 60: {expected_count}")
    ans6 = query_copilot("How many patients are above 60?", file_path=temp_csv_path)
    print(ans6)
    assert str(expected_count) in ans6, f"Failed: Should report count of {expected_count}"
    print(">> TEST 6 PASSED")

    # TEST 7: Filtering - Categorical ('Show all Neurology patients')
    print("\n--- TEST 7: Categorical Filter ('Show all Neurology patients') ---")
    neuro_count = len(df[df["department"] == "Neurology"])
    print(f"Ground Truth Neurology Patients: {neuro_count}")
    ans7 = query_copilot("Show all Neurology patients", file_path=temp_csv_path)
    print(ans7)
    assert "neurology" in ans7.lower() and ("maria garcia" in ans7.lower() or "robert chen" in ans7.lower() or str(neuro_count) in ans7), "Failed: Should show Neurology patients"
    print(">> TEST 7 PASSED")

    # TEST 8: Comparison ('Compare Cardiology and Neurology')
    print("\n--- TEST 8: Comparison ('Compare Cardiology and Neurology') ---")
    ans8 = query_copilot("Compare Cardiology and Neurology", file_path=temp_csv_path)
    print(ans8)
    assert "cardiology" in ans8.lower() and "neurology" in ans8.lower(), "Failed: Should compare Cardiology and Neurology"
    assert "Medium (Aggregated Result)" in ans8
    print(">> TEST 8 PASSED")

    # Clean up temp file
    try:
        os.remove(temp_csv_path)
    except Exception:
        pass

    print("\n==================================================")
    print("ALL 8 COPILOT RAG TESTS PASSED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
