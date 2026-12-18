import os
import sys
import json
import tempfile
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from agents.copilot_engine import query_copilot, infer_dataset_schema, clean_numeric_value


def test_numeric_cleaning():
    assert clean_numeric_value("₹5,500") == 5500.0
    assert clean_numeric_value("$5500") == 5500.0
    assert clean_numeric_value("5,500") == 5500.0
    assert clean_numeric_value("5500") == 5500.0
    assert clean_numeric_value("65.5") == 65.5
    assert clean_numeric_value("120") == 120.0
    assert clean_numeric_value("85%") == 85.0
    assert clean_numeric_value("PAT-1001") is None
    assert clean_numeric_value("2026-01-05") is None
    print("✓ Numeric & currency normalization tests passed")


def test_hospital_domain():
    rows = [
        {"id": 1, "patient_name": "Alice", "age": "65", "department": "Cardiology", "fee": "₹6,500", "bill_amount": "7200", "room_number": "101"},
        {"id": 2, "patient_name": "Bob", "age": "45", "department": "Neurology", "fee": "$4000", "bill_amount": "4500", "room_number": "102"},
        {"id": 3, "patient_name": "Carol", "age": "72", "department": "Cardiology", "fee": "5,500", "bill_amount": "6100", "room_number": "103"},
        {"id": 4, "patient_name": "Dave", "age": "28", "department": "Orthopedics", "fee": "2500", "bill_amount": "2800", "room_number": "104"},
    ]
    summary = {"previewRows": rows}

    # 1. fee > 5000 (formatted string numbers!)
    ans = query_copilot("Show records where fee > 5000.", dataset_summary=summary)
    assert "Found **2** matching" in ans, f"Unexpected fee > 5000 response:\n{ans}"
    assert "Alice" in ans and "Carol" in ans and "Bob" not in ans

    # 2. older than 60
    ans = query_copilot("Find patients older than 60.", dataset_summary=summary)
    assert "Found **2** matching" in ans, f"Unexpected older than 60:\n{ans}"
    assert "Alice" in ans and "Carol" in ans

    # 3. department is Cardiology and fee > 5000
    ans = query_copilot("department is Cardiology and fee > 5000", dataset_summary=summary)
    assert "Found **2** matching" in ans, f"Unexpected compound:\n{ans}"

    # 4. fee equal to ₹5,500
    ans = query_copilot("Show records where fee equal to ₹5,500", dataset_summary=summary)
    assert "Found **1** matching" in ans and "Carol" in ans, f"Unexpected currency equal:\n{ans}"

    # 5. between 3000 and 6000
    ans = query_copilot("Show records where fee between 3000 and 6000", dataset_summary=summary)
    assert "Found **2** matching" in ans and "Bob" in ans and "Carol" in ans, f"Unexpected between:\n{ans}"

    # 6. Average patient bill
    ans = query_copilot("Average patient bill.", dataset_summary=summary)
    expected_avg = (7200 + 4500 + 6100 + 2800) / 4
    assert f"{expected_avg:,.2f}" in ans, f"Unexpected average bill:\n{ans}"

    # 7. Sort by age descending
    ans = query_copilot("sort by age descending", dataset_summary=summary)
    assert "Sorted **4** records by `age` (descending)" in ans, f"Unexpected sort:\n{ans}"
    carol_pos = ans.find("Carol")
    dave_pos = ans.find("Dave")
    assert 0 <= carol_pos < dave_pos

    print("✓ Hospital domain tests passed")


def test_car_rentals_domain():
    rows = [
        {"booking_id": "BK-1", "car_model": "Sedan", "rental_fee": "₹1,500", "deposit": "5000", "mileage": "42000", "status": "Completed"},
        {"booking_id": "BK-2", "car_model": "SUV", "rental_fee": "₹3,200", "deposit": "8000", "mileage": "18000", "status": "Completed"},
        {"booking_id": "BK-3", "car_model": "Hatchback", "rental_fee": "850", "deposit": "3000", "mileage": "65000", "status": "Cancelled"},
        {"booking_id": "BK-4", "car_model": "Luxury", "rental_fee": "5500", "deposit": "12000", "mileage": "12000", "status": "Completed"},
    ]
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w", encoding="utf-8") as f:
        json.dump(rows, f)
        json_path = f.name

    try:
        # 1. costing more than 1000
        ans = query_copilot("Find bookings costing more than 1000.", file_path=json_path)
        assert "Found **3** matching" in ans and "BK-3" not in ans, f"Unexpected costing > 1000:\n{ans}"

        # 2. status is Completed and rental_fee > 1000
        ans = query_copilot("status is Completed and rental_fee > 1000", file_path=json_path)
        assert "Found **3** matching" in ans and "BK-2" in ans and "BK-4" in ans, f"Unexpected compound car rental:\n{ans}"

        # 3. What is the highest rental fee?
        ans = query_copilot("What is the highest rental fee?", file_path=json_path)
        assert "5,500.00" in ans and "Luxury" in ans, f"Unexpected highest rental fee:\n{ans}"

        # 4. Count completed bookings
        ans = query_copilot("Count completed bookings.", file_path=json_path)
        assert "= 3**" in ans or "COUNT" in ans and "3" in ans, f"Unexpected count completed:\n{ans}"

        # 5. top 2 expensive bookings
        ans = query_copilot("top 2 expensive bookings", file_path=json_path)
        assert "Top **2** records" in ans and "Luxury" in ans and "SUV" in ans and "Hatchback" not in ans, f"Unexpected top 2:\n{ans}"

        # 6. Zero match explanation (rental_fee > 10000)
        ans = query_copilot("Find bookings with rental_fee greater than 10000.", file_path=json_path)
        assert "The current dataset does not contain a record matching your query." not in ans
        assert "No records have **rental_fee** greater than **10000**" in ans, f"Unexpected empty filter explanation:\n{ans}"
        assert "850.00" in ans and "5,500.00" in ans

    finally:
        if os.path.exists(json_path):
            os.remove(json_path)

    print("✓ Car Rentals domain + JSON + zero-match explanation tests passed")


def test_college_domain():
    rows = [
        {"student_id": 101, "name": "Aarav", "marks": 91, "cgpa": "9.1", "attendance": "88%", "semester": 6},
        {"student_id": 102, "name": "Neha", "marks": 76, "cgpa": "7.8", "attendance": "82%", "semester": 6},
        {"student_id": 103, "name": "Rohan", "marks": 84, "cgpa": "8.4", "attendance": "70%", "semester": 4},
        {"student_id": 104, "name": "Priya", "marks": 89, "cgpa": "8.9", "attendance": "94%", "semester": 6},
    ]
    summary = {"previewRows": rows}

    # 1. CGPA above 8
    ans = query_copilot("Show students with CGPA above 8.", dataset_summary=summary)
    assert "Found **3** matching" in ans and "Neha" not in ans, f"Unexpected CGPA > 8:\n{ans}"

    # 2. cgpa > 8 and attendance > 75
    ans = query_copilot("cgpa > 8 and attendance > 75", dataset_summary=summary)
    assert "Found **2** matching" in ans and "Aarav" in ans and "Priya" in ans and "Rohan" not in ans, f"Unexpected cgpa & att:\n{ans}"

    # 3. sort by marks ascending
    ans = query_copilot("sort by marks ascending", dataset_summary=summary)
    assert "Sorted **4** records by `marks` (ascending)" in ans
    assert ans.find("Neha") < ans.find("Aarav")

    print("✓ College domain tests passed")


def test_employee_inventory_sales_domains():
    # Employee
    emp = [
        {"emp_id": "E1", "name": "John", "salary": "$65,000", "experience": 6, "age": 34},
        {"emp_id": "E2", "name": "Sara", "salary": "$48,000", "experience": 3, "age": 27},
        {"emp_id": "E3", "name": "Raj", "salary": "$82,000", "experience": 8, "age": 39},
    ]
    ans = query_copilot("List employees earning more than 50000.", dataset_summary={"previewRows": emp})
    assert "Found **2** matching" in ans and "John" in ans and "Raj" in ans, f"Unexpected emp salary:\n{ans}"

    ans = query_copilot("salary > 50000 and experience >= 5", dataset_summary={"previewRows": emp})
    assert "Found **2** matching" in ans, f"Unexpected emp compound:\n{ans}"

    ans = query_copilot("Show employees with experience at most 5", dataset_summary={"previewRows": emp})
    assert "Found **1** matching" in ans and "Sara" in ans, f"Unexpected at most:\n{ans}"

    ans = query_copilot("Show employees with experience not equal to 6", dataset_summary={"previewRows": emp})
    assert "Found **2** matching" in ans and "John" not in ans, f"Unexpected !=:\n{ans}"

    # Inventory
    inv = [
        {"sku": "P1", "item": "Mouse", "stock": 12, "cost": 450, "quantity": 12},
        {"sku": "P2", "item": "Keyboard", "stock": 45, "cost": 1200, "quantity": 45},
        {"sku": "P3", "item": "Monitor", "stock": 8, "cost": 14000, "quantity": 8},
    ]
    ans = query_copilot("Show products with stock below 20.", dataset_summary={"previewRows": inv})
    assert "Found **2** matching" in ans and "Mouse" in ans and "Monitor" in ans, f"Unexpected stock < 20:\n{ans}"

    # Sales
    sales = [
        {"order_id": 1, "product": "Laptop", "price": 85000, "quantity": 2, "profit": 12000, "discount": 5, "sales": 170000, "order_date": "2026-01-10"},
        {"order_id": 2, "product": "Phone", "price": 40000, "quantity": 3, "profit": 7500, "discount": 10, "sales": 120000, "order_date": "2026-02-15"},
    ]
    ans = query_copilot("Total sales.", dataset_summary={"previewRows": sales})
    assert "290,000.00" in ans, f"Unexpected total sales:\n{ans}"

    ans = query_copilot("Show records with order_date after 2026-02-01", dataset_summary={"previewRows": sales})
    assert "Found **1** matching" in ans and "Phone" in ans, f"Unexpected date filter:\n{ans}"

    # Excel (.xlsx) & Boolean + Edge Operators test
    xlsx_rows = [
        {"hotel_id": "H1", "room_type": "Suite", "rate": "₹8,500", "rating": "4.8", "available": True},
        {"hotel_id": "H2", "room_type": "Deluxe", "rate": "4,200", "rating": "4.2", "available": False},
        {"hotel_id": "H3", "room_type": "Standard", "rate": "2,100", "rating": "3.9", "available": True},
    ]
    with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as xf:
        xlsx_path = xf.name
    try:
        pd.DataFrame(xlsx_rows).to_excel(xlsx_path, index=False)

        ans = query_copilot("Show rooms with rate at least 4200", file_path=xlsx_path)
        assert "Found **2** matching" in ans and "H1" in ans and "H2" in ans, f"Unexpected xlsx >=:\n{ans}"

        ans = query_copilot("Show rooms where available is true and rate < 5000", file_path=xlsx_path)
        assert "Found **1** matching" in ans and "H3" in ans, f"Unexpected bool + numeric:\n{ans}"

        ans = query_copilot("Median rate", file_path=xlsx_path)
        assert "4,200.00" in ans, f"Unexpected median:\n{ans}"

        ans = query_copilot("Minimum rate", file_path=xlsx_path)
        assert "2,100.00" in ans, f"Unexpected minimum:\n{ans}"

        ans = query_copilot("room_type is Suite or room_type is Standard", file_path=xlsx_path)
        assert "Found **2** matching" in ans and "H1" in ans and "H3" in ans, f"Unexpected OR:\n{ans}"
    finally:
        if os.path.exists(xlsx_path):
            os.remove(xlsx_path)

    print("✓ Employee, Inventory, Sales, Excel (.xlsx), Boolean, and Logical OR tests passed")


if __name__ == "__main__":
    print("==================================================")
    print("RUNNING SCHEMA-INDEPENDENT NL QUERY ENGINE SUITE")
    print("==================================================")
    test_numeric_cleaning()
    test_hospital_domain()
    test_car_rentals_domain()
    test_college_domain()
    test_employee_inventory_sales_domains()
    print("==================================================")
    print("ALL MULTI-DOMAIN NL QUERY ENGINE TESTS PASSED!")
    print("==================================================")
