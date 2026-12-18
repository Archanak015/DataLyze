import sys
import os
import json
import sqlite3
from pathlib import Path


def get_default_sample_db():
    base_dir = Path(__file__).resolve().parent.parent / "sample_data"
    base_dir.mkdir(parents=True, exist_ok=True)
    db_path = base_dir / "sample_ecommerce.db"
    if not db_path.exists():
        init_sample_database(str(db_path))
    return str(db_path)


def init_sample_database(db_path: str):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS customers (
        id INTEGER PRIMARY KEY,
        name TEXT,
        city TEXT,
        segment TEXT,
        loyalty_points INTEGER
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS products (
        id INTEGER PRIMARY KEY,
        product_name TEXT,
        category TEXT,
        unit_price REAL,
        unit_cost REAL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS sales_orders (
        order_id INTEGER PRIMARY KEY,
        customer_name TEXT,
        city TEXT,
        product_name TEXT,
        category TEXT,
        quantity INTEGER,
        revenue REAL,
        profit REAL,
        order_month TEXT
    );
    """)

    # Populate sample data
    cur.execute("DELETE FROM customers;")
    cur.execute("DELETE FROM products;")
    cur.execute("DELETE FROM sales_orders;")

    customers_data = [
        (1, "Aarav Sharma", "Mumbai", "Consumer", 450),
        (2, "Diya Patel", "Ahmedabad", "Corporate", 820),
        (3, "Rohan Verma", "Bengaluru", "Enterprise", 1250),
        (4, "Priya Nair", "Kochi", "Consumer", 310),
        (5, "Ananya Rao", "Hyderabad", "Corporate", 690),
        (6, "Vikram Joshi", "Pune", "Consumer", 540),
        (7, "Sneha Reddy", "Chennai", "Enterprise", 1400),
        (8, "Kabir Mehta", "Delhi", "Corporate", 910)
    ]
    cur.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?)", customers_data)

    products_data = [
        (1, "Cloud Server Pro", "Software", 450.0, 120.0),
        (2, "Analytics Suite", "Software", 320.0, 90.0),
        (3, "Ergonomic Desk", "Hardware", 250.0, 140.0),
        (4, "UltraWide Monitor", "Electronics", 380.0, 220.0),
        (5, "Noise Cancelling Headset", "Electronics", 180.0, 75.0),
        (6, "Mechanical Keyboard", "Accessories", 95.0, 40.0)
    ]
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", products_data)

    sales_orders = [
        (101, "Aarav Sharma", "Mumbai", "UltraWide Monitor", "Electronics", 2, 760.0, 320.0, "2025-01"),
        (102, "Diya Patel", "Ahmedabad", "Analytics Suite", "Software", 5, 1600.0, 1150.0, "2025-01"),
        (103, "Rohan Verma", "Bengaluru", "Cloud Server Pro", "Software", 10, 4500.0, 3300.0, "2025-01"),
        (104, "Priya Nair", "Kochi", "Noise Cancelling Headset", "Electronics", 3, 540.0, 315.0, "2025-02"),
        (105, "Ananya Rao", "Hyderabad", "Analytics Suite", "Software", 3, 960.0, 690.0, "2025-02"),
        (106, "Vikram Joshi", "Pune", "Ergonomic Desk", "Hardware", 4, 1000.0, 440.0, "2025-02"),
        (107, "Sneha Reddy", "Chennai", "Cloud Server Pro", "Software", 8, 3600.0, 2640.0, "2025-03"),
        (108, "Kabir Mehta", "Delhi", "UltraWide Monitor", "Electronics", 4, 1520.0, 640.0, "2025-03"),
        (109, "Aarav Sharma", "Mumbai", "Mechanical Keyboard", "Accessories", 6, 570.0, 330.0, "2025-03"),
        (110, "Diya Patel", "Ahmedabad", "Noise Cancelling Headset", "Electronics", 4, 720.0, 420.0, "2025-04"),
        (111, "Rohan Verma", "Bengaluru", "Ergonomic Desk", "Hardware", 6, 1500.0, 660.0, "2025-04"),
        (112, "Sneha Reddy", "Chennai", "Analytics Suite", "Software", 4, 1280.0, 920.0, "2025-04"),
        (113, "Vikram Joshi", "Pune", "UltraWide Monitor", "Electronics", 3, 1140.0, 480.0, "2025-05"),
        (114, "Kabir Mehta", "Delhi", "Cloud Server Pro", "Software", 5, 2250.0, 1650.0, "2025-05"),
        (115, "Priya Nair", "Kochi", "Mechanical Keyboard", "Accessories", 5, 475.0, 275.0, "2025-05"),
        (116, "Ananya Rao", "Hyderabad", "Ergonomic Desk", "Hardware", 2, 500.0, 220.0, "2025-06"),
        (117, "Aarav Sharma", "Mumbai", "Analytics Suite", "Software", 2, 640.0, 460.0, "2025-06"),
        (118, "Diya Patel", "Ahmedabad", "Cloud Server Pro", "Software", 4, 1800.0, 1320.0, "2025-06"),
        (119, "Sneha Reddy", "Chennai", "Noise Cancelling Headset", "Electronics", 8, 1440.0, 840.0, "2025-06"),
        (120, "Kabir Mehta", "Delhi", "Mechanical Keyboard", "Accessories", 10, 950.0, 550.0, "2025-06")
    ]
    cur.executemany("INSERT INTO sales_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", sales_orders)

    conn.commit()
    conn.close()


def query_sqlite(db_path: str, sql_query: str, limit: int = 1000):
    if not db_path or db_path.strip().lower() in ["sample", "sample_ecommerce", "default"]:
        db_path = get_default_sample_db()

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    cur.execute(sql_query)
    rows = cur.fetchmany(limit)
    column_names = [d[0] for d in cur.description] if cur.description else []

    results = [dict(row) for row in rows]
    conn.close()

    return {
        "success": True,
        "dbPath": db_path,
        "columns": column_names,
        "rowCount": len(results),
        "data": results
    }


def list_sqlite_tables(db_path: str):
    if not db_path or db_path.strip().lower() in ["sample", "sample_ecommerce", "default"]:
        db_path = get_default_sample_db()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%';")
    tables = [r[0] for r in cur.fetchall()]
    conn.close()

    return {
        "success": True,
        "dbPath": db_path,
        "tables": tables
    }


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "list_tables"
    db_param = sys.argv[2] if len(sys.argv) > 2 else "sample"

    try:
        if action == "init_sample":
            p = get_default_sample_db()
            print(json.dumps({"success": True, "dbPath": p}))
        elif action == "list_tables":
            res = list_sqlite_tables(db_param)
            print(json.dumps(res))
        elif action == "query":
            query = sys.argv[3] if len(sys.argv) > 3 else "SELECT * FROM sales_orders LIMIT 50"
            limit = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
            res = query_sqlite(db_param, query, limit=limit)
            print(json.dumps(res, default=str))
        else:
            print(json.dumps({"success": False, "error": f"Unknown action: {action}"}))
    except Exception as e:
        print(json.dumps({"success": False, "error": str(e)}))
