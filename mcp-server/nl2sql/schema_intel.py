"""
Schema Intelligence:
- Introspects SQLite, PostgreSQL, MySQL, and MongoDB schemas
- Detects Primary Keys & Foreign Keys
- Infers semantic relationships across tables
- Generates schema summaries & vector embeddings (TF-IDF) for semantic table retrieval
"""

from __future__ import annotations

import os
import re
import sqlite3
from typing import Any, Dict, List, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .connections import get_connection
from utils.sql_runner import get_default_sample_db


def _redact_sample_row(row: Dict[str, Any]) -> Dict[str, Any]:
    sensitive_tokens = ("password", "secret", "token", "api_key", "hash", "ssn")
    cleaned: Dict[str, Any] = {}
    for k, v in row.items():
        if any(tok in str(k).lower() for tok in sensitive_tokens):
            cleaned[k] = "[REDACTED]"
        else:
            cleaned[k] = v
    return cleaned


def _infer_relationships(tables: List[Dict[str, Any]], explicit_fks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Combines declared database foreign keys with heuristic entity/name matching
    (e.g. `customer_id -> customers.id`, `customer_name -> customers.name`).
    """
    relationships: List[Dict[str, Any]] = list(explicit_fks)
    seen = {
        (r["from_table"], r["from_column"], r["to_table"], r["to_column"])
        for r in relationships
    }

    table_by_name = {t["name"].lower(): t for t in tables}

    for src in tables:
        src_name = src["name"]
        for col in src["columns"]:
            c_name = col["name"]
            c_low = c_name.lower()

            # Pattern 1: <entity>_id -> <entity|entities>.id
            if c_low.endswith("_id") and len(c_low) > 3:
                stem = c_low[:-3]
                for candidate in (stem, f"{stem}s", f"{stem}es"):
                    if candidate in table_by_name and candidate != src_name.lower():
                        tgt = table_by_name[candidate]
                        tgt_pks = [tc["name"] for tc in tgt["columns"] if tc.get("primary_key")] or [
                            tc["name"] for tc in tgt["columns"] if tc["name"].lower() in {"id", f"{stem}_id"}
                        ]
                        if tgt_pks:
                            key = (src_name, c_name, tgt["name"], tgt_pks[0])
                            if key not in seen:
                                seen.add(key)
                                relationships.append({
                                    "from_table": src_name,
                                    "from_column": c_name,
                                    "to_table": tgt["name"],
                                    "to_column": tgt_pks[0],
                                    "type": "inferred_fk",
                                    "confidence": 0.9,
                                })

            # Pattern 2: <entity>_name -> <entity|entities>.name or <entity|entities>.<entity>_name
            if c_low.endswith("_name") and len(c_low) > 5:
                stem = c_low[:-5]
                for candidate in (stem, f"{stem}s"):
                    if candidate in table_by_name and candidate != src_name.lower():
                        tgt = table_by_name[candidate]
                        tgt_cols = {tc["name"].lower(): tc["name"] for tc in tgt["columns"]}
                        match_col = tgt_cols.get(c_low) or tgt_cols.get("name")
                        if match_col:
                            key = (src_name, c_name, tgt["name"], match_col)
                            if key not in seen:
                                seen.add(key)
                                relationships.append({
                                    "from_table": src_name,
                                    "from_column": c_name,
                                    "to_table": tgt["name"],
                                    "to_column": match_col,
                                    "type": "inferred_name_join",
                                    "confidence": 0.85,
                                })

    # Pattern 3: Shared exact non-trivial dimension names (e.g. `product_name`, `city`, `category`)
    shared_candidates: Dict[str, List[str]] = {}
    ignore_generic = {"id", "name", "created_at", "updated_at", "status", "type", "value"}
    for t in tables:
        for col in t["columns"]:
            c_low = col["name"].lower()
            if c_low in ignore_generic:
                continue
            shared_candidates.setdefault(c_low, []).append(f"{t['name']}.{col['name']}")

    # Only add dimension link when one side is likely a lookup table (fewer rows or has PK)
    for col_low, refs in shared_candidates.items():
        if len(refs) == 2:
            t1, c1 = refs[0].split(".", 1)
            t2, c2 = refs[1].split(".", 1)
            key_fwd = (t1, c1, t2, c2)
            key_rev = (t2, c2, t1, c1)
            if key_fwd not in seen and key_rev not in seen and (
                col_low in {"product_name", "customer_name", "category", "department", "city"}
                or col_low.endswith("_code")
            ):
                seen.add(key_fwd)
                relationships.append({
                    "from_table": t1,
                    "from_column": c1,
                    "to_table": t2,
                    "to_column": c2,
                    "type": "inferred_shared_key",
                    "confidence": 0.72,
                })

    return relationships


def _inspect_sqlite(connection: Dict[str, Any]) -> Dict[str, Any]:
    db_path = connection.get("path") or get_default_sample_db()
    if str(db_path).lower() in {"sample", "sample_ecommerce", "default"}:
        db_path = get_default_sample_db()
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    try:
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;")
        table_names = [r[0] for r in cur.fetchall()]

        tables: List[Dict[str, Any]] = []
        explicit_fks: List[Dict[str, Any]] = []

        for tname in table_names:
            cur.execute(f'PRAGMA table_info("{tname}");')
            cols = [
                {
                    "name": row["name"],
                    "type": row["type"] or "TEXT",
                    "nullable": not bool(row["notnull"]),
                    "primary_key": bool(row["pk"]),
                }
                for row in cur.fetchall()
            ]

            cur.execute(f'PRAGMA foreign_key_list("{tname}");')
            for fk in cur.fetchall():
                explicit_fks.append({
                    "from_table": tname,
                    "from_column": fk["from"],
                    "to_table": fk["table"],
                    "to_column": fk["to"],
                    "type": "declared_fk",
                    "confidence": 1.0,
                })

            cur.execute(f'SELECT COUNT(*) AS cnt FROM "{tname}";')
            row_count = int(cur.fetchone()["cnt"])
            cur.execute(f'SELECT * FROM "{tname}" LIMIT 3;')
            samples = [_redact_sample_row(dict(r)) for r in cur.fetchall()]

            tables.append({
                "name": tname,
                "row_count": row_count,
                "columns": cols,
                "primary_keys": [c["name"] for c in cols if c["primary_key"]],
                "sample_rows": samples,
            })
    finally:
        conn.close()

    relationships = _infer_relationships(tables, explicit_fks)
    return {"dialect": "sqlite", "tables": tables, "relationships": relationships}


def _inspect_postgres(connection: Dict[str, Any]) -> Dict[str, Any]:
    import psycopg2

    conn = psycopg2.connect(
        host=connection.get("host") or "127.0.0.1",
        port=int(connection.get("port") or 5432),
        user=connection.get("user") or "postgres",
        password=connection.get("password") or "",
        dbname=connection.get("database") or "postgres",
        connect_timeout=5,
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name, column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = 'public'
                ORDER BY table_name, ordinal_position;
                """
            )
            col_rows = cur.fetchall()

            cur.execute(
                """
                SELECT tc.table_name, kcu.column_name, tc.constraint_type,
                       ccu.table_name AS foreign_table, ccu.column_name AS foreign_column
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                  ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
                LEFT JOIN information_schema.constraint_column_usage ccu
                  ON tc.constraint_name = ccu.constraint_name AND tc.table_schema = ccu.table_schema
                WHERE tc.table_schema = 'public' AND tc.constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY');
                """
            )
            key_rows = cur.fetchall()
    finally:
        conn.close()

    pk_set = {(r[0], r[1]) for r in key_rows if r[2] == "PRIMARY KEY"}
    explicit_fks = [
        {
            "from_table": r[0],
            "from_column": r[1],
            "to_table": r[3],
            "to_column": r[4],
            "type": "declared_fk",
            "confidence": 1.0,
        }
        for r in key_rows
        if r[2] == "FOREIGN KEY" and r[3] and r[4]
    ]

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for tname, cname, dtype, is_null in col_rows:
        grouped.setdefault(tname, []).append({
            "name": cname,
            "type": dtype,
            "nullable": is_null == "YES",
            "primary_key": (tname, cname) in pk_set,
        })

    tables = [
        {
            "name": tname,
            "row_count": None,
            "columns": cols,
            "primary_keys": [c["name"] for c in cols if c["primary_key"]],
            "sample_rows": [],
        }
        for tname, cols in grouped.items()
    ]
    return {
        "dialect": "postgres",
        "tables": tables,
        "relationships": _infer_relationships(tables, explicit_fks),
    }


def _inspect_mysql(connection: Dict[str, Any]) -> Dict[str, Any]:
    import mysql.connector

    db_name = connection.get("database") or ""
    conn = mysql.connector.connect(
        host=connection.get("host") or "127.0.0.1",
        port=int(connection.get("port") or 3306),
        user=connection.get("user") or "root",
        password=connection.get("password") or "",
        database=db_name,
        connection_timeout=5,
    )
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_KEY
            FROM information_schema.COLUMNS
            WHERE TABLE_SCHEMA = %s
            ORDER BY TABLE_NAME, ORDINAL_POSITION;
            """,
            (db_name,),
        )
        col_rows = cur.fetchall()
        cur.execute(
            """
            SELECT TABLE_NAME, COLUMN_NAME, REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME
            FROM information_schema.KEY_COLUMN_USAGE
            WHERE TABLE_SCHEMA = %s AND REFERENCED_TABLE_NAME IS NOT NULL;
            """,
            (db_name,),
        )
        fk_rows = cur.fetchall()
    finally:
        conn.close()

    explicit_fks = [
        {
            "from_table": r[0],
            "from_column": r[1],
            "to_table": r[2],
            "to_column": r[3],
            "type": "declared_fk",
            "confidence": 1.0,
        }
        for r in fk_rows
    ]
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for tname, cname, dtype, is_null, ckey in col_rows:
        grouped.setdefault(tname, []).append({
            "name": cname,
            "type": dtype,
            "nullable": is_null == "YES",
            "primary_key": ckey == "PRI",
        })
    tables = [
        {
            "name": tname,
            "row_count": None,
            "columns": cols,
            "primary_keys": [c["name"] for c in cols if c["primary_key"]],
            "sample_rows": [],
        }
        for tname, cols in grouped.items()
    ]
    return {
        "dialect": "mysql",
        "tables": tables,
        "relationships": _infer_relationships(tables, explicit_fks),
    }


def _inspect_mongodb(connection: Dict[str, Any]) -> Dict[str, Any]:
    from pymongo import MongoClient

    uri = connection.get("uri") or os.getenv("MONGODB_URI") or "mongodb://127.0.0.1:27017"
    db_name = connection.get("database") or "datalyze"
    client = MongoClient(uri, serverSelectionTimeoutMS=4000)
    try:
        db = client[db_name]
        tables: List[Dict[str, Any]] = []
        for col_name in sorted(db.list_collection_names()):
            samples_raw = list(db[col_name].find({}, limit=5))
            field_types: Dict[str, str] = {}
            samples = []
            for doc in samples_raw:
                clean_doc = {k: (str(v) if k == "_id" else v) for k, v in doc.items()}
                samples.append(_redact_sample_row(clean_doc))
                for k, v in doc.items():
                    field_types.setdefault(k, type(v).__name__)
            cols = [
                {
                    "name": k,
                    "type": t,
                    "nullable": k != "_id",
                    "primary_key": k == "_id",
                }
                for k, t in field_types.items()
            ]
            tables.append({
                "name": col_name,
                "row_count": db[col_name].estimated_document_count(),
                "columns": cols,
                "primary_keys": ["_id"] if "_id" in field_types else [],
                "sample_rows": samples[:3],
            })
    finally:
        client.close()

    return {
        "dialect": "mongodb",
        "tables": tables,
        "relationships": _infer_relationships(tables, []),
    }


def inspect_database_schema(
    connection_id: Optional[str] = None,
    inline_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Discovers tables, columns, primary/foreign keys, inferred relationships,
    summary text, and TF-IDF schema embeddings.
    """
    conn = get_connection(connection_id, inline_config)
    dialect = str(conn.get("type") or "sqlite").lower()

    if dialect == "sqlite":
        raw = _inspect_sqlite(conn)
    elif dialect == "postgres":
        raw = _inspect_postgres(conn)
    elif dialect == "mysql":
        raw = _inspect_mysql(conn)
    elif dialect == "mongodb":
        raw = _inspect_mongodb(conn)
    else:
        raise ValueError(f"Unsupported schema dialect: {dialect}")

    tables = raw["tables"]
    relationships = raw["relationships"]

    summary_lines = [f"Database `{conn.get('name', conn.get('id'))}` ({dialect}) — {len(tables)} tables:"]
    embedding_docs: List[str] = []
    for t in tables:
        col_str = ", ".join(
            f"{c['name']} ({c['type']}{', PK' if c['primary_key'] else ''})"
            for c in t["columns"]
        )
        rc = f" [{t['row_count']} rows]" if t.get("row_count") is not None else ""
        summary_lines.append(f"- Table `{t['name']}`{rc}: {col_str}")
        doc_text = f"{t['name']} " + " ".join(
            re.sub(r"[_\-.]+", " ", f"{c['name']} {c['type']}") for c in t["columns"]
        )
        embedding_docs.append(doc_text)

    if relationships:
        summary_lines.append("Detected / Inferred Relationships:")
        for rel in relationships:
            summary_lines.append(
                f"- `{rel['from_table']}.{rel['from_column']}` -> `{rel['to_table']}.{rel['to_column']}` ({rel['type']})"
            )

    # Lightweight TF-IDF schema index metadata
    embedding_vocab_size = 0
    if embedding_docs:
        vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        matrix = vec.fit_transform(embedding_docs)
        embedding_vocab_size = int(matrix.shape[1])

    return {
        "success": True,
        "connection_id": conn.get("id"),
        "connection_name": conn.get("name"),
        "dialect": dialect,
        "table_count": len(tables),
        "tables": tables,
        "relationships": relationships,
        "summary_text": "\n".join(summary_lines),
        "schema_embedding_index": {
            "vectorizer": "tfidf_ngram_1_2",
            "table_vectors": len(embedding_docs),
            "vocab_dimensions": embedding_vocab_size,
        },
    }


def retrieve_relevant_tables(
    question: str,
    schema_info: Dict[str, Any],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Uses TF-IDF cosine similarity over table & column embeddings to rank the
    most relevant tables for a natural-language question, automatically pulling in
    FK-connected tables for multi-table joins.
    """
    tables = schema_info.get("tables") or []
    if not tables:
        return []

    docs = [
        f"{t['name']} " + " ".join(re.sub(r"[_\-.]+", " ", f"{c['name']} {c['type']}") for c in t["columns"])
        for t in tables
    ]
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    tfidf = vec.fit_transform(docs + [re.sub(r"[_\-.]+", " ", str(question or ""))])
    sims = cosine_similarity(tfidf[-1], tfidf[:-1]).flatten()

    ranked_indices = sorted(range(len(tables)), key=lambda i: sims[i], reverse=True)
    chosen_names = []
    scored = []
    for idx in ranked_indices[:top_k]:
        t = tables[idx]
        chosen_names.append(t["name"])
        scored.append({"table": t["name"], "score": round(float(sims[idx]), 4)})

    # Expand 1-hop related tables so join keys remain available
    rels = schema_info.get("relationships") or []
    for rel in rels:
        if rel["from_table"] in chosen_names and rel["to_table"] not in chosen_names:
            chosen_names.append(rel["to_table"])
            scored.append({"table": rel["to_table"], "score": 0.25, "linked_via": rel["from_table"]})
        elif rel["to_table"] in chosen_names and rel["from_table"] not in chosen_names:
            chosen_names.append(rel["from_table"])
            scored.append({"table": rel["from_table"], "score": 0.25, "linked_via": rel["to_table"]})

    return scored[: max(top_k, len(chosen_names))]
