"""
Phase 5: Natural Language to SQL (NL2SQL) & LangChain SQL Agent Platform.
"""

from .agent import DataLyzeSQLDatabase, SQLAgent, SQLDatabaseToolkit, ask_nl2sql
from .connections import (
    delete_connection,
    execute_sql_on_connection,
    get_connection,
    list_connections,
    save_connection,
    test_connection_profile,
)
from .explainer import explain_sql_query
from .optimizer import analyze_query_performance
from .schema_intel import inspect_database_schema, retrieve_relevant_tables
from .security import validate_sql_query
from .visualizer import recommend_visualizations

__all__ = [
    "DataLyzeSQLDatabase",
    "SQLDatabaseToolkit",
    "SQLAgent",
    "ask_nl2sql",
    "validate_sql_query",
    "inspect_database_schema",
    "retrieve_relevant_tables",
    "analyze_query_performance",
    "explain_sql_query",
    "recommend_visualizations",
    "list_connections",
    "get_connection",
    "save_connection",
    "delete_connection",
    "test_connection_profile",
    "execute_sql_on_connection",
]
