import pandas as pd
from pathlib import Path

from mcp.server import MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse

mcp = MCPServer("DataLyze MCP Server")


def load_dataset(file_path: str) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")
    ext = path.suffix.lower()
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    elif ext == ".json":
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return pd.json_normalize(data)
        if isinstance(data, dict):
            for key in ["data", "records", "items", "results"]:
                if key in data and isinstance(data[key], list):
                    return pd.json_normalize(data[key])
            return pd.json_normalize([data])
        return pd.read_json(path)
    else:
        return pd.read_csv(path)


load_csv = load_dataset


@mcp.tool()
def profile_dataset(file_path: str):
    try:
        df = load_csv(file_path)
        return {
            "success": True,
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": df.columns.tolist(),
            "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
            "categorical_columns": df.select_dtypes(exclude="number").columns.tolist(),
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum())
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def statistical_analysis(file_path: str):
    try:
        df = load_csv(file_path)
        numeric = df.select_dtypes(include="number")
        desc = numeric.describe().round(4).replace({float('nan'): None}).to_dict()
        return {
            "success": True,
            "statistics": desc
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def correlation_analysis(file_path: str):
    try:
        df = load_csv(file_path)
        numeric = df.select_dtypes(include="number")
        corr = (
            numeric.corr().round(4).replace({float('nan'): None}).to_dict()
            if numeric.shape[1] >= 2 else {}
        )
        return {
            "success": True,
            "correlation_matrix": corr
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def anomaly_detection(file_path: str):
    try:
        df = load_csv(file_path)
        numeric = df.select_dtypes(include="number")
        bounds = {}
        total = 0

        for column in numeric.columns:
            q1 = numeric[column].quantile(0.25)
            q3 = numeric[column].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            mask = (
                (numeric[column] < lower) |
                (numeric[column] > upper)
            )
            count = int(mask.sum())
            total += count

            anomaly_values = numeric.loc[mask, column].tolist()[:5]

            bounds[column] = {
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "anomaly_count": count,
                "anomaly_values": [float(v) for v in anomaly_values]
            }

        return {
            "success": True,
            "method": "IQR",
            "total_anomalies": total,
            "bounds": bounds
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def visualization_data(file_path: str, chart_type: str = "auto"):
    try:
        df = load_csv(file_path)
        numeric = df.select_dtypes(include="number")

        if numeric.shape[1] >= 2:
            x = numeric.columns[0]
            y = numeric.columns[1]
            return {
                "success": True,
                "chart_type": "scatter",
                "x_column": x,
                "y_column": y,
                "data": df[[x, y]].to_dict(orient="records")
            }

        if numeric.shape[1] == 1:
            column = numeric.columns[0]
            return {
                "success": True,
                "chart_type": "histogram",
                "column": column,
                "data": df[[column]].to_dict(orient="records")
            }

        return {
            "success": False,
            "error": "No numeric columns available for visualization."
        }

    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def ml_preprocess_preview(file_path: str):
    try:
        from ml.runner import execute_action
        return execute_action("preview", {"filePath": file_path})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def ml_train_model(
    file_path: str,
    task_type: str = "regression",
    target_column: str = "",
    date_column: str = "",
):
    try:
        from ml.runner import execute_action
        return execute_action(
            "train",
            {
                "filePath": file_path,
                "taskType": task_type,
                "targetColumn": target_column or None,
                "dateColumn": date_column or None,
            },
        )
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def ml_predict(model_id: str, records: list):
    try:
        from ml.runner import execute_action
        return execute_action("predict", {"modelId": model_id, "records": records})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def dl_train_model(
    task_type: str = "nn_regression",
    file_path: str = "",
    target_column: str = "",
    text_column: str = "",
    epochs: int = 20,
):
    try:
        from dl.runner import execute_dl_action
        return execute_dl_action(
            "train",
            {
                "taskType": task_type,
                "filePath": file_path or None,
                "targetColumn": target_column or None,
                "textColumn": text_column or None,
                "epochs": epochs,
            },
        )
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def dl_predict(model_id: str, records: list):
    try:
        from dl.runner import execute_dl_action
        return execute_dl_action("predict", {"modelId": model_id, "records": records})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def dl_sentiment_batch(texts: list, mode: str = "multiclass"):
    try:
        from dl.runner import execute_dl_action
        return execute_dl_action("sentiment_batch", {"texts": texts, "mode": mode})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def llm_summarize_dataset(file_path: str, provider: str = "", model: str = ""):
    try:
        from llm.runner import execute_llm_action
        return execute_llm_action(
            "summarize",
            {"filePath": file_path, "provider": provider or None, "model": model or None},
        )
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def llm_explain_chart(file_path: str, chart_type: str = "bar", x_column: str = "", y_column: str = ""):
    try:
        from llm.runner import execute_llm_action
        return execute_llm_action(
            "explain_chart",
            {
                "filePath": file_path,
                "chartType": chart_type,
                "xColumn": x_column or None,
                "yColumn": y_column or None,
            },
        )
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def llm_chat(question: str, file_path: str = "", session_id: str = "default"):
    try:
        from llm.runner import execute_llm_action
        return execute_llm_action(
            "chat",
            {"question": question, "filePath": file_path or None, "sessionId": session_id},
        )
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def nl2sql_ask(question: str, connection_id: str = "sample_ecommerce", session_id: str = "default"):
    try:
        from nl2sql.runner import execute_nl2sql_action
        return execute_nl2sql_action(
            "ask",
            {"question": question, "connectionId": connection_id, "sessionId": session_id},
        )
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def nl2sql_inspect_schema(connection_id: str = "sample_ecommerce"):
    try:
        from nl2sql.runner import execute_nl2sql_action
        return execute_nl2sql_action("schema", {"connectionId": connection_id})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def nl2sql_explain_sql(sql: str, connection_id: str = "sample_ecommerce"):
    try:
        from nl2sql.runner import execute_nl2sql_action
        return execute_nl2sql_action("explain", {"sql": sql, "connectionId": connection_id})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def rag_search_documents(query: str, collection: str = "default", top_k: int = 5):
    try:
        from rag.runner import execute_rag_action
        return execute_rag_action("search", {"query": query, "collection": collection, "topK": top_k})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def rag_chat_documents(question: str, collection: str = "default", top_k: int = 5):
    try:
        from rag.runner import execute_rag_action
        return execute_rag_action("chat", {"question": question, "collection": collection, "topK": top_k})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def rag_analyze_document(doc_id: str):
    try:
        from rag.runner import execute_rag_action
        return execute_rag_action("intelligence", {"docId": doc_id})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def agents_list():
    try:
        from multi_agent.runner import execute_multi_agent_action
        return execute_multi_agent_action("registry", {})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def agents_run_workflow(goal: str = "Analyze this sales dataset.", framework: str = "langgraph"):
    try:
        from multi_agent.runner import execute_multi_agent_action
        return execute_multi_agent_action("run", {"goal": goal, "framework": framework})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def agents_workflow_status(workflow_id: str):
    try:
        from multi_agent.runner import execute_multi_agent_action
        return execute_multi_agent_action("status", {"workflowId": workflow_id})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def research_explain_model(target_column: str = "", row_index: int = 0):
    try:
        from research.runner import execute_research_action
        return execute_research_action("xai_explain", {"targetColumn": target_column or None, "rowIndex": row_index})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def research_check_hallucination(answer: str, contexts_json: str = "[]"):
    try:
        from research.runner import execute_research_action
        ctxs = json.loads(contexts_json)
        return execute_research_action("hallucination_check", {"answer": answer, "contexts": ctxs})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def research_evaluate_rag(collection: str = ""):
    try:
        from research.runner import execute_research_action
        return execute_research_action("rag_eval", {"collection": collection or None})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.tool()
def research_safety_check(text: str):
    try:
        from research.runner import execute_research_action
        return execute_research_action("safety_audit", {"text": text})
    except Exception as e:
        return {"success": False, "error": str(e)}


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request):
    return JSONResponse({
        "success": True,
        "message": "DataLyze MCP server is running",
        "tools": [
            "profile_dataset",
            "statistical_analysis",
            "correlation_analysis",
            "anomaly_detection",
            "visualization_data",
            "ml_preprocess_preview",
            "ml_train_model",
            "ml_predict",
            "dl_train_model",
            "dl_predict",
            "dl_sentiment_batch",
            "llm_summarize_dataset",
            "llm_explain_chart",
            "llm_chat",
            "nl2sql_ask",
            "nl2sql_inspect_schema",
            "nl2sql_explain_sql",
            "rag_search_documents",
            "rag_chat_documents",
            "rag_analyze_document",
            "agents_list",
            "agents_run_workflow",
            "agents_workflow_status",
            "research_explain_model",
            "research_check_hallucination",
            "research_evaluate_rag",
            "research_safety_check"
        ]
    })


app = mcp.streamable_http_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
