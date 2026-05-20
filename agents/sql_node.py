import os
import pandas as pd
import sqlite3
from langchain_core.messages import HumanMessage
from agents.state import AgentState
from data.ingest import get_table_as_pandas
import mlflow
from utils.llm import get_llm

# =======================================================================
# PERFORMANCE FIX: ONE-TIME DATABASE SETUP
# Load data into SQLite memory ONCE on startup.
# =======================================================================
print("[sql_node] Booting up global in-memory SQLite database...")
try:
    _global_df = get_table_as_pandas("facilities_main")
    # check_same_thread=False is critical for FastAPI multithreading
    GLOBAL_CONN = sqlite3.connect(":memory:", check_same_thread=False)
    _global_df.to_sql("facilities_main", GLOBAL_CONN, if_exists="replace", index=False)
    print("[sql_node] 🚀 Global SQLite database ready!")
except Exception as e:
    print(f"[sql_node] ⚠️ Failed to load global database: {e}")
    GLOBAL_CONN = None
# =======================================================================

TABLE_SCHEMA = """
Table name: facilities_main
Columns:
  - name (STRING): Official facility name
  - address_city (STRING): City where the facility is located
  - address_stateorregion (STRING): Region of Ghana (e.g. Greater Accra, Ashanti)
  - address_country (STRING): Country (Ghana)
  - facilitytypeid (STRING): Type: hospital, clinic, pharmacy, doctor, dentist
  - operatortypeid (STRING): public or private
  - numberdoctors (INTEGER): Number of doctors
  - capacity (INTEGER): Inpatient bed capacity
  - lat (DOUBLE): Latitude
  - lng (DOUBLE): Longitude
  - specialties (STRING): Comma-separated medical specialties
  - procedure (STRING): Free-form text describing procedures offered
  - equipment (STRING): Free-form text describing equipment
  - capability (STRING): Free-form text describing capabilities
  - pk_id (STRING): Unique facility identifier
"""

SQL_SYSTEM_PROMPT = f"""
You are a SQL expert. Given a natural language question, write a valid SQL SELECT query for the following table:
{TABLE_SCHEMA}

Rules:
- Return ONLY the SQL query — no explanation, no markdown fences, no backticks
- SQLite-compatible syntax only
- Always SELECT the facility name for human readability
- LIMIT to 50 rows unless the question explicitly asks for all
- For specialty/procedure/equipment questions, use: LOWER(column) LIKE LOWER('%keyword%')
- Cast numeric columns safely: CAST(NULLIF(NULLIF(numberdoctors,'null'),'nan') AS INTEGER)
"""

def sql_node(state: AgentState) -> AgentState:
    print(">>> enter sql_node", flush=True)
    llm = get_llm(temperature=0)
    result_df = pd.DataFrame() 
    sql_query = ""

    with mlflow.start_run(run_name="sql_node", nested=True) as run:
        mlflow.log_param("query", state["query"][:250])

        # Generate SQL
        try:
            response = llm.invoke([
                {"role": "system", "content": SQL_SYSTEM_PROMPT},
                {"role": "user",   "content": f"Question: {state['query']}"},
            ])
            sql_query = response.content.strip().replace("```sql", "").replace("```", "").strip()
            mlflow.log_param("generated_sql", sql_query[:500])
        except Exception as e:
            return {
                **state,
                "sql_result": f"SQL generation failed: {e}",
                "citations": state.get("citations", []) + [{"node": "sql_node", "mlflow_run_id": run.info.run_id, "error": str(e)}],
            }

        # Execute against global SQLite
        try:
            if GLOBAL_CONN is None:
                raise Exception("Global database connection is offline.")
            
            result_df = pd.read_sql_query(sql_query, GLOBAL_CONN)
            result_md = result_df.to_markdown(index=False) if not result_df.empty else "No results found."
            mlflow.log_metric("result_row_count", len(result_df))

        except Exception as e:
            result_md = f"SQL execution failed: {e}\nGenerated query:\n```sql\n{sql_query}\n```"

        pk_ids = result_df["pk_id"].dropna().tolist() if "pk_id" in result_df.columns else []
        citation = {
            "node": "sql_node",
            "sql_query": sql_query,
            "mlflow_run_id": run.info.run_id,
            "row_count": len(result_df),
            "pk_ids_returned": pk_ids[:20], 
        }

    return {
        **state,
        "sql_result": result_md,
        "citations": state.get("citations", []) + [citation],
    }