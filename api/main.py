# # api/main.py
# """
# FastAPI app exposing the LangGraph agent as REST endpoints.
# Run from Databricks notebook: uvicorn api.main:app --host 0.0.0.0 --port 8000
# """

# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel
# from typing import Optional, List, Dict, Any
# from agents.graph import run_agent
# import traceback

# app = FastAPI(
#     title="VF Healthcare Intelligence Agent",
#     description="Agentic AI for medical facility analysis — Databricks Hackathon",
#     version="1.0.0",
# )

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # Tighten in production
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # --- Request / Response Models ---

# class QueryRequest(BaseModel):
#     query: str
#     include_map: bool = True
#     include_citations: bool = True

# class CitationItem(BaseModel):
#     node: str
#     mlflow_run_id: Optional[str]
#     details: Optional[Dict[str, Any]]

# class QueryResponse(BaseModel):
#     query: str
#     intent: Optional[str]
#     final_answer: Optional[str]
#     anomaly_report: Optional[str]
#     map_html: Optional[str]          # Full Folium HTML — frontend renders in iframe
#     gap_table: Optional[str]
#     citations: List[Dict[str, Any]]
#     error: Optional[str]

# # --- Endpoints ---

# @app.get("/health")
# def health_check():
#     return {"status": "ok", "service": "VF Healthcare Intelligence Agent"}


# @app.post("/query", response_model=QueryResponse)
# def query_agent(request: QueryRequest):
#     """
#     Main endpoint. Accepts natural language query, returns structured analysis.
#     """
#     try:
#         result = run_agent(request.query)

#         return QueryResponse(
#             query=request.query,
#             intent=result.get("intent"),
#             final_answer=result.get("final_answer"),
#             anomaly_report=result.get("anomaly_report"),
#             map_html=result.get("map_html") if request.include_map else None,
#             gap_table=result.get("gap_table"),
#             citations=result.get("citations", []) if request.include_citations else [],
#             error=result.get("error"),
#         )

#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Agent error: {traceback.format_exc()}")


# @app.get("/facilities/summary")
# def facilities_summary():
#     """Quick stats about the dataset — useful for dashboard."""
#     from data.ingest import get_table_as_pandas
#     import pandas as pd

#     df = get_table_as_pandas()
#     return {
#         "total_facilities": len(df),
#         "regions": df["address_stateorregion"].nunique(),
#         "facility_types": df["facilitytypeid"].value_counts().to_dict(),
#         "avg_bed_capacity": float(df["capacity"].mean()) if "capacity" in df else None,
#         "facilities_with_coordinates": int(df[["lat","lng"]].dropna().shape[0]),
#     }


# @app.get("/anomalies/top")
# def top_anomalies(limit: int = 10):
#     """Pre-computed top anomalies — fast response for dashboard."""
#     from data.ingest import get_table_as_pandas
#     from agents.anomaly_node import compute_anomaly_scores

#     df = get_table_as_pandas()
#     anomaly_df = compute_anomaly_scores(df)
#     top = anomaly_df[anomaly_df["anomaly_score"] > 0].head(limit)
#     return top.to_dict("records")


# api/main.py
"""
FastAPI app exposing the LangGraph ReAct agent as REST endpoints.

New vs original:
  - QueryResponse includes reasoning_trace and node_errors (judge transparency)
  - /health shows loop config
  - /debug/trace endpoint for step-by-step walkthrough during demo
"""

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from agents.graph import run_agent
import traceback

app = FastAPI(
    title="VF Healthcare Intelligence Agent",
    description="ReAct-style multi-agent AI for medical facility analysis — Databricks Hackathon",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Models ──────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    include_map: bool = True
    include_citations: bool = True

class QueryResponse(BaseModel):
    query: str
    intent: Optional[str]
    final_answer: Optional[str]
    anomaly_report: Optional[str]
    map_html: Optional[str]
    gap_table: Optional[str]
    citations: List[Dict[str, Any]]
    # New: loop observability
    reasoning_trace: List[str]
    loop_count: int
    node_errors: Dict[str, str]
    error: Optional[str]


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "VF Healthcare Intelligence Agent v2 (ReAct Loop)",
        "max_loops": 6,
    }


@app.post("/query", response_model=QueryResponse)
def query_agent(request: QueryRequest):
    """
    Main endpoint. Accepts natural language query, runs the full ReAct agent loop,
    returns structured analysis with full reasoning trace.
    """
    try:
        result = run_agent(request.query)

        return QueryResponse(
            query=request.query,
            intent=result.get("intent"),
            final_answer=result.get("final_answer"),
            anomaly_report=result.get("anomaly_report"),
            map_html=result.get("map_html") if request.include_map else None,
            gap_table=result.get("gap_table"),
            citations=result.get("citations", []) if request.include_citations else [],
            reasoning_trace=result.get("reasoning_trace", []),
            loop_count=result.get("loop_count", 0),
            node_errors=result.get("node_errors", {}),
            error=result.get("error"),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {traceback.format_exc()}")


@app.get("/facilities/summary")
def facilities_summary():
    """Quick stats about the dataset — dashboard widget."""
    from data.ingest import get_table_as_pandas
    df = get_table_as_pandas()
    return {
        "total_facilities": len(df),
        "regions": df["address_stateorregion"].nunique(),
        "facility_types": df["facilitytypeid"].value_counts().to_dict(),
        "avg_bed_capacity": float(df["capacity"].mean()) if "capacity" in df else None,
        "facilities_with_coordinates": int(df[["lat","lng"]].dropna().shape[0]),
    }


@app.get("/anomalies/top")
def top_anomalies(limit: int = 10):
    """Pre-computed top anomalies — fast for dashboard."""
    from data.ingest import get_table_as_pandas
    from agents.anomaly_node import compute_anomaly_scores
    df = get_table_as_pandas()
    anomaly_df = compute_anomaly_scores(df)
    top = anomaly_df[anomaly_df["anomaly_score"] > 0].head(limit)
    return top.to_dict("records")


@app.get("/debug/trace")
def debug_trace(query: str):
    """
    Runs the agent and returns ONLY the reasoning trace — useful for demo walkthroughs.
    Shows judges exactly how the supervisor thinks step by step.
    """
    try:
        result = run_agent(query)
        return {
            "query": query,
            "loop_count": result.get("loop_count", 0),
            "nodes_executed": result.get("completed_nodes", []),
            "reasoning_trace": result.get("reasoning_trace", []),
            "node_errors": result.get("node_errors", {}),
            "confidence_final": result.get("confidence"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))