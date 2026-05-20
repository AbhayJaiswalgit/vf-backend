# # agents/state.py
# """
# Typed state that flows through the entire LangGraph graph.
# Every node reads from and writes to this state object.
# """

# from typing import TypedDict, List, Optional, Any, Dict

# class AgentState(TypedDict):
#     # Input
#     query: str                          # Raw user question
#     intent: Optional[str]               # Classified intent (sql/vector/anomaly/geo/idp/multi)

#     # Intermediate results (each node writes its own slot)
#     sql_result: Optional[str]           # Tabular query result as markdown string
#     vector_result: Optional[List[Dict]] # Semantic search hits
#     anomaly_result: Optional[List[Dict]]# Anomaly detection findings
#     geo_result: Optional[str]           # HTML string of Folium map
#     idp_result: Optional[Dict]          # Structured extraction from IDP agent

#     # Citations (appended by each node)
#     citations: List[Dict[str, Any]]     # [{node, pk_id, source_text, mlflow_run_id}]

#     # Final output
#     final_answer: Optional[str]         # Human-readable answer text
#     map_html: Optional[str]             # Folium map HTML (if geo query)
#     anomaly_report: Optional[str]       # Formatted anomaly report markdown
#     gap_table: Optional[str]            # Gap analysis markdown table

#     # Error handling
#     error: Optional[str]
#     retry_count: int


# agents/state.py
"""
Typed state that flows through the entire LangGraph graph.
Extended to support a TRUE supervisor loop (ReAct-style), not one-shot routing.

Key additions vs original:
  - completed_nodes: tracks which agents have already run (prevents re-execution)
  - next_action: supervisor writes this EACH LOOP to tell the graph where to go next
  - reasoning_trace: full LLM reasoning log per step (hackathon differentiator)
  - confidence: supervisor's confidence in its own decision (enables self-reflection)
  - node_errors: per-node error dict so supervisor can route around failures
  - loop_count: hard cap against infinite loops
"""

from typing import TypedDict, List, Optional, Any, Dict


class AgentState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────────────────
    query: str                           # Raw user question

    # ── Supervisor Loop Control ────────────────────────────────────────────────
    intent: Optional[str]                # Original classified intent (sql/vector/anomaly/geo/idp/multi)
    next_action: Optional[str]           # What supervisor decides to do NEXT this iteration
    #   values: "sql" | "vector" | "anomaly" | "geo" | "idp" | "synthesize" | "reflect" | "end"
    completed_nodes: List[str]           # Nodes already run this query (avoids re-running)
    loop_count: int                      # Hard-stop counter — supervisor will END after MAX_LOOPS
    confidence: Optional[float]          # Supervisor's confidence in current answer (0.0–1.0)

    # ── Intermediate Results (each node writes its own slot) ───────────────────
    sql_result: Optional[str]            # Tabular query result as markdown string
    vector_result: Optional[List[Dict]]  # Semantic search hits
    anomaly_result: Optional[List[Dict]] # Anomaly detection findings
    geo_result: Optional[str]            # HTML string of Folium map
    idp_result: Optional[Dict]           # Structured extraction from IDP agent

    # ── Observability & Citations ──────────────────────────────────────────────
    citations: List[Dict[str, Any]]      # [{node, pk_id, source_text, mlflow_run_id, reasoning}]
    reasoning_trace: List[str]           # Full supervisor reasoning log: ["Step 1: ran sql because...", ...]
    node_errors: Dict[str, str]          # {node_name: error_message} — supervisor routes around these

    # ── Final Output ───────────────────────────────────────────────────────────
    final_answer: Optional[str]          # Human-readable synthesised answer
    map_html: Optional[str]              # Folium map HTML (if geo query)
    anomaly_report: Optional[str]        # Formatted anomaly report markdown
    gap_table: Optional[str]             # Gap analysis markdown table
    reflection_notes: Optional[str]      # Self-reflection output (stretch goal)

    # ── Error Handling ─────────────────────────────────────────────────────────
    error: Optional[str]
    retry_count: int