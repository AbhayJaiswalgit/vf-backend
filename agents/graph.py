# # agents/graph.py
# """
# The central LangGraph StateGraph wiring all nodes together.
# This is the "brain" of the entire system.
# """

# from langgraph.graph import StateGraph, END
# from agents.state import AgentState
# from agents.supervisor import supervisor_node
# from agents.sql_node import sql_node
# from agents.vector_node import vector_node
# from agents.anomaly_node import anomaly_node
# from agents.geo_node import geo_node
# from agents.idp_node import idp_node
# from agents.synthesis_node import synthesis_node


# def route_by_intent(state: AgentState) -> str:
#     """
#     Conditional edge function: reads intent and returns the next node name.
#     LangGraph uses this to decide which node to execute next.
#     """
#     intent = state.get("intent", "sql")

#     if intent == "sql":
#         return "sql_node"
#     elif intent == "vector":
#         return "vector_node"
#     elif intent == "anomaly":
#         return "anomaly_node"
#     elif intent == "geo":
#         return "geo_node"
#     elif intent == "idp":
#         return "idp_node"
#     elif intent.startswith("multi:"):
#         # For multi-intent, we go to SQL first as the default entry
#         # (synthesis_node later combines all results)
#         return "sql_node"
#     else:
#         return "sql_node"


# def build_graph() -> StateGraph:
#     """Constructs and compiles the LangGraph agent graph."""
#     workflow = StateGraph(AgentState)

#     # --- Add all nodes ---
#     workflow.add_node("supervisor", supervisor_node)
#     workflow.add_node("sql_node", sql_node)
#     workflow.add_node("vector_node", vector_node)
#     workflow.add_node("anomaly_node", anomaly_node)
#     workflow.add_node("geo_node", geo_node)
#     workflow.add_node("idp_node", idp_node)
#     workflow.add_node("synthesis_node", synthesis_node)

#     # --- Entry point ---
#     workflow.set_entry_point("supervisor")

#     # --- Conditional routing from supervisor ---
#     workflow.add_conditional_edges(
#         "supervisor",
#         route_by_intent,
#         {
#             "sql_node": "sql_node",
#             "vector_node": "vector_node",
#             "anomaly_node": "anomaly_node",
#             "geo_node": "geo_node",
#             "idp_node": "idp_node",
#         }
#     )

#     # --- All nodes feed into synthesis ---
#     for node in ["sql_node", "vector_node", "anomaly_node", "geo_node", "idp_node"]:
#         workflow.add_edge(node, "synthesis_node")

#     # --- Synthesis is the terminal node ---
#     workflow.add_edge("synthesis_node", END)

#     return workflow.compile()


# # Singleton — compile once and reuse
# AGENT_GRAPH = build_graph()


# def run_agent(query: str) -> AgentState:
#     """
#     Main entry point. Takes a natural language query,
#     runs it through the full graph, returns the final state.
#     """
#     initial_state: AgentState = {
#         "query": query,
#         "intent": None,
#         "sql_result": None,
#         "vector_result": None,
#         "anomaly_result": None,
#         "geo_result": None,
#         "idp_result": None,
#         "citations": [],
#         "final_answer": None,
#         "map_html": None,
#         "anomaly_report": None,
#         "gap_table": None,
#         "error": None,
#         "retry_count": 0,
#     }

#     final_state = AGENT_GRAPH.invoke(initial_state)
#     return final_state



# agents/graph.py
"""
TRUE ReAct-style Supervisor Loop via LangGraph.

Architecture (corrected from original):
─────────────────────────────────────────
  original (broken): supervisor → ONE_NODE → synthesis → END
  this file:         supervisor ←────────────────────────┐
                         │                               │
                         ▼ (next_action)                 │
                    ┌────────────────────────────────┐   │
                    │  sql / vector / anomaly /       │   │
                    │  geo / idp / synthesis_node /   │───┘
                    │  reflect_node / END             │
                    └────────────────────────────────┘

Key LangGraph mechanics used:
  - add_conditional_edges on SUPERVISOR → every node + loop-back
  - Every worker node feeds back to SUPERVISOR (not directly to synthesis)
  - Only synthesis_node and END actually terminate the loop
  - Hard-cap enforced in supervisor_node itself (MAX_LOOPS)
"""

from langgraph.graph import StateGraph, END
from agents.state import AgentState
from agents.supervisor import supervisor_node
from agents.sql_node import sql_node
from agents.vector_node import vector_node
from agents.anomaly_node import anomaly_node
from agents.geo_node import geo_node
from agents.idp_node import idp_node
from agents.synthesis_node import synthesis_node
from agents.reflect_node import reflect_node   # new — see reflect_node.py


# ---------------------------------------------------------------------------
# Wrapper: mark node complete, then return to supervisor
# ---------------------------------------------------------------------------
def _wrap_node(node_fn, node_name: str):
    """
    Wraps every worker node so it:
      1. Marks itself in state['completed_nodes']
      2. Records any exception in state['node_errors']
    Supervisor can then see what ran and avoid re-running.
    """
    def wrapped(state: AgentState) -> AgentState:
        try:
            result = node_fn(state)
            completed = list(result.get("completed_nodes", state.get("completed_nodes", [])))
            if node_name not in completed:
                completed.append(node_name)
            return {**result, "completed_nodes": completed}
        except Exception as e:
            node_errors = dict(state.get("node_errors", {}))
            node_errors[node_name] = str(e)
            completed = list(state.get("completed_nodes", []))
            if node_name not in completed:
                completed.append(node_name)
            print(f"[graph] Node '{node_name}' raised: {e}")
            return {
                **state,
                "completed_nodes": completed,
                "node_errors": node_errors,
                "error": f"{node_name}: {e}",
            }
    wrapped.__name__ = node_name
    return wrapped


# ---------------------------------------------------------------------------
# Conditional edge router: reads next_action from state
# ---------------------------------------------------------------------------
def route_from_supervisor(state: AgentState) -> str:
    """
    This is the edge function after supervisor_node.
    Returns the LangGraph node name to execute next.
    """
    action = state.get("next_action", "sql")

    routing_map = {
        "sql":        "sql_node",
        "vector":     "vector_node",
        "anomaly":    "anomaly_node",
        "geo":        "geo_node",
        "idp":        "idp_node",
        "synthesize": "synthesis_node",
        "reflect":    "reflect_node",
        "end":        END,
    }

    destination = routing_map.get(action, "sql_node")
    print(f"[graph] Routing to: {destination} (next_action='{action}')")
    return destination


# ---------------------------------------------------------------------------
# Build graph
# ---------------------------------------------------------------------------
def build_graph() -> StateGraph:
    """Constructs and compiles the LangGraph ReAct loop."""
    workflow = StateGraph(AgentState)

    # ── Add supervisor ─────────────────────────────────────────────────────
    workflow.add_node("supervisor", supervisor_node)

    # ── Add worker nodes (all wrapped for error handling) ──────────────────
    workflow.add_node("sql_node",       _wrap_node(sql_node,       "sql_node"))
    workflow.add_node("vector_node",    _wrap_node(vector_node,    "vector_node"))
    workflow.add_node("anomaly_node",   _wrap_node(anomaly_node,   "anomaly_node"))
    workflow.add_node("geo_node",       _wrap_node(geo_node,       "geo_node"))
    workflow.add_node("idp_node",       _wrap_node(idp_node,       "idp_node"))
    workflow.add_node("synthesis_node", _wrap_node(synthesis_node, "synthesis_node"))
    workflow.add_node("reflect_node",   _wrap_node(reflect_node,   "reflect_node"))

    # ── Entry point ────────────────────────────────────────────────────────
    workflow.set_entry_point("supervisor")

    # ── Supervisor → any node (conditional) ───────────────────────────────
    workflow.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "sql_node":       "sql_node",
            "vector_node":    "vector_node",
            "anomaly_node":   "anomaly_node",
            "geo_node":       "geo_node",
            "idp_node":       "idp_node",
            "synthesis_node": "synthesis_node",
            "reflect_node":   "reflect_node",
            END:              END,
        }
    )

    # ── ALL worker nodes loop back to supervisor ───────────────────────────
    # This is the key difference from the original (which sent them directly to synthesis)
    for node in ["sql_node", "vector_node", "anomaly_node", "geo_node",
                 "idp_node", "reflect_node"]:
        workflow.add_edge(node, "supervisor")

    # ── Synthesis is terminal ──────────────────────────────────────────────
    workflow.add_edge("synthesis_node", END)

    return workflow.compile()


# Compile once, reuse across requests
AGENT_GRAPH = build_graph()


def run_agent(query: str) -> AgentState:
    """
    Main entry point. Natural language query → final AgentState.
    """
    initial_state: AgentState = {
        # Input
        "query": query,
        # Loop control
        "intent": None,
        "next_action": None,
        "completed_nodes": [],
        "loop_count": 0,
        "confidence": None,
        # Results
        "sql_result": None,
        "vector_result": None,
        "anomaly_result": None,
        "geo_result": None,
        "idp_result": None,
        # Observability
        "citations": [],
        "reasoning_trace": [],
        "node_errors": {},
        # Output
        "final_answer": None,
        "map_html": None,
        "anomaly_report": None,
        "gap_table": None,
        "reflection_notes": None,
        # Error handling
        "error": None,
        "retry_count": 0,
    }

    final_state = AGENT_GRAPH.invoke(initial_state)
    return final_state