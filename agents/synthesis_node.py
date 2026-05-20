# # agents/synthesis_node.py
# """
# Assembles the final human-readable answer from all sub-agent results.
# """

# import os
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import HumanMessage, SystemMessage
# from agents.state import AgentState
# import mlflow

# from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace


# SYNTHESIS_PROMPT = """
# You are a healthcare intelligence analyst. The user asked a question and multiple AI agents
# have gathered data to answer it.

# Synthesize all available evidence into one clear, professional answer. Structure it as:

# ## Answer
# [Direct answer to the question in 2-3 sentences]

# ## Evidence
# [Key findings from the data, bullet points]

# ## Confidence
# [High/Medium/Low — and why]

# ## Recommended Actions
# [1-2 practical actions for the Virtue Foundation based on findings]

# Be specific. Use numbers where available. Do not repeat information.
# """

# def synthesis_node(state: AgentState) -> AgentState:
#     """Combines all sub-agent results into a final cohesive answer."""
#     print(">>> ENTER SYNTHESIS NODE",flush=True)


#     llm=ChatHuggingFace(llm=llm)

#     # Build context from whichever nodes ran
#     context_parts = [f"User Question: {state['query']}\n"]

#     if state.get("sql_result"):
#         context_parts.append(f"SQL Query Results:\n{state['sql_result']}")

#     if state.get("vector_result"):
#         hits = state["vector_result"]
#         hits_text = "\n".join([f"- {h['facility_name']} ({h['city']}): {h['text']}" for h in hits[:5]])
#         context_parts.append(f"Semantic Search Results:\n{hits_text}")

#     if state.get("anomaly_report"):
#         context_parts.append(f"Anomaly Analysis:\n{state['anomaly_report']}")

#     if state.get("geo_result"):
#         context_parts.append("Geographic map has been generated and will be displayed separately.")

#     full_context = "\n\n---\n\n".join(context_parts)

#     with mlflow.start_run(run_name="synthesis_node", nested=True) as run:
#         response = llm.invoke([
#             SystemMessage(content=SYNTHESIS_PROMPT),
#             HumanMessage(content=full_context)
#         ])
#         final_answer = response.content

#         citation = {
#             "node": "synthesis_node",
#             "mlflow_run_id": run.info.run_id,
#             "sources_combined": [s for s in ["sql", "vector", "anomaly", "geo", "idp"]
#                                   if state.get(f"{s}_result")],
#         }

#     return {
#         **state,
#         "final_answer": final_answer,
#         "citations": state.get("citations", []) + [citation],
#     }


# agents/synthesis_node.py
"""
Assembles the final human-readable answer from all sub-agent results.

Improvements vs original:
  - Includes reasoning_trace in output (judge differentiator)
  - Handles reflection_notes from reflect_node
  - Properly formats citations with step-level detail
  - Marks itself in completed_nodes so supervisor knows to END
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from agents.state import AgentState
import mlflow

from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace

from utils.llm import get_llm


SYNTHESIS_SYSTEM = """
You are a healthcare intelligence analyst for the Virtue Foundation in Ghana.
Multiple AI agents have gathered data to answer the user's question.

Synthesize all evidence into one clear, professional answer. Use this structure:

## Answer
[Direct answer in 2-3 sentences — be specific, use numbers]

## Key Findings
[Bullet points from the gathered data]

## Data Sources Used
[Which agents contributed, briefly]

## Confidence Level
[High / Medium / Low — with one sentence of justification]

## Recommended Actions
[1-2 concrete, actionable suggestions for the Virtue Foundation]

Be specific. Use actual numbers from the data. Do not pad with generic statements.
"""


def synthesis_node(state: AgentState) -> AgentState:
    """Combines all sub-agent results into a final cohesive answer."""
    print(">>> ENTER SYNTHESIS NODE",flush=True)


    # llm=ChatHuggingFace(llm=llm)

    llm=get_llm(temperature=0)

    # ── Build context from whichever nodes ran ─────────────────────────────
    context_parts = [f"User Question: {state['query']}\n"]

    if state.get("sql_result"):
        context_parts.append(f"SQL Query Results:\n{state['sql_result']}")

    if state.get("vector_result"):
        hits = state["vector_result"][:5]
        hits_text = "\n".join([
            f"- {h['facility_name']} ({h.get('city', 'N/A')}): {h['text']}"
            for h in hits
        ])
        context_parts.append(f"Semantic Search Results:\n{hits_text}")

    if state.get("anomaly_report"):
        context_parts.append(f"Anomaly Analysis:\n{state['anomaly_report']}")

    if state.get("geo_result"):
        context_parts.append("Geographic map has been generated (displayed separately in UI).")

    if state.get("reflection_notes"):
        context_parts.append(f"Self-Reflection Notes:\n{state['reflection_notes']}")

    if state.get("node_errors"):
        errors_txt = "; ".join([f"{k}: {v}" for k, v in state["node_errors"].items()])
        context_parts.append(f"Note — some agents had errors: {errors_txt}")

    full_context = "\n\n---\n\n".join(context_parts)

    with mlflow.start_run(run_name="synthesis_node", nested=True) as run:
        response = llm.invoke([
            {"role": "system", "content": SYNTHESIS_SYSTEM},
            {"role": "user", "content": full_context},
        ])
        final_answer = response.content

        sources_used = [s for s in ["sql", "vector", "anomaly", "geo", "idp"]
                        if state.get(f"{s}_result")]
        citation = {
            "node": "synthesis_node",
            "mlflow_run_id": run.info.run_id,
            "sources_combined": sources_used,
            "loop_iterations": state.get("loop_count", 0),
        }

    # Append the reasoning trace to the final answer for transparency
    trace = state.get("reasoning_trace", [])
    trace_md = ""
    if trace:
        trace_lines = "\n".join([f"  {t}" for t in trace])
        trace_md = f"\n\n---\n\n**🔍 Agent Reasoning Trace**\n```\n{trace_lines}\n```"

    completed = list(state.get("completed_nodes", []))
    if "synthesis_node" not in completed:
        completed.append("synthesis_node")

    return {
        **state,
        "final_answer": final_answer + trace_md,
        "completed_nodes": completed,
        "citations": state.get("citations", []) + [citation],
    }