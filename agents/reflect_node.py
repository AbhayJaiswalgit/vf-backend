# agents/reflect_node.py
"""
Self-Reflection Node (Stretch Goal / Hackathon Differentiator)

Purpose: Before finalizing an answer, let an LLM critique its own gathered evidence.
The supervisor can route here if confidence is low (<0.6) or results seem sparse.

What it does:
  1. Reads all intermediate results gathered so far
  2. Asks Gemini: "Is this enough to answer the question? What's missing?"
  3. Returns a reflection_notes string that the supervisor uses for next routing

Why this matters for judges:
  - Demonstrates the system knows what it doesn't know
  - Creates an observable self-correction loop (shown in reasoning_trace)
  - Distinguishes this from a simple pipeline
"""

import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from agents.state import AgentState
import mlflow

from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace

from utils.llm import get_llm

REFLECT_SYSTEM = """
You are a critical quality reviewer for a healthcare intelligence system.

Your job is to assess whether the gathered evidence is sufficient to answer the user's question
with HIGH CONFIDENCE. Be brutally honest.

Return a JSON object:
{
  "sufficient": true/false,
  "missing": ["what specific data is still needed"],
  "next_recommended_agent": "sql | vector | anomaly | geo | idp | synthesize",
  "critique": "one paragraph critiquing the current evidence quality"
}
"""


def reflect_node(state: AgentState) -> AgentState:
    """
    Evaluates current evidence and writes reflection_notes.
    The supervisor reads this on the next iteration to decide whether to
    run another agent or finalize.
    """
    print(">>> enter reflect node",flush=True)


    # llm=ChatHuggingFace(llm=llm)
    llm=get_llm(temperature=0)

    # Build evidence summary
    evidence_parts = [f'Question: "{state["query"]}"', "Evidence gathered so far:"]

    if state.get("sql_result"):
        evidence_parts.append(f"SQL: {state['sql_result'][:500]}")
    if state.get("vector_result"):
        evidence_parts.append(f"Vector search: {len(state['vector_result'])} hits")
    if state.get("anomaly_result"):
        evidence_parts.append(f"Anomaly: {len(state['anomaly_result'])} suspicious facilities")
    if state.get("geo_result"):
        evidence_parts.append("Geo map: generated")
    if not any([state.get("sql_result"), state.get("vector_result"),
                state.get("anomaly_result"), state.get("geo_result")]):
        evidence_parts.append("NONE — no agents have run yet")

    evidence_summary = "\n".join(evidence_parts)

    with mlflow.start_run(run_name="reflect_node", nested=True) as run:
        response = llm.invoke([
            {"role": "system", "content": REFLECT_SYSTEM},
            {"role": "user", "content": evidence_summary},
        ])

        reflection = response.content.strip()
        citation = {
            "node": "reflect_node",
            "mlflow_run_id": run.info.run_id,
            "status": "completed",
        }

    return {
        **state,
        "reflection_notes": reflection,
        "citations": state.get("citations", []) + [citation],
    }