# # agents/supervisor.py
# """
# Uses Groq (Llama 3.3 70B) to classify query intent.
# Fast and free — ideal for routing decisions.
# """

# from langchain_groq import ChatGroq
# from langchain_core.messages import HumanMessage, SystemMessage
# from agents.state import AgentState
# import json
# import os

# # Get your free Groq API key at: console.groq.com
# from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace

# SUPERVISOR_SYSTEM_PROMPT = """
# You are an intent classifier for a healthcare AI agent system.
# Classify the user query into ONE OR MORE of these intents:

# - sql: Questions about counts, statistics, aggregations, or structured data
#   (e.g., "How many hospitals have cardiology?", "Which region has most clinics?")
# - vector: Questions requiring semantic search over procedures/equipment/capabilities
#   (e.g., "What facilities do cataract surgery?", "Which hospitals have MRI?")
# - anomaly: Questions about detecting suspicious, inconsistent, or misrepresented claims
#   (e.g., "Which facilities claim procedures they can't support?")
# - geo: Questions about distance, maps, geographic gaps, or medical deserts
#   (e.g., "Where are facilities within 50km of Accra?", "Show me coverage gaps")
# - idp: Questions requiring extraction from new unstructured text
#   (e.g., "Extract information from this document about...")
# - multi: Questions that require combining multiple of the above

# Return ONLY valid JSON in this format:
# {
#   "intents": ["sql"],
#   "reasoning": "one sentence explanation"
# }

# Do NOT include any other text. Only valid JSON.
# """

# def supervisor_node(state: AgentState) -> AgentState:
#     """
#     Classifies the user's query and sets state['intent'].
#     """
#     print(">>> ENTER SUPERVISOR",flush=True)

#     llm=ChatHuggingFace(llm=llm)

#     messages = [
#         SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
#         HumanMessage(content=f"Query: {state['query']}")
#     ]

# # response = llm.invoke(messages)

#     try:  
#         response = llm.invoke(messages)
#         raw = response.content.strip()
#         # Clean up in case model adds markdown fences
#         raw = raw.replace("```json", "").replace("```", "").strip()
#         parsed = json.loads(raw)
#         intents = parsed.get("intents", ["sql"])

#         # If multiple intents, join as "multi:sql,vector" etc
#         if len(intents) > 1:
#             intent = "multi:" + ",".join(intents)
#         else:
#             intent = intents[0]

#         print(f"[supervisor] Intent classified: {intent}")
#         return {**state, "intent": intent}

#     except Exception as e:
#         print(f"[supervisor] Classification failed: {e}, defaulting to 'sql'")
#         return {**state, "intent": "sql", "error": str(e)}




# agents/supervisor.py
"""
TRUE ReAct-style Supervisor Loop.

Design principles:
  1. LLM-driven decision (not if/else on intent string)
  2. Sees full state every iteration: what has run, what results exist
  3. Decides ONE next action: run a node, synthesize, or reflect
  4. Hard cap at MAX_LOOPS to prevent infinite execution
  5. Routes around node errors gracefully
  6. Emits a reasoning_trace entry every step (hackathon differentiator)

Why Groq (Llama 3.3 70B)?
  - Free tier, very low latency for the routing call
  - Supervisor is called on EVERY loop — speed matters here
  - The heavy lifting (synthesis, anomaly narration) uses Gemini

Original bugs fixed:
  - Duplicate/undefined `messages` variable causing NameError
  - Indentation was broken in the original file
  - `response` variable defined before try block, then re-defined inside
"""

from langchain_groq import ChatGroq
from agents.state import AgentState
import json
import os

from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from utils.llm import get_llm
MAX_LOOPS = 7  # Hard stop — prevents runaway execution


# ---------------------------------------------------------------------------
# Prompt: the supervisor sees full state context on every call
# ---------------------------------------------------------------------------
SUPERVISOR_SYSTEM_PROMPT = """
You are an intelligent orchestration supervisor for a healthcare AI system that analyzes
medical facility data for the Virtue Foundation in Ghana.

You control a team of specialist agents:
  - sql:      Structured queries — counts, aggregations, filters on facility data
  - vector:   Semantic search — finds facilities matching natural-language descriptions
  - anomaly:  Detects suspicious/misrepresented facility claims
  - geo:      Geographic analysis — maps, medical deserts, coverage gaps
  - idp:      Extracts structured info from unstructured text
  - synthesize: Assembles the final answer from all gathered results (call LAST)
  - reflect:  Self-checks the current answer quality before finalizing

DECISION RULES:
1. Look at the user's query and the results already gathered.
2. Choose the SINGLE BEST next action from: sql, vector, anomaly, geo, idp, synthesize, reflect
3. Do NOT repeat a node that already ran successfully.
4. If you have enough data to answer confidently, choose "synthesize".
5. If the gathered data seems incomplete or contradictory, choose "reflect" ONCE before synthesize.
6. For multi-hop queries (e.g. "suspicious hospitals in X region with low capacity"):
   - First run: sql (to get the scope / counts)
   - Then: anomaly (to detect suspicious claims within that set)
   - Then: vector (for semantic context if needed)
   - Then: synthesize

Return ONLY valid JSON — no markdown, no explanation outside the JSON:
{
  "next_action": "<one of: sql | vector | anomaly | geo | idp | synthesize | reflect>",
  "reasoning": "<one concise sentence explaining why>",
  "confidence": <float 0.0-1.0 of how confident you are the current data is sufficient>
}
"""


def _build_state_summary(state: AgentState) -> str:
    """Gives the supervisor a compact view of what has already happened."""
    parts = [f'User query: "{state["query"]}"']

    completed = state.get("completed_nodes", [])
    parts.append(f"Nodes already executed: {completed if completed else 'none yet'}")

    errors = state.get("node_errors", {})
    if errors:
        parts.append(f"Nodes that FAILED (do not re-run): {list(errors.keys())}")

    if state.get("sql_result"):
        preview = state["sql_result"][:300].replace("\n", " ")
        parts.append(f"SQL result preview: {preview}...")

    if state.get("vector_result"):
        count = len(state["vector_result"])
        parts.append(f"Vector search: {count} hits found")

    if state.get("anomaly_result"):
        count = len(state["anomaly_result"])
        parts.append(f"Anomaly detection: {count} suspicious facilities found")

    if state.get("geo_result"):
        parts.append("Geo map: generated successfully")

    if state.get("anomaly_report"):
        parts.append("Anomaly report: written")

    if state.get("reflection_notes"):
        parts.append(f"Reflection notes: {state['reflection_notes'][:200]}")

    loop = state.get("loop_count", 0)
    parts.append(f"Loop iteration: {loop} / {MAX_LOOPS}")

    return "\n".join(parts)


def supervisor_node(state: AgentState) -> AgentState:
    """
    Called at every loop iteration.
    Reads full state, decides next action, writes it to state['next_action'].
    Does NOT execute any analysis itself.
    """
    loop_count = state.get("loop_count", 0)
    completed_nodes = state.get("completed_nodes", [])
    reasoning_trace = state.get("reasoning_trace", [])

    # ── Hard stop ────────────────────────────────────────────────────────────
    if loop_count >= MAX_LOOPS:
        print(f"[supervisor] MAX_LOOPS ({MAX_LOOPS}) reached — forcing synthesize")
        reasoning_trace.append(f"Loop {loop_count}: Hard stop reached, forcing synthesis")
        return {
            **state,
            "next_action": "synthesize",
            "loop_count": loop_count + 1,
            "reasoning_trace": reasoning_trace,
        }

    # ── Already synthesized → end ────────────────────────────────────────────
    if "synthesis_node" in completed_nodes:
        return {**state, "next_action": "end", "loop_count": loop_count + 1}

    # ── LLM routing decision ─────────────────────────────────────────────────
    print(">>>enter supervisor node",flush=True)

    # llm=ChatHuggingFace(llm=llm)
    llm=get_llm(temperature=0)

    state_summary = _build_state_summary(state)

    try:
        response = llm.invoke([
            {"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT},
            {"role": "user", "content": state_summary},
        ])

        raw = response.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)

        next_action = parsed.get("next_action", "synthesize")
        reasoning = parsed.get("reasoning", "No reasoning provided")
        confidence = float(parsed.get("confidence", 0.5))

        # ── Safety guard: never re-run a node that succeeded ────────────────
        # Normalize the name so "geo" matches "geo_node" in our state arrays
        node_name_to_check = f"{next_action}_node" if next_action not in ["synthesize", "reflect", "end"] else next_action
        node_errors = state.get("node_errors", {})

        # ── Safety guard 1: Never re-run a node that succeeded ──────────────
        if node_name_to_check in completed_nodes and next_action not in ("synthesize", "reflect", "end"):
            next_action = "synthesize"
            reasoning = f"[Override] Agent '{node_name_to_check}' already ran; escalating to synthesis."

        # ── Safety guard 2: Never run a failed node again ───────────────────
        elif node_name_to_check in node_errors:
            next_action = "synthesize"
            reasoning = f"[Fallback] Agent '{node_name_to_check}' failed; escalating directly to synthesis."

        trace_entry = f"Loop {loop_count}: → {next_action.upper()} | {reasoning} (conf={confidence:.2f})"
        reasoning_trace.append(trace_entry)
        print(f"[supervisor] {trace_entry}")

        return {
            **state,
            "next_action": next_action,
            "confidence": confidence,
            "loop_count": loop_count + 1,
            "reasoning_trace": reasoning_trace,
        }

    except Exception as e:
        print(f"[supervisor] LLM routing failed: {e} — defaulting to sql or synthesize")
        # Decide a safe fallback
        fallback = "sql" if "sql" not in completed_nodes else "synthesize"
        reasoning_trace.append(f"Loop {loop_count}: LLM failed ({e}), fallback to {fallback}")
        return {
            **state,
            "next_action": fallback,
            "loop_count": loop_count + 1,
            "reasoning_trace": reasoning_trace,
            "error": str(e),
        }
