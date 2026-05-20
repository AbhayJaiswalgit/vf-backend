


# agents/anomaly_node.py
"""
Detects misrepresentation and anomalies in facility claims.
Uses rule-based scoring + Gemini for synthesis.

Bug fixed: int(row.get("numberdoctors", 0) or 0) crashed when the value was the
STRING "null" (not Python None). Added safe_int() helper throughout.
"""

import pandas as pd
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from agents.state import AgentState
from data.ingest import get_table_as_pandas
import mlflow
import os
from utils.llm import get_llm
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace



# ---------------------------------------------------------------------------
# Helper: safe integer conversion for dirty data
# ---------------------------------------------------------------------------
def safe_int(value, default: int = 0) -> int:
    """
    Converts a value to int, returning `default` on ANY failure.
    Handles: None, "null", "nan", "", float strings, actual ints.
    This is the fix for: ValueError: invalid literal for int() with base 10: 'null'
    """
    if value is None:
        return default
    s = str(value).strip().lower()
    if s in ("", "null", "nan", "none", "n/a", "na"):
        return default
    try:
        return int(float(s))   # float() first handles "3.0", "3.5" etc.
    except (ValueError, TypeError):
        return default


# ---------------------------------------------------------------------------
# Rule-based anomaly scoring
# ---------------------------------------------------------------------------
def compute_anomaly_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Scores each facility on multiple anomaly dimensions.
    Returns dataframe with anomaly_score and anomaly_flags columns,
    sorted descending by score.
    """
    scores = []

    for _, row in df.iterrows():
        flags = []
        score = 0

        # ── Rule 1: High procedure count but very few doctors ──────────────
        proc_text = str(row.get("procedure", "") or "")
        proc_count = len([p for p in proc_text.split("\n") if p.strip()]) if proc_text not in ("", "nan", "null") else 0
        num_docs = safe_int(row.get("numberdoctors"))

        if proc_count > 10 and num_docs < 3:
            flags.append(f"HIGH_PROCEDURE_LOW_DOCTOR: {proc_count} procedures, {num_docs} doctors")
            score += 3

        # ── Rule 2: Advanced equipment but tiny facility ───────────────────
        equip_text = str(row.get("equipment", "") or "").lower()
        advanced_keywords = ["mri", "ct scan", "robotic", "laparoscop", "angiograph", "nicu", "icu"]
        advanced_count = sum(1 for kw in advanced_keywords if kw in equip_text)
        capacity = safe_int(row.get("capacity"))

        if advanced_count >= 2 and capacity < 20:
            flags.append(f"ADVANCED_EQUIP_LOW_CAPACITY: {advanced_count} advanced items, {capacity} beds")
            score += 2

        # ── Rule 3: Specialist claims without supporting specialties ───────
        cap_text = str(row.get("capability", "") or "").lower()
        specialty_text = str(row.get("specialties", "") or "").lower()
        if "neurosurgery" in cap_text and "neurosurgery" not in specialty_text:
            flags.append("CAPABILITY_SPECIALTY_MISMATCH: claims neurosurgery without specialty tag")
            score += 2

        # ── Rule 4: Very broad specialty list for small facility ───────────
        specialty_count = len([s for s in specialty_text.split(",") if s.strip()])
        if specialty_count > 8 and capacity < 30:
            flags.append(f"SPECIALTY_BREADTH_ANOMALY: {specialty_count} specialties for {capacity}-bed facility")
            score += 2

        # ── Rule 5: Procedures listed but zero equipment ───────────────────
        equip_lines = [e for e in equip_text.split("\n") if e.strip()] if equip_text not in ("", "nan", "null") else []
        equip_count = len(equip_lines)
        if proc_count > 5 and equip_count == 0:
            flags.append(f"PROCEDURES_NO_EQUIPMENT: {proc_count} procedures, 0 equipment listed")
            score += 3

        # ── Rule 6: Claims ICU/NICU but capacity < 10 ─────────────────────
        if ("icu" in cap_text or "nicu" in cap_text) and capacity < 10:
            flags.append(f"ICU_CLAIM_TINY_FACILITY: ICU/NICU claim with only {capacity} beds")
            score += 2

        # ── Rule 7: Doctor count implausibly high for facility type ────────
        facility_type = str(row.get("facilitytypeid", "") or "").lower()
        if facility_type == "clinic" and num_docs > 30:
            flags.append(f"DOCTOR_COUNT_IMPLAUSIBLE: clinic claims {num_docs} doctors")
            score += 1

        scores.append({
            "pk_id":         row.get("pk_id", ""),
            "name":          row.get("name", "Unknown"),
            "city":          row.get("address_city", ""),
            "region":        row.get("address_stateorregion", ""),
            "facility_type": row.get("facilitytypeid", ""),
            "capacity":      capacity,
            "num_doctors":   num_docs,
            "anomaly_score": score,
            "anomaly_flags": " | ".join(flags) if flags else "NONE",
        })

    return pd.DataFrame(scores).sort_values("anomaly_score", ascending=False)


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------
def anomaly_node(state: AgentState) -> AgentState:
    """Runs anomaly detection and generates a Gemini-synthesised report."""
    print(">>>anamoly node",flush=True)


    # llm=ChatHuggingFace(llm=llm)

    llm=get_llm(temperature=0)

    # Optional: if SQL has already run, we could filter to only those facilities.
    # For now, we score the entire dataset.
    with mlflow.start_run(run_name="anomaly_node", nested=True) as run:
        df = get_table_as_pandas("facilities_main")
        anomaly_df = compute_anomaly_scores(df)

        # Top 10 most suspicious facilities with any score > 0
        top_anomalies = anomaly_df[anomaly_df["anomaly_score"] > 0].head(10)
        mlflow.log_metric("total_facilities", len(df))
        mlflow.log_metric("suspicious_facilities_found", len(top_anomalies))
        mlflow.log_metric("max_anomaly_score", int(anomaly_df["anomaly_score"].max()) if not anomaly_df.empty else 0)

        anomaly_table = top_anomalies.to_markdown(index=False) if not top_anomalies.empty else "No anomalies detected."

        # Gemini synthesises findings in the context of the user's actual question
        synthesis_prompt = f"""
The user asked: {state['query']}

Here are the top suspicious facilities detected by our rule-based anomaly engine:

{anomaly_table}

Write a concise, professional anomaly report that:
1. Directly answers the user's question
2. Highlights the most concerning findings with their specific rule violations
3. Explains WHY each finding is suspicious in plain English (not just the flag name)
4. Suggests what on-the-ground verification would look like

Keep it under 400 words. Use bullet points for findings.
"""
        response = llm.invoke([HumanMessage(content=synthesis_prompt)])
        report = response.content

        citation = {
            "node": "anomaly_node",
            "mlflow_run_id": run.info.run_id,
            "facilities_analyzed": len(df),
            "suspicious_found": len(top_anomalies),
            "rules_applied": 7,
        }

    return {
        **state,
        "anomaly_result": top_anomalies.to_dict("records"),
        "anomaly_report": report,
        "citations": state.get("citations", []) + [citation],
    }