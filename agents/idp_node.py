"""
IDP Node (Information Document Processing)

Handles extraction tasks from unstructured text.
For hackathon: simple structured extraction using LLM.
"""

from agents.state import AgentState
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import os
import mlflow

from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from utils.llm import get_llm


def idp_node(state: AgentState) -> AgentState:
    """
    Extracts structured information from unstructured text input.
    """
    print(">>> ENTER IDP NODE",flush=True)

    query = state.get("query", "")

    # If no API key, fallback safely
    # if not GEMINI_API_KEY:
    #     return {
    #         **state,
    #         "idp_result": {"error": "GEMINI_API_KEY not set"},
    #         "citations": state.get("citations", []) + [
    #             {"node": "idp_node", "status": "no_api_key"}
    #         ],
    #     }


    # llm=ChatHuggingFace(llm=llm)

    llm =get_llm(temperature=0)
    prompt = f"""
Extract structured information from the following text.

Return JSON with:
- entities (list)
- key_points (list)
- summary (short paragraph)

Text:
{query}
"""

    try:
        with mlflow.start_run(run_name="idp_node", nested=True) as run:
            response = llm.invoke([
                HumanMessage(content=prompt)
            ])
            output = response.content

            citation = {
                "node": "idp_node",
                "mlflow_run_id": run.info.run_id,
                "status": "success",
            }

        return {
            **state,
            "idp_result": {"raw_output": output},
            "citations": state.get("citations", []) + [citation],
        }

    except Exception as e:
        return {
            **state,
            "idp_result": {"error": str(e)},
            "citations": state.get("citations", []) + [
                {"node": "idp_node", "status": "error"}
            ],
        }