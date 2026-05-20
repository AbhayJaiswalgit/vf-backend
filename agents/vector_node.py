"""
Vector search node — handles semantic queries using ChromaDB
"""

from agents.state import AgentState
from data.vector_store import query_vector_store
import mlflow


def vector_node(state: AgentState) -> AgentState:
    """
    Performs semantic search over facility facts.
    """
    print(">>> ENTER VECTOR NODE",flush=True)

    query = state["query"]

    with mlflow.start_run(run_name="vector_node", nested=True) as run:
        try:
            results = query_vector_store(query, n_results=10)

            # Format results for downstream synthesis
            formatted_results = [
                {
                    "facility_name": r["facility_name"],
                    "city": r["city"],
                    "region": r["region"],
                    "text": r["text"],
                    "fact_type": r["fact_type"],
                    "pk_id": r["pk_id"],
                }
                for r in results
            ]

            citation = {
                "node": "vector_node",
                "mlflow_run_id": run.info.run_id,
                "results_count": len(formatted_results),
            }

            return {
                **state,
                "vector_result": formatted_results,
                "citations": state.get("citations", []) + [citation],
            }

        except Exception as e:
            return {
                **state,
                "error": f"Vector search failed: {str(e)}"
            }