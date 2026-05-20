"""
Lightweight citation helper for agent nodes.
Keeps structure consistent across SQL, vector, anomaly, etc.
"""

from typing import Dict, Any, Optional
from datetime import datetime


def log_citation(
    node: str,
    pk_id: Optional[str] = None,
    source_text: Optional[str] = None,
    mlflow_run_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Creates a standardized citation dictionary.

    Args:
        node: Name of the agent node (e.g., 'sql_node', 'vector_node')
        pk_id: Facility identifier (if applicable)
        source_text: Text snippet used for reasoning (optional)
        mlflow_run_id: MLflow run ID (optional)
        extra: Any additional metadata

    Returns:
        Dictionary representing a citation
    """

    citation = {
        "node": node,
        "pk_id": pk_id,
        "source_text": source_text,
        "mlflow_run_id": mlflow_run_id,
        "timestamp": datetime.utcnow().isoformat(),
    }

    if extra:
        citation.update(extra)

    return citation