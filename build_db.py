# build_db.py
from data.ingest import get_table_as_pandas
from data.vector_store import build_vector_store

df = get_table_as_pandas()
build_vector_store(df)
print("Local Vector Store Built!")