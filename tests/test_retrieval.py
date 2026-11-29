
import json
from pathlib import Path

from src.retrieval import retrieve_documents


# load one existing embedding for testing
project_path = Path(__file__).resolve().parent

embeddings_file = (
    project_path / "data" / "processed" / "embeddings.jsonl"
)

with open(embeddings_file, "r", encoding="utf-8") as file:
    first_embedding = json.loads(file.readline())


# retrieve similar documents
results = retrieve_documents(
    query_embedding=first_embedding["embedding"],
    top_k=5
)


# display results
for i, result in enumerate(results, start=1):

    print(f"\nResult {i}")
    print("Source:", result["metadata"]["source"])
    print("Page:", result["metadata"]["page"])
    print("Category:", result["metadata"]["category"])
    print("Distance:", result["distance"])
    print("Text:", result["text"][:300])
    print("-" * 60)
