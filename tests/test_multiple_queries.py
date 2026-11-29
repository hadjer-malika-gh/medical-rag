
import json
from pathlib import Path
from src.retrieval import retrieve_documents

# locate the test query embeddings
project_path = Path(__file__).resolve().parent
query_file = (
    project_path / "data" / "processed" / "test_query_embeddings.json"
)

# load all test questions and embeddings
with open(query_file, "r", encoding="utf-8") as file:
    test_queries = json.load(file)

print("Total test questions:", len(test_queries))

# test retrieval for every question
for query_number, query_data in enumerate(test_queries, start=1):

    question = query_data["question"]
    query_embedding = query_data["embedding"]

    results = retrieve_documents(
        query_embedding=query_embedding,
        top_k=5
    )

    print("\n" + "=" * 80)
    print(f"QUESTION {query_number}: {question}")
    print("=" * 80)

    for rank, result in enumerate(results, start=1):
        metadata = result["metadata"]

        print(f"\nResult {rank}")
        print("Source:", metadata["source"])
        print("Source type:", metadata["source_type"])
        print("Page:", metadata["page"])
        print("Category:", metadata["category"])
        print("Disease:", metadata["disease"])
        print("Distance:", round(result["distance"], 4))
        print("Text:", result["text"][:350])
        print("-" * 60)
