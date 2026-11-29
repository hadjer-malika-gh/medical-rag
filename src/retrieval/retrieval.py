
import chromadb
from pathlib import Path


# project paths
PROJECT_PATH = Path(__file__).resolve().parent.parent

CHROMA_PATH = PROJECT_PATH / "data" / "chroma_db"

COLLECTION_NAME = "medical_documents"


# connect to the persistent chromadb database
client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

# load the existing collection
collection = client.get_collection(
    name=COLLECTION_NAME
)


def retrieve_documents(query_embedding, top_k=5):
    """
    Retrieve the most relevant medical document chunks.
    """

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = []

    for i in range(len(results["ids"][0])):

        document = {
            "chunk_id": results["ids"][0][i],
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        }

        retrieved_documents.append(document)

    return retrieved_documents
