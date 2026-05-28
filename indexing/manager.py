import chromadb
from chromadb.config import Settings

class ChromaManager:
    def __init__(self, collection_name, persist_directory="./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_embeddings(self, embeddings, ids, metadatas=None):
        """
        Add compressed embeddings to ChromaDB.
        """
        self.collection.add(
            embeddings=embeddings.tolist(),
            ids=ids,
            metadatas=metadatas
        )

    def query(self, query_embeddings, n_results=10):
        """
        Query ChromaDB for nearest neighbors.
        """
        return self.collection.query(
            query_embeddings=query_embeddings.tolist(),
            n_results=n_results,
            include=["embeddings", "distances", "metadatas"]
        )
