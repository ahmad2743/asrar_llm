import os
import chromadb
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, CHROMA_DIR, TOP_K

embedder: SentenceTransformer | None = None
collection = None


def init_rag():
    global embedder, collection

    embedder = SentenceTransformer(EMBEDDING_MODEL)

    if os.path.exists(CHROMA_DIR):
        client = chromadb.PersistentClient(path=CHROMA_DIR)
        try:
            collection = client.get_collection("geomancie")
            print(f"✓ Index RAG chargé : {collection.count()} documents")
        except Exception:
            print("⚠ Collection 'geomancie' introuvable. Lancez index_books.py d'abord.")
            collection = None
    else:
        print(f"⚠ Dossier ChromaDB introuvable : {CHROMA_DIR}")
        collection = None


def retrieve_context(query: str) -> str:
    """Recherche les passages les plus pertinents dans les livres de géomancie."""
    if collection is None or embedder is None:
        return ""

    query_embedding = embedder.encode(f"query: {query}").tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
    )

    if not results["documents"] or not results["documents"][0]:
        return ""

    passages = []
    for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
        source = meta.get("source", "inconnu")
        passages.append(f"[Source: {source}]\n{doc}")

    return "\n\n---\n\n".join(passages)


def build_search_query(data) -> str:
    """Construit la requête de recherche RAG à partir du thème."""
    search_terms = []
    if data.question:
        search_terms.append(data.question)

    tribunal_houses = {"XIII", "XIV", "XV", "XVI", "13", "14", "15", "16"}
    key_figures = [h.figure_name for h in data.houses if str(h.maison).upper() in tribunal_houses]

    for fig in key_figures:
        search_terms.append(f"figure géomantique {fig}")
    for h in data.houses:
        search_terms.append(f"{h.figure_name} maison {h.title}")
    return " ".join(search_terms[:12])
