"""
Script d'indexation RAG — Extrait le texte des PDFs de géomancie,
les découpe en chunks et les stocke dans une base vectorielle ChromaDB.
"""

import os
import glob
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

BOOKS_DIR = os.getenv("BOOKS_DIR", "/data/books")
CHROMA_DIR = os.getenv("CHROMA_DIR", "/data/chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200


def extract_text_from_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Découpe le texte en morceaux avec chevauchement."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        # Essayer de couper au dernier saut de ligne ou point
        if end < len(text):
            for sep in ["\n\n", "\n", ". ", " "]:
                last = chunk.rfind(sep)
                if last > chunk_size // 2:
                    chunk = chunk[: last + len(sep)]
                    end = start + last + len(sep)
                    break
        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end < len(text) else end
    return chunks


def build_index():
    # Vérifier si l'index existe déjà
    if os.path.exists(CHROMA_DIR):
        try:
            client = chromadb.PersistentClient(path=CHROMA_DIR)
            existing = client.get_collection("geomancie")
            if existing.count() > 0:
                print(f"✓ Index RAG existant trouvé : {existing.count()} documents. Indexation ignorée.")
                print("  (Supprimez le volume chroma_data pour forcer la ré-indexation)")
                return
        except Exception:
            pass

    print(f"Chargement du modèle d'embeddings : {EMBEDDING_MODEL}")
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection("geomancie")
    except Exception:
        pass
    collection = client.create_collection(
        name="geomancie",
        metadata={"hnsw:space": "cosine"},
    )

    pdf_files = glob.glob(os.path.join(BOOKS_DIR, "*.pdf"))
    if not pdf_files:
        print(f"Aucun PDF trouvé dans {BOOKS_DIR}")
        return

    all_chunks = []
    all_ids = []
    all_metadatas = []

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        print(f"Extraction : {filename}")
        text = extract_text_from_pdf(pdf_path)
        if not text.strip():
            print(f"  ⚠ Aucun texte extrait de {filename}")
            continue

        chunks = chunk_text(text)
        print(f"  → {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{filename}__chunk_{i}")
            all_metadatas.append({"source": filename, "chunk_index": i})

    if not all_chunks:
        print("Aucun chunk à indexer.")
        return

    print(f"\nGénération des embeddings pour {len(all_chunks)} chunks…")
    # Préfixe pour le modèle E5
    texts_for_embedding = [f"passage: {c}" for c in all_chunks]
    embeddings = embedder.encode(texts_for_embedding, show_progress_bar=True, batch_size=32)

    # ChromaDB limite à 5461 items par batch
    BATCH = 5000
    for i in range(0, len(all_chunks), BATCH):
        collection.add(
            ids=all_ids[i : i + BATCH],
            documents=all_chunks[i : i + BATCH],
            embeddings=embeddings[i : i + BATCH].tolist(),
            metadatas=all_metadatas[i : i + BATCH],
        )

    print(f"✓ Index créé : {collection.count()} documents dans ChromaDB")


if __name__ == "__main__":
    build_index()
