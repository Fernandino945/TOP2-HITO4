"""
ingest.py
Punto de entrada para la INGESTA DOCUMENTAL.

Flujo:
  1. Carga los documentos de /data (PDF, TXT, MD).
  2. Los fragmenta (chunking con overlap).
  3. Genera un embedding por fragmento (Ollama).
  4. Guarda todo en una base vectorial persistente (ChromaDB).

Ejecutar una sola vez (o cada vez que cambien los documentos de /data):
    python ingest.py
"""

import chromadb

from config import DATA_DIR, CHROMA_DIR, COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP
from src.loaders import load_documents
from src.chunking import chunk_document
from src.ollama_client import get_embedding


def main():
    print(f"Cargando documentos desde: {DATA_DIR}")
    documents = load_documents(DATA_DIR)
    print(f"  -> {len(documents)} documentos encontrados.")

    all_chunks = []
    for filename, text in documents:
        chunks = chunk_document(text, source=filename,
                                 chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        print(f"  - {filename}: {len(chunks)} fragmentos")
        all_chunks.extend(chunks)

    print(f"Total de fragmentos a indexar: {len(all_chunks)}")

    # --- Base vectorial (ChromaDB persistente) ---
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Si ya existía una colección de una corrida anterior, se elimina para
    # evitar duplicados al re-indexar.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    ids, embeddings, documents_text, metadatas = [], [], [], []
    for i, chunk in enumerate(all_chunks):
        print(f"  Generando embedding {i + 1}/{len(all_chunks)}...", end="\r")
        embedding = get_embedding(chunk["text"])
        ids.append(f"chunk_{i}")
        embeddings.append(embedding)
        documents_text.append(chunk["text"])
        metadatas.append(chunk["metadata"])

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents_text,
        metadatas=metadatas,
    )

    print(f"\nIndexación completa. {collection.count()} fragmentos guardados en '{COLLECTION_NAME}'.")
    print(f"Base vectorial persistida en: {CHROMA_DIR}")


if __name__ == "__main__":
    main()