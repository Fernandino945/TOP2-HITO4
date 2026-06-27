"""
rag_pipeline.py
Núcleo del sistema RAG: dada una pregunta del usuario, recupera los
fragmentos más relevantes desde ChromaDB y genera una respuesta fundamentada
con el LLM.

Esta función es usada tanto por app.py (interfaz Streamlit) como por
cualquier script de prueba / consola.
"""

import chromadb

from config import CHROMA_DIR, COLLECTION_NAME, TOP_K, DISTANCE_THRESHOLD
from src.ollama_client import get_embedding, generate_answer

_client = chromadb.PersistentClient(path=CHROMA_DIR)
_collection = _client.get_collection(COLLECTION_NAME)


def retrieve(question: str, top_k: int = TOP_K):
    """
    1. Genera el embedding de la pregunta.
    2. Busca en ChromaDB los `top_k` fragmentos más cercanos (similitud
       semántica vía distancia coseno).
    Devuelve una lista de dicts: {text, source, distance}.
    """
    query_embedding = get_embedding(question)

    results = _collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    retrieved = []
    for text, metadata, distance in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        retrieved.append({
            "text": text,
            "source": metadata.get("source", "desconocido"),
            "distance": distance,
        })
    return retrieved


def answer_question(question: str):
    """
    Pipeline completo: Recuperación de Contexto -> LLM -> Respuesta + Fuentes.

    Maneja el caso de "pregunta sin respuesta documental": si incluso el
    fragmento más cercano tiene una distancia mayor al umbral configurado,
    se asume que el corpus no contiene información relevante y se evita
    llamar al LLM con contexto irrelevante (lo que reduce alucinaciones).
    """
    chunks = retrieve(question)

    if not chunks or chunks[0]["distance"] > DISTANCE_THRESHOLD:
        return {
            "answer": (
                "No encontré información suficiente en los documentos "
                "institucionales disponibles para responder esa pregunta. "
                "Te recomiendo consultarlo directamente con la Dirección de "
                "Escuela."
            ),
            "sources": [],
            "chunks": chunks,
        }

    context = "\n\n---\n\n".join(
        f"[Fuente: {c['source']}]\n{c['text']}" for c in chunks
    )

    answer = generate_answer(question, context)
    sources = sorted(set(c["source"] for c in chunks))

    return {
        "answer": answer,
        "sources": sources,
        "chunks": chunks,
    }


if __name__ == "__main__":
    # Modo consola rápido para probar sin levantar Streamlit
    while True:
        q = input("\nPregunta (o 'salir'): ")
        if q.lower() in ("salir", "exit", "q"):
            break
        result = answer_question(q)
        print("\nRESPUESTA:", result["answer"])
        print("FUENTES:", result["sources"])
