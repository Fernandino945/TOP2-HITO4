"""
debug_retrieval.py
Script de diagnóstico: muestra las distancias REALES que devuelve ChromaDB
para una pregunta, sin pasar por el filtro de umbral.
"""

import chromadb
from config import CHROMA_DIR, COLLECTION_NAME
from src.ollama_client import get_embedding

client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = client.get_collection(COLLECTION_NAME)

print(f"Métrica configurada en la colección: {collection.metadata}")
print(f"Total de fragmentos en la colección: {collection.count()}")

question = "¿Cuál es el horario de atención de la biblioteca?"
query_embedding = get_embedding(question)

results = collection.query(query_embeddings=[query_embedding], n_results=11)

print(f"\nPregunta: {question}\n")
for text, metadata, distance in zip(
    results["documents"][0], results["metadatas"][0], results["distances"][0]
):
    print(f"Distancia: {distance:.4f} | Fuente: {metadata['source']}")
    print(f"  Texto: {text[:100]}...")
    print()