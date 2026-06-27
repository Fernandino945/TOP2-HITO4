"""
config.py
Configuración centralizada del sistema RAG.
Cambiar estos valores aquí afecta a todo el pipeline.
"""

import os

# --- Rutas ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "reglamentos_academicos"

# --- Chunking ---
# Justificación: los reglamentos están organizados en "Artículos" relativamente
# cortos (80-300 palabras). Un chunk de 800 caracteres suele capturar 1 artículo
# completo o 1-2 párrafos con contexto suficiente para responder una pregunta
# puntual, sin mezclar demasiados temas distintos en un mismo fragmento.
# El overlap de 150 caracteres (~18%) evita que una idea quede cortada justo en
# el límite entre dos chunks (ej. "el plazo es de 5..." | "...días hábiles").
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# --- Embeddings (Ollama) ---
OLLAMA_HOST = "http://localhost:11434"
EMBEDDING_MODEL = "nomic-embed-text"   # modelo de embeddings sugerido en la pauta

# --- Generación (LLM, Ollama) ---
LLM_MODEL = "llama3"   # alternativas: "gemma:7b", "mistral"
LLM_TEMPERATURE = 0.2  # baja temperatura: respuestas más ceñidas al contexto

# --- Recuperación ---
TOP_K = 4                      # cantidad de fragmentos a recuperar por consulta
DISTANCE_THRESHOLD = 0.35       # umbral de distancia coseno; sobre este valor,
                                # se considera que no hay evidencia suficiente
                                # en el corpus para responder (ver rag_pipeline.py)
