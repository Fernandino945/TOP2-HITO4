"""
src/ollama_client.py
Cliente delgado para hablar con la API local de Ollama.
No usamos LangChain a propósito: el objetivo de la evaluación es demostrar
comprensión de cada paso (embeddings, prompt, llamada al LLM), no esconderlos
detrás de un framework.
"""

import requests
from typing import List

from config import OLLAMA_HOST, EMBEDDING_MODEL, LLM_MODEL, LLM_TEMPERATURE


def get_embedding(text: str) -> List[float]:
    """Genera el embedding de un texto usando el modelo configurado en Ollama."""
    response = requests.post(
        f"{OLLAMA_HOST}/api/embeddings",
        json={"model": EMBEDDING_MODEL, "prompt": text},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["embedding"]


def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """Genera embeddings para una lista de textos (uno por uno; la API de
    Ollama no soporta batch nativo para /api/embeddings)."""
    return [get_embedding(t) for t in texts]


def generate_answer(question: str, context: str) -> str:
    """
    Llama al LLM generativo con la pregunta del usuario + el contexto
    recuperado desde la base vectorial. El prompt instruye explícitamente al
    modelo a no inventar información fuera del contexto (mitiga alucinaciones
    y cubre el requisito de "manejar preguntas sin respuesta documental").
    """
    prompt = f"""Eres un asistente académico de la universidad. Responde la
pregunta del estudiante usando EXCLUSIVAMENTE la información del CONTEXTO
entregado abajo. Si el contexto no contiene información suficiente para
responder, indica explícitamente que no tienes esa información en los
documentos disponibles y sugiere consultar a la Dirección de Escuela. No
inventes datos, números ni plazos que no aparezcan en el contexto.

CONTEXTO:
{context}

PREGUNTA:
{question}

RESPUESTA:"""

    response = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "temperature": LLM_TEMPERATURE,
            "stream": False,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["response"].strip()
