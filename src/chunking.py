"""
src/chunking.py
Fragmentación (chunking) de documentos con solapamiento (overlap).

Implementación manual (sin librerías de terceros) para que el equipo pueda
explicar exactamente cómo funciona el algoritmo en la presentación.
"""

from typing import List


def split_into_chunks(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Divide un texto en fragmentos de tamaño aproximado `chunk_size` caracteres,
    con un solapamiento de `chunk_overlap` caracteres entre fragmentos
    consecutivos.

    Estrategia:
    1. Se intenta cortar en un salto de párrafo o punto cercano al límite del
       chunk, para no partir una frase a la mitad.
    2. Si no se encuentra un buen punto de corte, se corta directamente en
       `chunk_size`.
    3. El siguiente chunk retrocede `chunk_overlap` caracteres respecto al
       final del anterior, para preservar contexto entre fragmentos.
    """
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            # Buscar el mejor punto de corte cerca del límite (párrafo > frase)
            search_window = text[start:end]
            cut = max(search_window.rfind("\n\n"), search_window.rfind(". "))
            if cut > chunk_size * 0.5:  # solo si el corte no deja un chunk muy chico
                end = start + cut + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        start = end - chunk_overlap  # retroceder para generar el overlap
        if start < 0:
            start = 0

    return chunks


def chunk_document(text: str, source: str, chunk_size: int, chunk_overlap: int) -> List[dict]:
    """
    Aplica split_into_chunks y devuelve cada fragmento junto con sus metadatos
    (fuente y posición), listos para indexar en la base vectorial.
    """
    raw_chunks = split_into_chunks(text, chunk_size, chunk_overlap)
    return [
        {
            "text": chunk,
            "metadata": {"source": source, "chunk_index": i},
        }
        for i, chunk in enumerate(raw_chunks)
    ]
