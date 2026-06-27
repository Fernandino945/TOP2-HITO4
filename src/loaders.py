"""
src/loaders.py
Ingesta documental: carga archivos PDF, TXT y Markdown desde un directorio
y los devuelve como texto plano listo para chunking.
"""

import os
from typing import List, Tuple


def _load_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    text_parts = []
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    return "\n".join(text_parts)


def _load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


SUPPORTED_EXTENSIONS = {
    ".pdf": _load_pdf,
    ".txt": _load_text,
    ".md": _load_text,
}


def load_documents(data_dir: str) -> List[Tuple[str, str]]:
    """
    Recorre `data_dir` y carga todos los archivos con extensión soportada.
    Devuelve una lista de tuplas (nombre_archivo, texto_completo).
    """
    documents = []
    for filename in sorted(os.listdir(data_dir)):
        ext = os.path.splitext(filename)[1].lower()
        loader = SUPPORTED_EXTENSIONS.get(ext)
        if loader is None:
            continue
        path = os.path.join(data_dir, filename)
        try:
            text = loader(path)
        except Exception as e:
            print(f"[WARN] No se pudo leer {filename}: {e}")
            continue
        if text.strip():
            documents.append((filename, text))
    return documents
