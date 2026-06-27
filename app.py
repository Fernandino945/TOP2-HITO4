"""
app.py
Interfaz de usuario (Streamlit) del Asistente Académico RAG.

Ejecutar con:
    streamlit run app.py

Requisito previo: haber corrido `python ingest.py` al menos una vez para
poblar la base vectorial.
"""

import streamlit as st
from rag_pipeline import answer_question
from config import LLM_MODEL, EMBEDDING_MODEL

st.set_page_config(page_title="Asistente Académico RAG", page_icon="🎓")

st.title("🎓 Asistente Académico Universitario")
st.caption(
    f"RAG sobre reglamentos institucionales · Embeddings: `{EMBEDDING_MODEL}` · "
    f"LLM: `{LLM_MODEL}` (Ollama)"
)

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Escribe tu pregunta sobre reglamentos académicos...")

if question:
    with st.spinner("Buscando en los documentos y generando respuesta..."):
        result = answer_question(question)
    st.session_state.history.append((question, result))

for question, result in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        st.write(result["answer"])

        if result["sources"]:
            st.markdown("**📄 Fuentes utilizadas:** " + ", ".join(result["sources"]))

        with st.expander("🔍 Ver fragmentos recuperados (debug / transparencia)"):
            for i, chunk in enumerate(result["chunks"]):
                st.markdown(
                    f"**Fragmento {i + 1}** · fuente: `{chunk['source']}` · "
                    f"distancia: `{chunk['distance']:.4f}`"
                )
                st.text(chunk["text"])
                st.divider()

with st.sidebar:
    st.header("Acerca de este asistente")
    st.write(
        "Responde preguntas sobre reglamentos de asistencia, evaluaciones, "
        "titulación y el calendario académico, usando únicamente la "
        "información recuperada desde los documentos institucionales "
        "(arquitectura RAG)."
    )
    st.write("**Ejemplos de preguntas:**")
    st.markdown(
        "- ¿Cuál es el porcentaje mínimo de asistencia?\n"
        "- ¿Qué ocurre si repruebo una asignatura?\n"
        "- ¿Cuáles son los requisitos para titularme?\n"
        "- ¿Cuándo finaliza el semestre?\n"
        "- ¿Qué requisitos debo cumplir para titularme y qué sucede si no "
        "los cumplo?"
    )
