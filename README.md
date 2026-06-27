# Asistente RAG Académico Universitario

Sistema de Retrieval Augmented Generation (RAG) que responde preguntas sobre
reglamentos institucionales (asistencia, evaluaciones, titulación, calendario
académico) usando exclusivamente la documentación de `/data`.

## Arquitectura

```
Usuario -> Pregunta -> Embedding -> ChromaDB -> Top-K fragmentos -> LLM -> Respuesta + Fuentes
```

| Componente              | Tecnología                          |
|-------------------------|--------------------------------------|
| Embeddings              | Ollama (`nomic-embed-text`)          |
| Base vectorial          | ChromaDB (persistente, local)        |
| LLM generativo          | Ollama (`llama3` / `gemma:7b` / `mistral`) |
| Interfaz                | Streamlit                            |

## Requisitos previos

1. **Ollama** instalado y corriendo: https://ollama.com
2. Descargar los modelos necesarios:
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3
   ```
3. Python 3.10+

## Instalación

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución

1. **Indexar los documentos** (solo la primera vez, o cuando cambien los
   archivos en `/data`):
   ```bash
   python ingest.py
   ```
2. **Levantar la aplicación**:
   ```bash
   streamlit run app.py
   ```
3. Abrir el navegador en `http://localhost:8501` y preguntar, por ejemplo:
   - ¿Cuál es el porcentaje mínimo de asistencia?
   - ¿Qué ocurre si repruebo una asignatura?
   - ¿Cuáles son los requisitos para titularme?
   - ¿Cuándo finaliza el semestre?

También se puede probar por consola, sin interfaz, con:
```bash
python rag_pipeline.py
```

## Estructura del repositorio

```
rag-academico/
├── data/                     # Corpus documental (PDF/TXT/MD)
├── src/
│   ├── loaders.py            # Carga de documentos
│   ├── chunking.py           # Fragmentación con overlap
│   └── ollama_client.py      # Embeddings + generación (Ollama)
├── config.py                 # Configuración centralizada
├── ingest.py                 # Script de indexación
├── rag_pipeline.py           # Recuperación + generación
├── app.py                    # Interfaz Streamlit
└── requirements.txt
```

## Manejo de preguntas sin respuesta en el corpus

Si la distancia del fragmento más relevante supera el umbral configurado en
`config.py` (`DISTANCE_THRESHOLD`), el sistema responde indicando que no
encontró información suficiente, sin invocar al LLM con contexto irrelevante.
Adicionalmente, el prompt de generación instruye al modelo a no inventar
información fuera del contexto entregado.
