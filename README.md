
# 📚 NLP ChatDash

NLP ChatDash es un proyecto para construir un sistema de búsqueda y preguntas frecuentes (FAQ) indexadas a partir de documentos PDF.  
Ofrece una interfaz conversacional con **Gradio**, un panel de control en **Streamlit**.

## 🚀 Requisitos

- **Python ≥ 3.10** (se recomienda 3.12 o superior).
- [`uv`](https://docs.astral.sh/uv/) instalado globalmente. `uv` gestiona entornos virtuales y dependencias de forma determinista. Se instala con:

  ```bash
  pip install uv
  ```


* Las dependencias del proyecto están listadas en `requirements.txt` y se gestionan a través de `uv`.

## 🧰 Instalación y configuración

1. **Clona o descarga** este repositorio.

2. **Instala `uv`** de manera global (si no lo tienes ya):

   ```bash
   pip install uv
   ```

3. **Entra al directorio del proyecto**:

   ```bash
   cd nlp-chatdash
   ```

4. **Configura el entorno virtual y sincroniza dependencias** ejecutando:

   ```bash
   make setup
   ```

   Este comando ejecuta secuencialmente:

   * `uv init` para crear un entorno virtual controlado.
   * `uv add -r requirements.txt` para instalar todas las dependencias listadas.
   * `uv sync` para fijar versiones y generar el lockfile.

## 📂 Estructura del proyecto

```
nlp-chatdash/
├── app/
│   ├── api/            # API REST construida con FastAPI
│   ├── dashboard/      # Dashboard interactivo con Streamlit
│   ├── ui/             # Interfaz de usuario basada en Gradio
│   ├── features/       # Módulos para embeddings, indexado y búsqueda
│   ├── pipeline/       # Pipelines de ingestión, indexado y tópicos
│   ├── cli.py          # CLI (Typer) con comandos: build-index, eval, topics, ingest, etc.
│   └── config.py       # Configuración global (rutas, modelo, etc.)
├── data/
│   ├── docs/           # PDFs de entrada a indexar
│   └── artifacts/      # Artefactos generados (índices, embeddings, métricas)
├── Makefile            # Tareas automatizadas para ejecución rápida
└── requirements.txt    # Dependencias de Python
```

## ✅ Flujo típico de uso

1. **Prepara tus documentos**: coloca tus archivos PDF en el directorio `data/docs/` (o en una ruta personalizada).

2. **Construye el índice de preguntas frecuentes**:

   ```bash
   make train
   ```

   Este paso genera un índice RAG a partir de las preguntas/respuestas en tu corpus.

3. **Ingresa y indexa todos los documentos** para que se generen los tópicos y el índice de chunks:

   ```bash
   make init-corpus path=data/docs
   ```

   * `init-corpus` ingiere todos los PDFs en la ruta indicada (`path`), deduplicando por SHA, actualiza el registro, genera los tópicos (utilizando c‑TF‑IDF) y reconstruye el índice de chunks con embeddings.
   * Si omites el argumento `path`, el comando intentará utilizar la ruta por defecto definida en la configuración (`settings.DOCS_DIR_INIT`).

4. **Explora los resultados** utilizando alguna de las interfaces:

   * API REST: `make api` (FastAPI en `http://127.0.0.1:8000/docs`)
   * Dashboard Streamlit: `make dash` (por defecto en `http://localhost:8501`)
   * Interfaz conversacional Gradio: `make gradio` (por defecto en `http://127.0.0.1:7860`)

5. **Evalúa el índice de preguntas frecuentes** con el conjunto de prueba disponible (si existe):

   ```bash
   make eval
   ```

6. Para **actualizar únicamente los tópicos** (sin reindexar todo el corpus) puedes usar:

   ```bash
   make topics
   ```

## 🛠️ Comandos `make`

| Comando            | Descripción                                                                                                         |
| ------------------ | ------------------------------------------------------------------------------------------------------------------- |
| `make setup`       | Inicializa el entorno virtual con `uv`, instala y sincroniza las dependencias.                                      |
| `make api`         | Lanza la API REST con FastAPI en `http://127.0.0.1:8000/docs`.                                                      |
| `make dash`        | Inicia el dashboard de Streamlit en `http://localhost:8501`.                                                        |
| `make train`       | Construye o reentrena el índice de FAQs (RAG) a partir de los PDFs en `data/docs`.                                  |
| `make eval`        | Ejecuta la evaluación del índice entrenado sobre un conjunto de prueba.                                             |
| `make topics`      | Reconstruye los artefactos de tópicos (c‑TF‑IDF) a partir de los PDFs de entrada.                                   |
| `make gradio`      | Inicia la interfaz conversacional de Gradio en `http://127.0.0.1:7860`.                                             |
| `make ingest-path` | Ingiere todos los PDFs de una carpeta específica y actualiza los tópicos de forma incremental. Ejemplo:             |
|                    | `make ingest-path path=/mi/ruta/a/pdfs`.                                                                            |
| `make init-corpus` | Ingiere todos los PDFs en la ruta indicada (`path=<ruta>`), regenera los tópicos y reconstruye el índice de chunks. |
|                    | Si no se pasa `path`, utilizará el valor por defecto configurado (`settings.DOCS_DIR_INIT`).                        |
| `make pipeline`    | Ejecuta la secuencia completa: `train → eval → init-corpus → gradio`.                                               |

### ℹ️ Notas sobre los comandos

* Para ejecutar de forma rapida crear el entorno con **`make setup`** y luego ejecutar **`make pipeline** 

  ```bash
  make setup
  make pipeline
  ```

* **`make init-corpus`** regenera todo el corpus: copia los PDFs a `data/raw`, actualiza el registro, genera tópicos y reconstruye el índice de chunks.
  Es ideal para inicializar el proyecto o cuando se agregan muchos documentos de golpe.
  Puedes llamarlo de dos formas:


