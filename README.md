
# 📚 NLP ChatDash

NLP ChatDash es un proyecto para construir un sistema de búsqueda y FAQ indexado a partir de documentos PDF.  
Incluye una API con FastAPI, un dashboard en Streamlit, y una interfaz en Gradio para probar la búsqueda conversacional.

---

## 🚀 Requisitos

- Python **>=3.10** (ideal 3.12+)
- [`uv`](https://docs.astral.sh/uv/) instalado globalmente:
  ```bash
  pip install uv

	•	Dependencias listadas en requirements.txt



cd nlp-chatdash

Crea el entorno con uv:

make setup

Esto ejecuta:
	•	uv init → inicializa el entorno
	•	uv add -r requirements.txt → instala dependencias
	•	uv sync → sincroniza versiones

⸻

🛠️ Comandos disponibles

El proyecto define varios targets de Makefile. Puedes ejecutarlos con:

make <target>

1. API (FastAPI)

Lanza la API REST en el puerto 8000:

make api

Endpoint principal: http://127.0.0.1:8000/docs

⸻

2. Dashboard (Streamlit)

Lanza el dashboard en Streamlit (útil para explorar los índices):

make dash

Por defecto corre en http://localhost:8501.

⸻

3. Entrenamiento del índice

Construye/reentrena el índice de preguntas frecuentes a partir de documentos PDF en la carpeta data/docs:

make train

Esto genera artefactos en data/artifacts/.

⸻

4. Evaluación del modelo

Ejecuta la evaluación sobre el índice entrenado:

make eval


⸻

5. Interfaz Gradio

Lanza la interfaz conversacional en Gradio:

make gradio

Por defecto en http://127.0.0.1:7864.

⸻

📂 Estructura del proyecto

nlp-chatdash/
│── app/
│   ├── api/              # API FastAPI
│   ├── dashboard/        # Dashboard en Streamlit
│   ├── ui/               # Interfaz en Gradio
│   ├── features/         # Componentes: embeddings, clustering, topics
│   ├── pipeline/         # Pipelines de entrenamiento e inferencia
│   ├── cli.py            # CLI (build-index, eval)
│   └── config.py         # Configuración global
│
│── data/
│   ├── docs/             # PDFs de entrada
│   └── artifacts/        # Índices y artefactos generados
│
│── requirements.txt
│── Makefile
│── README.md




✅ Flujo típico de uso
	1.	Coloca tus PDFs en data/docs/
	2.	Corre make train para construir el índice
	3.	Levanta el dashboard con make dash o la UI en Gradio con make gradio
	4.	Explora las preguntas frecuentes y resultados desde la interfaz



## 📑 Tabla de comandos `make`

| Comando       | Descripción                                                                 |
|---------------|-----------------------------------------------------------------------------|
| `make setup`  | Inicializa el entorno virtual con `uv`, instala y sincroniza dependencias.  |
| `make api`    | Lanza la API con **FastAPI** en `http://127.0.0.1:8000/docs`.               |
| `make dash`   | Inicia el **dashboard Streamlit** en `http://localhost:8501`.               |
| `make train`  | Construye/reentrena el índice de FAQs a partir de los PDFs en `data/docs`.  |
| `make eval`   | Ejecuta la **evaluación** del índice entrenado.                             |
| `make gradio` | Lanza la interfaz **Gradio** en `http://127.0.0.1:7864`.                    |

