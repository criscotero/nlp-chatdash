“AI Support Suite”, se organiza en varias pestañas que agrupan las funciones de búsqueda, carga e interacción. A continuación se describen las secciones principales y los modos de chat disponibles:

### 📌 Pestañas y secciones

1. **FAQ Chat (RAG)**

   * Incluye una interfaz de chat en la que puedes dialogar con el índice de preguntas frecuentes (FAQ).
   * Permite ajustar tres parámetros mediante deslizadores:

     * `τ (tau)` controla el umbral de similitud para la recuperación de respuestas.
     * `Top‑K` indica cuántas evidencias se consideran.
     * `Umbral de confianza` define cuándo el modelo se abstiene de responder por baja confianza.
   * Un interruptor `debug` muestra información adicional (confianza, pregunta de referencia) cuando está activado.
   * Dentro de esta misma pestaña hay una subsección **“Buscar en FAQs (Top‑K sin chat)”** que permite lanzar consultas puntuales sin conversación: escribes la pregunta, ajustas τ y `Top‑K`, y obtienes la respuesta y los datos de depuración en un cuadro de texto.

2. **Docs Q&A (RAG PDFs)**

   * Pensado para consultas sobre tus PDFs indexados.
   * Permite establecer el número de fragmentos (`Top‑K chunks`) y el umbral de similitud `τ`.
   * Tras escribir la pregunta, el sistema devuelve una respuesta sintetizada y una lista de evidencias en formato JSON (chunks recuperados y sus similitudes).

3. **Subir PDFs e indexar**

   * Permite cargar uno o varios PDF.
   * Al hacer clic en “Guardar + Recalcular Tópicos + Indexar”, los archivos se deduplican, se añaden al corpus y se reconstruyen los tópicos e índices.
   * Un cuadro de estado informa cuántos documentos se guardaron y cuántos se omitieron por duplicados.

4. **CHAT: FAQs + DOCs + ChatGPT**

   * Ofrece un chat unificado donde puedes combinar fuentes de respuesta: preguntas frecuentes, documentos PDF y un modelo comercial (ChatGPT).
   * Incluye tres casillas para habilitar cada fuente:

     * **Usar FAQ**: consulta solo el índice de preguntas frecuentes.
     * **Usar Documentos (RAG)**: habilita la búsqueda en los PDFs cargados.
     * **Usar ChatGPT con Documentos**: tras recuperar los fragmentos relevantes de los documentos, genera una respuesta más elaborada con ChatGPT.


5. **Dashboard**

   * Muestra un panel de control embebido (Streamlit) con métricas de los documentos, latencias y resúmenes de tópicos.
   * Incluye un botón para abrir el dashboard en otra pestaña y un iframe para visualizarlo directamente en la interfaz.

6. **Admin**

   * Orientado a mantenimiento del índice de FAQ.
   * Permite subir un CSV con columnas `question` y `answer` para reentrenar el índice; si el archivo `faqs_train.csv` ya existe, concatena los datos nuevos.

### 💬 Modos de chat

El comportamiento del chat unificado depende de las casillas seleccionadas:

* **Modo FAQ**: si solo marcas “Usar FAQ” (o si ninguna casilla de documentos está marcada), el sistema responde utilizando exclusivamente el índice de preguntas frecuentes.
* **Modo Documentos**: si activas “Usar Documentos (RAG)” pero dejas desmarcado “Usar ChatGPT”, el bot recupera fragmentos relevantes de tus PDFs y responde basándose en esa evidencia sin pasar por ChatGPT.
* **Modo Documentos + ChatGPT**: si marcas ambas casillas, primero se consultan los documentos y luego se genera una respuesta más detallada con el modelo de lenguaje (ChatGPT) usando esos fragmentos como contexto.

