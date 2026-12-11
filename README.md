# Scene2Genre-LLM - Clasificador de Géneros Audiovisuales

Clasificación multilabel de géneros a partir de la sinopsis de películas y series. El repositorio tiene dos partes:

1. **Scene2Genre** (baseline; proyecto anterior del mismo equipo): modelo híbrido con embeddings (`all-MiniLM-L6-v2`) + TF-IDF sobre lemas de spaCy → `OneVsRest(LogisticRegression)`.
2. **Scene2Genre-LLM** (proyecto final de Grandes Modelos de Lenguaje): compara ese modelo (baseline) con **FLAN-T5-base** en tres variantes, **prompting zero-shot**, **prompting few-shot** (k = 2, 4 y 8 ejemplos) y **LoRA**, y con **Claude Sonnet 5.5** (API de Anthropic) como referencia de un modelo grande sin entrenar, sobre el mismo split y el mismo test.

Todos los modelos conservan como máximo **5 géneros por título** (límite decidido con validación; se puede reducir en la app).

Incluye una app en Streamlit con métricas de test por modelo, predicción interactiva con los tres modelos y la **comparación de modelos**.

## Resultados (test, 1 296 títulos, máximo 5 géneros por título)

| Modelo | F1 macro | F1 micro | Precisión | Recall | Salidas inválidas |
|---|---|---|---|---|---|
| Trivial (siempre Drama + Comedy) | 0,042 | 0,342 | 0,401 | 0,298 | 0 % |
| Baseline híbrido | 0,459 | 0,530 | 0,599 | 0,476 | 0 % |
| FLAN-T5-base zero-shot (prompt v2) | 0,152 | 0,296 | 0,324 | 0,272 | 0,6 % |
| FLAN-T5-base few-shot (k = 4, prompt v2) | 0,215 | 0,311 | 0,298 | 0,325 | 0,4 % |
| FLAN-T5-base + LoRA (r = 16, lr = 1e-3, 5 épocas) | 0,490 | 0,598 | 0,556 | 0,646 | 0 % |
| **Claude Sonnet 5.5 zero-shot** (API, prompt v2) | **0,627** | **0,709** | **0,691** | **0,727** | 0 % |

- **Claude Sonnet 5.5 sin entrenar es el mejor modelo:** +0,138 de F1 macro frente a LoRA (IC 95 % [+0,105 ; +0,168]) y
  +0,168 frente al baseline. También es el mejor en géneros minoritarios (F1 medio 0,521, frente a 0,389 de LoRA).
  Costo: unos US$0,33 por cada 1 000 títulos con la Batch API (~260 tokens de entrada y 13 de salida por título) y
  0,52 s de latencia mediana por título en tiempo real.
- LoRA supera al baseline en F1 macro por **+0,030** (IC 95 % bootstrap [+0,0002 ; +0,061]): la ventaja es marginal.
  En F1 micro la ventaja es más clara (+0,068).
- **Few-shot** mejora al zero-shot en +0,063 de F1 macro (IC 95 % [+0,038 ; +0,086]), pero sigue muy por debajo del baseline.
  En validación, k = 2, 4 y 8 dieron 0,217, 0,225 y 0,211: más ejemplos no ayudan a FLAN-T5-base. Con k = 4 el prompt
  ocupa unos 424 tokens por título, frente a 173 en zero-shot (unas 2,5 veces más).
- El resultado depende del límite de géneros: con 3 géneros por título el baseline supera a LoRA (0,444 frente a 0,425).
  El límite de 5 se eligió con validación (`cap_sensitivity.py`). Sonnet no cambia con el límite: ya responde con 1 a 3 géneros.
- Las decisiones (prompt, k de few-shot, hiperparámetros de LoRA, umbrales, límite) se tomaron con validación; el test no se usó para decidir.

---

## Equipo

- Luis Jorge García Camargo
- Luis Eduardo Uribe
- Felipe Barreto Patiño

*Proyecto final - Grandes Modelos de Lenguaje, Maestría en Inteligencia Artificial*

---

## Estructura del proyecto

```
├── app.py                  # Streamlit (4 pestañas: intro, métricas por modelo, predicción, comparación)
├── deploy/                 # Despliegue en Streamlit Community Cloud (entrada + requirements.txt solo CPU)
├── .streamlit/config.toml  # Configuración de Streamlit
├── prepare_data.py         # Paso 3 | registros únicos, limpia y divide 70/15/15 (data/)
├── train.py                # Paso 4 | baseline híbrido → models/ y results/
├── flan_zeroshot.py        # Paso 5 | FLAN-T5-base solo con prompt
├── flan_lora.py            # Paso 5 | FLAN-T5-base + LoRA (entrena)
├── flan_lora_eval.py       # Paso 5c | evalúa un adapter ya entrenado (test final, sin reentrenar)
├── flan_fewshot.py         # Paso 5d | FLAN-T5-base few-shot (k ejemplos de un banco fijo de train)
├── claude_sonnet.py        # Paso 5e | Claude Sonnet 5.5 por la Batch API de Anthropic (zero-shot, mismo prompt)
├── lora_latency.py         # Paso 5f | latencia por título de FLAN-T5 + LoRA en GPU (300 títulos de validación)
├── .env.example            # Plantilla del .env con ANTHROPIC_API_KEY (el .env real no va a git)
├── compare.py              # Paso 6 | tablas de comparación → results/
├── error_analysis.py       # Paso 6b | análisis de errores de las salidas de los LLM → results/errores_llm*.csv
├── cap_sensitivity.py      # Paso 6b | F1 según el límite de géneros por título (todos los modelos)
├── src/
│   ├── preprocessing.py    # Preprocesamiento con spaCy
│   ├── model_utils.py      # Carga de modelos y predicción (híbrido y FLAN-T5)
│   ├── eval_utils.py       # Datos, métricas, parser de salidas, bootstrap y MLflow
│   ├── prompts.py          # Prompts (zero-shot y few-shot) y banco de ejemplos few-shot (sin torch)
│   └── flan_common.py      # Carga y generación de FLAN-T5
├── notebooks/
│   ├── KLUSTERS.xlsx                    # Dataset principal
│   ├── Scene2Genre_LLM.ipynb            # Ejecuta todo el flujo de principio a fin
│   └── ...                              # Notebook y CSV del proyecto original
├── data/                   # Split, lemas y embeddings (se generan con prepare_data.py y train.py; no van en git)
├── models/                 # Modelos finales: baseline, adapter LoRA (lora_final/) y flan_config.json
├── results/                # Tablas y predicciones de la comparación (sí van en git)
├── pyproject.toml
└── uv.lock
```

---

## Guía de instalación y ejecución

### Requisitos previos

- **Git** y conexión a internet (la primera ejecución descarga `all-MiniLM-L6-v2` y `google/flan-t5-base` de Hugging Face).
- **`uv`** (gestor de paquetes y entornos de Python). En Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

En macOS o Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`. Cerrar y volver a abrir la terminal, luego verificar con `uv --version`.

No hace falta instalar Python a mano: `uv` descarga la versión que pide el proyecto (`.python-version`).

- **GPU NVIDIA (opcional):** solo hace falta para reentrenar LoRA en un tiempo razonable. La app y la evaluación funcionan en CPU.

### Paso 1 - Clonar el repositorio (rama `LLMMIA`)

```bash
git clone -b LLMMIA https://github.com/ljgarciac-projects/NLP-DGO-Genre-Classification.git
cd NLP-DGO-Genre-Classification
```

La rama `LLMMIA` contiene el proyecto de Grandes Modelos de Lenguaje; `main` conserva el proyecto Scene2Genre original.

### Paso 2 - Crear el entorno e instalar dependencias

```bash
uv sync
```

Instala spaCy, SentenceTransformers, Streamlit, `torch` (con soporte CUDA 12.6), `transformers`, `peft`, MLflow y el modelo `en_core_web_sm`. La primera vez tarda varios minutos (`torch` pesa más de 2 GB).

Verificar si `torch` ve la GPU (opcional):

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`False` no impide usar el proyecto: todo funciona en CPU, solo que entrenar LoRA es mucho más lento.

### Ver la app sin reentrenar nada

El repositorio incluye los resultados (`results/`) y los modelos finales (`models/`), así que tras el Paso 2 la app ya funciona con sus cuatro pestañas:

```bash
uv run streamlit run app.py
```

La primera predicción con cada modelo descarga sus pesos de Hugging Face (MiniLM ~90 MB, FLAN-T5-base ~1 GB).
Los pasos 3 a 6 solo son necesarios para **reproducir** los experimentos.

### App publicada (Streamlit Community Cloud)

La app está desplegada desde la rama `LLMMIA`, con `deploy/streamlit_app.py` como archivo principal. Ese archivo ejecuta
el mismo `app.py` y hace que Community Cloud instale `deploy/requirements.txt` (torch solo CPU) en lugar del `uv.lock`
de la raíz (torch con CUDA, pensado para entrenar en GPU).

Para desplegar de nuevo: en [share.streamlit.io](https://share.streamlit.io) → **Create app** → repositorio
`ljgarciac-projects/NLP-DGO-Genre-Classification`, rama `LLMMIA`, archivo principal `deploy/streamlit_app.py`;
en **Advanced settings**, Python 3.14. En la nube no hay GPU: FLAN-T5 genera en CPU (unos segundos por sinopsis).

### Paso 3 - Preparar los datos

```bash
uv run python prepare_data.py
```

Conserva un registro por título, limpia las sinopsis y divide 70/15/15 con estratificación multietiqueta. Guarda `data/clean.csv`, `data/split.json` y `data/genres.json`. **Todos los modelos usan este mismo split.** Se ejecuta una sola vez.

### Paso 4 - Entrenar el baseline (modelo híbrido)

```bash
uv run python train.py
```

Calcula lemas y embeddings (solo la primera vez, quedan en `data/`), entrena el clasificador, ajusta los umbrales en validación y guarda los artefactos en `models/`. También deja las predicciones en `results/` y calcula la referencia trivial (siempre Drama y Comedy). Tarda entre 5 y 15 minutos.

### Paso 5 - FLAN-T5: zero-shot y LoRA

**5a. Zero-shot - elegir el prompt en validación** (pruebe antes con `--limit 20`):

```bash
uv run python flan_zeroshot.py --split val --prompt v1
uv run python flan_zeroshot.py --split val --prompt v2
```

**5b. LoRA - elegir los hiperparámetros en validación** (prueba rápida: `--limit 64 --epochs 1`). Configuraciones evaluadas en el proyecto (`--batch 4 --accum 4` hace que quepa en una GPU de 4 GB, con lote efectivo de 16):

```bash
uv run python flan_lora.py --r 8  --lr 1e-3 --epochs 3 --batch 4 --accum 4
uv run python flan_lora.py --r 16 --lr 1e-3 --epochs 5 --batch 4 --accum 4
```

Se elige la configuración con mayor F1 macro en validación (en el proyecto, `r = 16, lr = 1e-3, 5 épocas`; unos 60 minutos en una GTX 1650). Los resultados de cada corrida quedan en MLflow:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**5c. Evaluación final en test - una sola vez** (el script se detiene si se repite):

```bash
uv run python flan_zeroshot.py --split test --prompt <prompt ganador>
uv run python flan_lora_eval.py --adapter <carpeta del mejor adapter en models/> --split test
```

`flan_lora_eval.py` evalúa **el mismo adapter que se eligió con validación** (no reentrena) y lo copia a `models/lora_final/`, que es el que usa la app.

**5d. Few-shot - elegir k en validación.** El prompt v2 con k ejemplos resueltos de un banco **fijo y diverso** de train: los mismos ejemplos para todos los títulos, elegidos para cubrir el mayor número de géneros (con prioridad a los raros), de 25 a 45 palabras y 1 a 3 géneros. Los bancos están anidados (k = 2 ⊂ 4 ⊂ 8) y quedan en `results/fewshot_bank.json`. Con k = 8 el prompt ronda los 620 tokens (zero-shot: 164), así que el límite de entrada sube a 1 024; si un prompt no cabe se acortan los ejemplos, nunca la sinopsis a clasificar.

```bash
uv run python flan_fewshot.py --split val --k 8 --limit 20     # prueba rápida
uv run python flan_fewshot.py --split val --k 2
uv run python flan_fewshot.py --split val --k 4
uv run python flan_fewshot.py --split val --k 8
uv run python flan_fewshot.py --split test --k <el mejor>       # una sola vez
```

**5e. Claude Sonnet 5.5 (API de Anthropic).** `claude-sonnet-5-5` con el **mismo prompt v2** del zero-shot, respuesta en texto libre y el mismo parser, así que la tasa de salidas inválidas es comparable. No se razona antes de responder (`thinking: between_tools`, `effort: low`); Sonnet 5.5 no acepta `temperature`, así que la salida no es determinista y se reporta una sola corrida. Las llamadas van por la **Batch API** (50 % más barata; normalmente tarda minutos, como máximo 24 h). Costo esperado para validación + test (~2 600 títulos): **menos de US$1**.

1. Copiar `.env.example` como `.env` y poner la clave: `ANTHROPIC_API_KEY=sk-ant-...` (`.env` está en `.gitignore`).
2. Ejecutar:

```bash
uv run python claude_sonnet.py submit --split val --limit 5     # prueba rápida (centavos)
uv run python claude_sonnet.py collect --split val
uv run python claude_sonnet.py submit --split val
uv run python claude_sonnet.py collect --split val
uv run python claude_sonnet.py latency --n 20                   # latencia en tiempo real (la Batch API no la mide)
uv run python claude_sonnet.py submit --split test              # una sola vez
uv run python claude_sonnet.py collect --split test
```

`collect` espera a que termine el lote, guarda las salidas crudas en `results/claude/`, calcula las métricas y escribe tokens y costo en `results/costo_sonnet_v2_<split>.json`. Si algún título falla (errored/expired), cuenta como inválido; se puede reenviar solo lo que falló con `submit --retry-failed`.

### Paso 5f - Latencia de LoRA (para la tabla de costos)

```bash
uv run python lora_latency.py
```

Mide en lotes sobre 300 títulos de validación (no toca el test) y escribe `results/costo_lora_val.json`. Conviene correrlo con la GPU libre: si otro proceso la usa, la latencia sale inflada.

### Paso 6 - Comparar los modelos

```bash
uv run python compare.py --zeroshot <prompt ganador> --fewshot <k ganador> --sonnet
```

### Paso 6b - Análisis de errores de las salidas

```bash
uv run python error_analysis.py
```

Clasifica cada salida cruda del test: errores de formato (repetición, copia de la lista del prompt, más de 5 géneros, géneros fuera de la lista, inválida) y de contenido (acierto exacto, parcial, fallo total, falsos positivos y negativos por género). `results/errores_sonnet_fallo_total.csv` tiene la revisión manual de los títulos en que Sonnet no acierta ningún género (etiqueta dudosa, sinopsis insuficiente o error del modelo).

Genera en `results/`: la tabla de métricas, el F1 por género, el intervalo bootstrap de las diferencias (incluye few-shot frente a zero-shot y Sonnet frente a LoRA y al baseline), el costo por título (`costos.csv`: tokens, latencia y USD), los títulos corregidos y dañados, y una muestra de 30 errores para clasificar a mano (`errores_para_revision.csv`). `--fewshot` y `--sonnet` son opcionales.

### Paso 6b - Límite de géneros por título (sensibilidad)

El baseline y el parser de FLAN-T5 conservan como máximo N géneros por título. Para que la comparación sea justa, N debe ser el mismo en todos los modelos y decidirse con **validación**:

```bash
uv run python train.py        # una vez, para guardar las probabilidades del baseline
uv run python cap_sensitivity.py --split val --lora <run de LoRA en val> --zeroshot zeroshot_v2
uv run python cap_sensitivity.py --split test --fewshot fewshot_k<k>_v2 --sonnet sonnet_v2   # para el informe
```

### Paso 7 - Lanzar la aplicación Streamlit

```bash
uv run streamlit run app.py
```

Abre `http://localhost:8501`. La pestaña **Comparación de modelos** lee `results/`; la pestaña **Predicción** permite elegir entre el híbrido y FLAN-T5 (zero-shot o LoRA, si están disponibles).

---

### Resumen rápido

```bash
uv sync
uv run python prepare_data.py
uv run python train.py
uv run python flan_zeroshot.py --split val --prompt v1
uv run python flan_zeroshot.py --split val --prompt v2
uv run python flan_lora.py --r 8  --lr 1e-3 --epochs 3 --batch 4 --accum 4
uv run python flan_lora.py --r 16 --lr 1e-3 --epochs 5 --batch 4 --accum 4
uv run python cap_sensitivity.py --split val --lora lora_r16_lr0.001_e5_v1 --zeroshot zeroshot_v2
uv run python flan_zeroshot.py --split test --prompt v2
uv run python flan_lora_eval.py --adapter lora_r16_lr0.001_e5_v1 --split test
uv run python flan_fewshot.py --split val --k 2
uv run python flan_fewshot.py --split val --k 4
uv run python flan_fewshot.py --split val --k 8
uv run python flan_fewshot.py --split test --k <k ganador>
uv run python claude_sonnet.py submit --split val ;  uv run python claude_sonnet.py collect --split val
uv run python claude_sonnet.py submit --split test ; uv run python claude_sonnet.py collect --split test
uv run python lora_latency.py
uv run python compare.py --zeroshot v2 --fewshot <k ganador> --sonnet
uv run python cap_sensitivity.py --split test --fewshot fewshot_k<k ganador>_v2 --sonnet sonnet_v2
uv run streamlit run app.py
```

### Protocolo de evaluación

- Las decisiones (prompt, k de few-shot, hiperparámetros de LoRA, umbrales) se toman con **validación**.
- El **test** se usa una sola vez por configuración final: los scripts crean `results/.test_used_*` para evitar repetirlo.
- Todos los modelos reciben la misma sinopsis limpia (sin el título) y se miden con las mismas métricas (`src/eval_utils.py`): F1 macro (principal), F1 micro, precisión, recall y tasa de salidas inválidas.

### Seleccionar el intérprete en VS Code (opcional)

1. `Ctrl + Shift + P` → **Python: Select Interpreter**
2. Elegir `.venv\Scripts\python.exe` dentro de la carpeta del proyecto

### Solución de problemas comunes

| Problema | Solución |
|---|---|
| `uv: command not found` | Reiniciar la terminal tras instalar uv |
| Error al importar spaCy | Verificar que `uv sync` completó sin errores |
| `torch.cuda.is_available()` da `False` | Actualizar el driver de NVIDIA (`nvidia-smi` debe indicar CUDA 12.6 o superior). Sin GPU NVIDIA todo funciona en CPU |
| `uv sync` falla con `torch` en macOS | El índice de PyTorch con CUDA no tiene versiones para macOS: quitar de `pyproject.toml` la línea `torch = { index = "pytorch-cu126" }` y el bloque `[[tool.uv.index]]`, y repetir `uv sync` |
| La pestaña de predicción pide ejecutar `train.py` | Faltan los modelos en `models/`: ejecutar `prepare_data.py` y luego `train.py` |
| La app en la nube se reinicia o dice que superó los recursos | FLAN-T5 ocupa ~1 GB de RAM; la app mantiene uno solo a la vez. Evitar alternar seguido entre zero-shot y LoRA |
| Error de memoria de CUDA al entrenar LoRA | Bajar a `--batch 2 --accum 8` |
| Caracteres raros (`�`) en la terminal de Windows | Ejecutar `$env:PYTHONUTF8=1` antes de los comandos |
| La pestaña de comparación pide ejecutar `compare.py` | Completar los pasos 4 a 6 |
| «El test ya se usó para…» | Es el protocolo: el test se evalúa una sola vez. Use `--force` solo si fue un error |
| Tracebacks de `torchvision` en la terminal al abrir Streamlit | Inofensivos (Streamlit revisa módulos de `transformers` que no se usan). `.streamlit/config.toml` los evita |
| Puerto 8501 ocupado | `uv run streamlit run app.py --server.port 8502` |
| «No se encontró ANTHROPIC_API_KEY» | Crear `.env` en la raíz a partir de `.env.example` con la clave de la API de Anthropic |
| «Ya se envió un batch para …» | `claude_sonnet.py` evita pagar dos veces el mismo lote: ejecute `collect`, o use `--force` si de verdad quiere reenviarlo |
| El notebook falla con `ModuleNotFoundError` | El kernel no es el del proyecto: seleccione `.venv\Scripts\python.exe` como kernel (ver abajo) |

`torch` se instala desde el índice CUDA 12.6 de PyTorch, configurado en `pyproject.toml` (`[tool.uv.sources]` y `[[tool.uv.index]]`).