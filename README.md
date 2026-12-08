# Scene2Genre-LLM - Clasificador de Géneros Audiovisuales

Clasificación multilabel de géneros a partir de la sinopsis de películas y series. El repositorio tiene dos partes:

1. **Scene2Genre** (baseline; proyecto anterior del mismo equipo): modelo híbrido con embeddings (`all-MiniLM-L6-v2`) + TF-IDF sobre lemas de spaCy → `OneVsRest(LogisticRegression)`.
2. **Scene2Genre-LLM** (proyecto final de Grandes Modelos de Lenguaje): compara ese modelo (baseline) con **FLAN-T5-base** en dos variantes, **prompting (zero-shot)** y **LoRA**, sobre el mismo split deduplicado y el mismo test.

Todos los modelos conservan como máximo **5 géneros por título** (límite decidido con validación; se puede reducir en la app).

Incluye una app en Streamlit con métricas de test por modelo, predicción interactiva con los tres modelos y la **comparación de modelos**.

## Resultados (test, 1 296 títulos, máximo 5 géneros por título)

| Modelo | F1 macro | F1 micro | Precisión | Recall | Salidas inválidas |
|---|---|---|---|---|---|
| Trivial (siempre Drama + Comedy) | 0,042 | 0,342 | 0,401 | 0,298 | 0 % |
| Baseline híbrido | 0,459 | 0,530 | 0,599 | 0,476 | 0 % |
| FLAN-T5-base zero-shot (prompt v2) | 0,152 | 0,296 | 0,324 | 0,272 | 0,6 % |
| **FLAN-T5-base + LoRA** (r = 16, lr = 1e-3, 5 épocas) | **0,490** | **0,598** | 0,556 | **0,646** | 0 % |

- LoRA supera al baseline en F1 macro por **+0,030** (IC 95 % bootstrap [+0,0002 ; +0,061]): la ventaja es marginal.
  En F1 micro la ventaja es más clara (+0,068).
- El resultado depende del límite de géneros: con 3 géneros por título el baseline supera a LoRA (0,444 frente a 0,425).
  El límite de 5 se eligió con validación (`cap_sensitivity.py`).
- Las decisiones (prompt, hiperparámetros de LoRA, umbrales, límite) se tomaron con validación; el test no se usó para decidir.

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
├── prepare_data.py         # Paso 3 | deduplica, limpia y divide 70/15/15 (data/)
├── train.py                # Paso 4 | baseline híbrido → models/ y results/
├── flan_zeroshot.py        # Paso 5 | FLAN-T5-base solo con prompt
├── flan_lora.py            # Paso 5 | FLAN-T5-base + LoRA (entrena)
├── flan_lora_eval.py       # Paso 5c | evalúa un adapter ya entrenado (test final, sin reentrenar)
├── compare.py              # Paso 6 | tablas de comparación → results/
├── cap_sensitivity.py      # Paso 6b | F1 según el límite de géneros por título (todos los modelos)
├── src/
│   ├── preprocessing.py    # Preprocesamiento con spaCy
│   ├── model_utils.py      # Carga de modelos y predicción (híbrido y FLAN-T5)
│   ├── eval_utils.py       # Datos, métricas, parser de salidas, bootstrap y MLflow
│   └── flan_common.py      # Prompts y generación de FLAN-T5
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

Elimina los duplicados exactos, limpia las sinopsis y divide 70/15/15 con estratificación multietiqueta. Guarda `data/clean.csv`, `data/split.json` y `data/genres.json`. **Todos los modelos usan este mismo split.** Se ejecuta una sola vez.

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

### Paso 6 - Comparar los modelos

```bash
uv run python compare.py --zeroshot <prompt ganador>
```

Genera en `results/`: la tabla de métricas, el F1 por género, el intervalo bootstrap de las diferencias, los títulos corregidos y dañados, y una muestra de 30 errores para clasificar a mano (`errores_para_revision.csv`).

### Paso 6b - Límite de géneros por título (sensibilidad)

El baseline y el parser de FLAN-T5 conservan como máximo N géneros por título. Para que la comparación sea justa, N debe ser el mismo en todos los modelos y decidirse con **validación**:

```bash
uv run python train.py        # una vez, para guardar las probabilidades del baseline
uv run python cap_sensitivity.py --split val --lora <run de LoRA en val> --zeroshot zeroshot_v2
uv run python cap_sensitivity.py --split test        # para el informe (no genera nada nuevo)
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
uv run python compare.py --zeroshot v2
uv run python cap_sensitivity.py --split test
uv run streamlit run app.py
```

### Protocolo de evaluación

- Las decisiones (prompt, hiperparámetros de LoRA, umbrales) se toman con **validación**.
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

`torch` se instala desde el índice CUDA 12.6 de PyTorch, configurado en `pyproject.toml` (`[tool.uv.sources]` y `[[tool.uv.index]]`).