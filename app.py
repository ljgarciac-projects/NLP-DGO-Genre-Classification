import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from sklearn.metrics import precision_recall_fscore_support
from sklearn.preprocessing import MultiLabelBinarizer

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Scene2Genre-LLM | Grandes Modelos de Lenguaje",
    page_icon="🎬",
    layout="wide",
)

COMPARE_DIR = Path(__file__).parent / "results"   # tablas que generan train.py y compare.py

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📖  Introducción", "📊  Métricas por modelo", "🎬  Predicción de géneros", "⚖️  Comparación de modelos"]
)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 - INTRODUCCIÓN
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.title("Scene2Genre-LLM")
    st.subheader("Clasificación multietiqueta de géneros audiovisuales: modelo híbrido vs. FLAN-T5 (prompting y LoRA)")

    st.markdown(
        """
        Este sistema predice los géneros de una película o serie a partir de su **sinopsis en inglés**.
        Es el proyecto final de la asignatura **Grandes Modelos de Lenguaje** (Maestría en Inteligencia Artificial):
        compara el modelo híbrido de Scene2Genre (el *baseline*) con **FLAN-T5-base** usado de dos formas,
        *prompting* (zero-shot) y ajuste eficiente con **LoRA**, sobre el mismo split y con las mismas métricas.

        ---
        """
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Los modelos comparados")
        st.markdown(
            """
            | Modelo | Qué es | Qué se entrena |
            |---|---|---|
            | **Baseline híbrido** | Embeddings `all-MiniLM-L6-v2` + TF-IDF sobre lemas -> `OneVsRest(LogisticRegression)` con umbral por género | El clasificador y los umbrales |
            | **FLAN-T5 zero-shot** | `google/flan-t5-base` con un *prompt* que incluye la lista de los 27 géneros | Nada: solo el prompt |
            | **FLAN-T5 + LoRA** | El mismo modelo con un adaptador LoRA (r = 16, 0,71 % de los parámetros) | Solo el adaptador |

            El híbrido ordena los géneros por **probabilidad**; FLAN-T5 **genera una lista de texto** que se valida contra los
            27 géneros. En todos los casos se conserva un máximo de **5 géneros por título**, ajustable en la pestaña de predicción.
            """
        )

        with st.expander("Baseline híbrido: pipeline paso a paso"):
            st.markdown(
                """
                1. **Preprocesamiento con spaCy (`en_core_web_sm`)**
                   - Normalización unicode y limpieza de metadatos (`::autor`)
                   - NER: nombres -> `_PERSON_`, fechas -> `_DATE_`, números -> `_NUMBER_`, etc.
                   - Lematización filtrada por PoS: solo `NOUN`, `PROPN`, `VERB`, `ADJ`
                   - Stopwords eliminadas (excepciones: *no, not, never, without, against*)

                2. **Extracción de features**
                   - Embeddings de 384 dimensiones con `SentenceTransformer`
                   - TF-IDF: hasta 30 000 features, n-gramas 1–3, `sublinear_tf=True`

                3. **Escalado y fusión**
                   - `StandardScaler` sobre embeddings (preserva escala relativa)
                   - Concatenación `hstack([embeddings, tfidf])`
                   - `MaxAbsScaler` sobre la matriz final combinada

                4. **Clasificación multilabel**
                   - `OneVsRestClassifier(LogisticRegression)` - un clasificador por género
                   - `class_weight="balanced"` para manejar el desbalance de clases
                   - **Threshold por género**: ajustado sobre el set de validación (máx. F1)

                5. **Decodificación de predicciones**
                   - Siempre se incluye el género de mayor probabilidad
                   - Se agregan géneros con prob ≥ 80 % de la del género principal
                   - Máximo 5 géneros por título (ajustable)
                """
            )

    with col_b:
        st.markdown("### Cómo llega cada modelo a la predicción")
        st.graphviz_chart(
            """
            digraph G {
              rankdir=LR; bgcolor="transparent"; nodesep=0.25;
              node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fontcolor="white", color="#555555"];
              edge [color="#9aa0a6"];
              S [label="Sinopsis\\n(inglés)", fillcolor="#455a64"];
              subgraph cluster_h { label="Baseline híbrido"; fontname="Helvetica"; fontcolor="#9aa0a6"; color="#9aa0a6";
                L [label="spaCy:\\nlemas", fillcolor="#1f77b4"];
                T [label="TF-IDF", fillcolor="#1f77b4"];
                E [label="Embeddings\\nMiniLM", fillcolor="#1f77b4"];
                C [label="OneVsRest LogReg\\n+ umbral por género", fillcolor="#1f77b4"];
              }
              subgraph cluster_f { label="FLAN-T5-base"; fontname="Helvetica"; fontcolor="#9aa0a6"; color="#9aa0a6";
                P [label="Prompt +\\nlista de 27 géneros", fillcolor="#2e7d32"];
                Z [label="Zero-shot", fillcolor="#2e7d32"];
                R [label="+ adaptador LoRA", fillcolor="#2e7d32"];
                X [label="Texto: lista\\nde géneros", fillcolor="#2e7d32"];
                V [label="Validar contra\\nlos 27 géneros", fillcolor="#2e7d32"];
              }
              O [label="Géneros predichos\\n(máx. 5)", fillcolor="#c62828"];
              S -> L -> T -> C; S -> E -> C; C -> O;
              S -> P; P -> Z -> X; P -> R -> X; X -> V -> O;
            }
            """,
            width="stretch",
        )

        st.markdown("### Dataset y splits")
        st.markdown(
            """
            | Conjunto | Títulos | Uso |
            |---|---|---|
            | **Train** | 5 990 (70 %) | Ajuste: clasificador del híbrido y adaptador LoRA |
            | **Validación** | 1 318 (15 %) | Decisiones: umbrales, prompt, hiperparámetros de LoRA y límite de géneros |
            | **Test** | 1 296 (15 %) | Evaluación final; no se usa para decidir nada |

            - **Fuente:** `KLUSTERS.xlsx` - 11 240 filas, 10 083 con sinopsis y géneros, **8 604 títulos únicos**
              tras eliminar 1 479 duplicados exactos
            - **Split:** estratificación multietiqueta iterativa (el mismo para todos los modelos)
            - **Géneros:** 27 categorías (Action, Comedy, Drama, Horror, Sci-Fi…)
            - **Modelos base:** `all-MiniLM-L6-v2` y `google/flan-t5-base` (Hugging Face)
            """
        )

        st.markdown("### Equipo")
        st.markdown(
            """
            - Luis Jorge García Camargo
            - Luis Eduardo Uribe
            - Felipe Barreto Patiño

            *Proyecto final - Grandes Modelos de Lenguaje*
            *Maestría en Inteligencia Artificial*
            """
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 - MÉTRICAS
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.title("Métricas por modelo")

    pred_path = COMPARE_DIR / "test_predicciones.csv"
    if not pred_path.exists():
        st.warning("Aún no hay predicciones de test. Ejecuta los pasos de entrenamiento y luego:")
        st.code("uv run python compare.py", language="bash")
    else:
        info = json.loads((COMPARE_DIR / "info.json").read_text()) if (COMPARE_DIR / "info.json").exists() else {}
        todos = pd.read_csv(pred_path, keep_default_na=False)       # keep_default_na: una predicción vacía no es «nan»
        modelos = list(dict.fromkeys(todos["modelo"]))
        modelo = st.selectbox(
            "Modelo",
            modelos,
            index=modelos.index("Baseline híbrido") if "Baseline híbrido" in modelos else 0,
        )
        df = todos[todos["modelo"] == modelo]
        st.caption(
            f"Métricas sobre el **test** ({len(df):,} títulos, nunca usados para decidir) con un máximo de "
            f"{info.get('max_labels', 5)} géneros por título."
        )

        def parse_col(x):
            return [g.strip() for g in str(x).split(",") if g.strip()]

        true_genres = df["true_genres"].apply(parse_col).tolist()
        pred_genres = df["predicted_genres"].apply(parse_col).tolist()
        all_genres = sorted(set(g for genres in true_genres + pred_genres for g in genres))
        mlb = MultiLabelBinarizer(classes=all_genres)
        y_true = mlb.fit_transform(true_genres)
        y_pred = mlb.transform(pred_genres)

        prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
        metrics_df = pd.DataFrame(
            {
                "Género": all_genres,
                "Precision": prec.round(2),
                "Recall": rec.round(2),
                "F1-Score": f1.round(2),
                "Support": sup.astype(int),
            }
        )
        avgs = {
            avg: precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
            for avg in ("micro", "macro", "weighted")
        }

        # ── Summary cards ──────────────────────────────────────────────────
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("Micro F1",    f"{avgs['micro'][2]:.3f}")
        c2.metric("Macro F1",    f"{avgs['macro'][2]:.3f}")
        c3.metric("Weighted F1", f"{avgs['weighted'][2]:.3f}")
        c4.metric("Micro P",     f"{avgs['micro'][0]:.3f}")
        c5.metric("Micro R",     f"{avgs['micro'][1]:.3f}")
        c6.metric("Géneros",     str(len(metrics_df)))

        st.markdown("---")

        # ── Bar chart + table ──────────────────────────────────────────────
        col_chart, col_table = st.columns([1.6, 1])

        with col_chart:
            sorted_df = metrics_df.sort_values("F1-Score", ascending=True)
            colors = [
                "#2ecc71" if v >= 0.70 else "#f39c12" if v >= 0.50 else "#e74c3c"
                for v in sorted_df["F1-Score"]
            ]
            fig = go.Figure(
                go.Bar(
                    x=sorted_df["F1-Score"],
                    y=sorted_df["Género"],
                    orientation="h",
                    marker_color=colors,
                    text=sorted_df["F1-Score"].map("{:.2f}".format),
                    textposition="outside",
                )
            )
            fig.update_layout(
                title="F1-Score por Género",
                xaxis_title="F1-Score",
                xaxis_range=[0, 1.15],
                height=700,
                margin=dict(l=10, r=80, t=50, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch")

        with col_table:
            st.markdown("### Detalle por género")

            def color_f1(val):
                if val >= 0.70:
                    return "background-color:#c6efce;color:#276221"
                elif val >= 0.50:
                    return "background-color:#ffeb9c;color:#9c5700"
                return "background-color:#ffc7ce;color:#9c0006"

            styled = (
                metrics_df.sort_values("F1-Score", ascending=False)
                .style
                .map(color_f1, subset=["F1-Score"])
                .format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1-Score": "{:.2f}"})
            )
            st.dataframe(styled, width="stretch", height=700)

        st.markdown("---")

        # ── Precision vs Recall scatter ────────────────────────────────────
        st.markdown("### Precision vs. Recall por género")
        fig2 = px.scatter(
            metrics_df,
            x="Recall",
            y="Precision",
            text="Género",
            size="Support",
            color="F1-Score",
            color_continuous_scale="RdYlGn",
            hover_data={"F1-Score": ":.2f", "Support": True},
            title="Precision vs. Recall  (tamaño = support | color = F1)",
            range_x=[-0.05, 1.05],
            range_y=[-0.05, 1.05],
        )
        fig2.update_traces(textposition="top center", textfont_size=10)
        fig2.add_shape(
            type="line", x0=0, y0=0, x1=1, y1=1,
            line=dict(color="gray", dash="dash", width=1),
        )
        fig2.update_layout(height=520, plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, width="stretch")

        # ── Umbrales (solo el baseline híbrido los usa) ────────────────────
        thr_path = COMPARE_DIR / "baseline_thresholds.json"
        if modelo == "Baseline híbrido" and thr_path.exists():
            st.markdown("---")
            st.markdown("### Umbrales del baseline híbrido (ajustados en validación)")
            thr_df = pd.DataFrame(json.loads(thr_path.read_text()).items(), columns=["genre", "best_threshold"])
            thr_df = thr_df.sort_values("best_threshold", ascending=False)
            fig3 = px.bar(
                thr_df,
                x="genre",
                y="best_threshold",
                title="Umbral de clasificación por género",
                labels={"genre": "Género", "best_threshold": "Threshold"},
                color="best_threshold",
                color_continuous_scale="Blues",
            )
            fig3.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="0.5 (referencia)")
            fig3.update_layout(height=400, xaxis_tickangle=-45, plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig3, width="stretch")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 - PREDICCIÓN
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.title("Predicción de Géneros")

    from src.model_utils import models_exist, load_artifacts, predict_genres

    if not models_exist():
        st.warning(
            "No se encontraron los artefactos del modelo entrenado. "
            "Ejecuta el script de entrenamiento primero:"
        )
        st.code("uv run python prepare_data.py\nuv run python train.py", language="bash")
        st.info(
            "El entrenamiento tarda ~5-10 minutos dependiendo del hardware. "
            "Una vez completado, recarga esta página."
        )
    else:
        @st.cache_resource(show_spinner="Cargando spaCy...")
        def get_nlp():
            from src.preprocessing import load_spacy_model
            return load_spacy_model()

        @st.cache_resource(show_spinner="Cargando SentenceTransformer...")
        def get_emb_model():
            from sentence_transformers import SentenceTransformer
            return SentenceTransformer("all-MiniLM-L6-v2")

        @st.cache_resource(show_spinner="Cargando modelo clasificador...")
        def get_artifacts():
            return load_artifacts()

        nlp = get_nlp()
        emb_model = get_emb_model()
        artifacts = get_artifacts()

        # ── Selector de modelo: el híbrido de Scene2Genre o los modelos FLAN-T5 (si están disponibles) ──
        from src.eval_utils import parse_generation
        from src.model_utils import flan_options, generate_flan_raw, load_flan
        HYBRID = "Híbrido (baseline)"
        model_choice = st.radio("Modelo", [HYBRID] + flan_options(), horizontal=True)
        if len(flan_options()) == 0:
            st.caption("Los modelos FLAN-T5 no están disponibles: faltan `torch`/`transformers` o aún no se entrenó el adaptador LoRA.")
        genres_all = [str(g) for g in artifacts["mlb"].classes_]

        @st.cache_resource(max_entries=1, show_spinner="Cargando FLAN-T5 (la primera vez tarda)...")   # un solo FLAN-T5 en memoria
        def get_flan(name):
            return load_flan(name)

        def flan_raw(name, text):
            """Genera una sola vez por (modelo, texto); cambiar el límite de géneros no vuelve a generar."""
            cache = st.session_state.setdefault("flan_cache", {})
            if (name, text) not in cache:
                tok, flan = get_flan(name)
                cache[(name, text)] = generate_flan_raw(text, tok, flan, genres_all, name)
            return cache[(name, text)]

        st.markdown(
            "Ingresa la sinopsis de una película o serie **en inglés** para predecir sus géneros."
        )

        # ── Sample plots ───────────────────────────────────────────────────
        SAMPLES = {
            "(ninguno)": "",
            "Acción / Thriller": (
                "A former CIA operative is forced out of retirement when his daughter is "
                "kidnapped by a powerful criminal organization. Using his deadly skills and "
                "relentless determination, he hunts down the kidnappers across Europe."
            ),
            "Comedia romántica": (
                "Two awkward strangers are repeatedly thrown together by fate during a series "
                "of increasingly ridiculous misadventures in New York City. Despite their best "
                "efforts to avoid each other, they slowly realize they may have been falling "
                "in love all along."
            ),
            "Terror sobrenatural": (
                "A family moves into a remote farmhouse only to discover it was built on an "
                "ancient burial ground. As supernatural events escalate and members of the "
                "family begin to act strangely, the youngest daughter must uncover the dark "
                "secret before it consumes them all."
            ),
            "Ciencia ficción": (
                "In the year 2157, a crew of astronauts aboard a damaged spacecraft must "
                "navigate through a wormhole to find a new habitable planet for mankind. "
                "When they discover an alien signal, they realize they are not alone in "
                "the universe."
            ),
            "Drama histórico": (
                "Based on a true story. During World War II, a brilliant mathematician "
                "leads a secret team tasked with breaking the enemy's unbreakable encryption "
                "machine. Racing against time, he must overcome military skepticism and his "
                "own personal demons to change the course of history."
            ),
        }

        sample_key = st.selectbox("Cargar un ejemplo:", list(SAMPLES.keys()))
        default_text = SAMPLES[sample_key]

        user_text = st.text_area(
            "Sinopsis:",
            value=default_text,
            height=160,
            placeholder="Enter a movie or TV show plot in English...",
        )

        col_btn, col_opts = st.columns([1, 3])
        with col_btn:
            classify = st.button(
                "Clasificar", type="primary", disabled=not user_text.strip()
            )
        with col_opts:
            max_labels = st.slider(
                "Máx. géneros a predecir", 1, 5, 5,
                help="5 es el límite usado en la evaluación. Se puede reducir para ver cómo cambia la predicción.",
            )
            if model_choice == HYBRID:
                min_ratio = st.slider("Ratio mínimo vs. género principal (%)", 50, 100, 80) / 100
            else:
                min_ratio = 0.80
                st.caption(
                    "FLAN-T5 genera una lista de géneros: el límite se aplica **por orden de aparición** "
                    "(el híbrido lo aplica por probabilidad)."
                )

        # La predicción se mantiene al mover los controles; al cambiar el texto o el modelo hay que volver a pulsar «Clasificar».
        run_key = (model_choice, user_text.strip())
        if classify:
            st.session_state["run_key"] = run_key
        show = bool(user_text.strip()) and st.session_state.get("run_key") == run_key

        # ── Modelos FLAN-T5: generan la lista de géneros (no entregan probabilidades) ──
        if model_choice != HYBRID:
            if show:
                raw = flan_raw(model_choice, user_text.strip())
                generated = parse_generation(raw, genres_all, max_labels=len(genres_all))   # todo lo que generó, sin límite
                predicted = generated[:max_labels]                                           # el límite recorta por orden de aparición

                st.markdown("### Géneros predichos")
                if predicted:
                    for i, (col, genre) in enumerate(zip(st.columns(len(predicted)), predicted), start=1):
                        col.metric(label=f"{i}.º género", value=genre)
                    if len(generated) > len(predicted):
                        st.caption(f"El modelo generó {len(generated)} géneros; se muestran los primeros {max_labels}.")
                else:
                    st.warning(
                        "Salida inválida: el modelo no produjo ningún género de la lista de 27 "
                        "(en la evaluación cuenta como error)."
                    )
                with st.expander("Ver la salida cruda del modelo"):
                    st.code(raw or "(vacía)", language="text")
                st.caption("Los modelos generativos devuelven una lista de géneros, no probabilidades por género.")
            show = False      # el bloque del modelo híbrido (abajo) ya no se ejecuta

        if show:
            with st.spinner("Procesando sinopsis..."):
                result = predict_genres(
                    user_text.strip(),
                    artifacts,
                    nlp,
                    emb_model,
                    min_ratio=min_ratio,
                    max_labels=max_labels,
                )

            probs = result["probabilities"]
            thresholds = result["thresholds"]
            predicted = result["predicted"]

            # ── Predicted genres ───────────────────────────────────────────
            st.markdown("### Géneros predichos")
            if predicted:
                genre_cols = st.columns(len(predicted))
                for col, genre in zip(genre_cols, predicted):
                    col.metric(label=genre, value=f"{probs[genre]:.1%}")
            else:
                st.info("No se predijo ningún género con la configuración actual.")

            st.markdown("---")

            # ── Full probability chart ─────────────────────────────────────
            st.markdown("### Probabilidades por género")

            genres_sorted = sorted(probs, key=probs.get, reverse=True)
            prob_vals = [probs[g] for g in genres_sorted]
            thr_vals = [thresholds[g] for g in genres_sorted]
            above_thr = [probs[g] >= thresholds[g] for g in genres_sorted]
            bar_colors = ["#2ecc71" if a else "#bdc3c7" for a in above_thr]

            fig = go.Figure()

            # Probability bars
            fig.add_trace(
                go.Bar(
                    x=prob_vals,
                    y=genres_sorted,
                    orientation="h",
                    marker_color=bar_colors,
                    name="Probabilidad",
                    text=[f"{p:.1%}" for p in prob_vals],
                    textposition="outside",
                    hovertemplate="%{y}: %{x:.1%}<extra></extra>",
                )
            )

            # Threshold tick markers
            fig.add_trace(
                go.Scatter(
                    x=thr_vals,
                    y=genres_sorted,
                    mode="markers",
                    marker=dict(
                        symbol="line-ns",
                        size=14,
                        color="crimson",
                        line=dict(width=2, color="crimson"),
                    ),
                    name="Umbral",
                    hovertemplate="%{y} umbral: %{x:.2f}<extra></extra>",
                )
            )

            fig.update_layout(
                xaxis_title="Probabilidad",
                xaxis_range=[0, 1.18],
                height=750,
                showlegend=True,
                legend=dict(x=0.82, y=0.02),
                margin=dict(l=10, r=90, t=20, b=20),
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch")

            # ── Lemmas expander ────────────────────────────────────────────
            with st.expander("Ver lemmas extraídos por spaCy"):
                st.code(result["lemmas"] or "(sin lemmas)", language="text")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 - COMPARACIÓN DE MODELOS (resultados de compare.py)
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.title("Comparación de modelos")
    st.markdown(
        "Mismo **test**, mismas sinopsis limpias y mismo split deduplicado para todos los modelos. "
        "Las decisiones (prompt, hiperparámetros de LoRA, umbrales y límite de géneros) se tomaron con validación; "
        "el test no se usó para decidir nada: cada modelo final se evaluó en test sin ajustes posteriores."
    )

    tabla_path = COMPARE_DIR / "tabla_resultados.csv"
    if not tabla_path.exists():
        st.warning("Aún no hay resultados de comparación. Ejecuta los pasos de entrenamiento y luego:")
        st.code("uv run python compare.py", language="bash")
    else:
        info = json.loads((COMPARE_DIR / "info.json").read_text()) if (COMPARE_DIR / "info.json").exists() else {}
        tabla = pd.read_csv(tabla_path, index_col=0)
        if info:
            st.caption(
                f"Split: {info['n_train']:,} train | {info['n_val']:,} validación | {info['n_test']:,} test | "
                f"{info['n_generos']} géneros. Géneros minoritarios (menos del 5 % de train): {', '.join(info['minoritarios'])}."
            )

        # ── Lectura rápida (se calcula a partir de las tablas) ──
        mejor = tabla["f1_macro"].idxmax()
        lectura = f"**Mejor F1 macro en test:** {mejor} ({tabla.loc[mejor, 'f1_macro']:.3f})."
        b_csv = COMPARE_DIR / "bootstrap.csv"
        if b_csv.exists():
            bt = pd.read_csv(b_csv)
            fila = bt[bt["comparación"].str.startswith("FLAN-T5 + LoRA - Baseline")]
            if len(fila):
                r = fila.iloc[0]
                lectura += (f" LoRA frente al baseline híbrido: {r['dif_F1_macro']:+.3f} de F1 macro "
                            f"(IC 95 % [{r['IC95_inf']:+.4f}, {r['IC95_sup']:+.3f}]).")
                if r["IC95_inf"] <= 0 <= r["IC95_sup"]:
                    lectura += " El intervalo incluye 0: no se puede descartar que la diferencia sea azar."
                elif abs(r["IC95_inf"]) < 0.01:
                    lectura += " La ventaja es marginal: el límite inferior del intervalo está muy cerca de 0."
        st.info(lectura)

        # ── Métricas globales ──
        st.markdown("### Métricas en test")
        cols = st.columns(len(tabla))
        for col, (modelo, fila) in zip(cols, tabla.iterrows()):
            col.metric(modelo, f"{fila['f1_macro']:.3f}", help="F1 macro (métrica principal)")
        st.caption("Cada cifra grande es el **F1 macro** (promedia los 27 géneros por igual, incluidos los minoritarios).")

        nombres = {"f1_macro": "F1 macro", "f1_micro": "F1 micro", "precision_micro": "Precisión (micro)",
                   "recall_micro": "Recall (micro)", "invalid_rate": "Salidas inválidas"}
        st.dataframe(tabla.rename(columns=nombres).style.format("{:.3f}"), width="stretch")
        largo = tabla[["f1_macro", "f1_micro"]].rename(columns=nombres).reset_index(names="Modelo").melt(
            id_vars="Modelo", var_name="Métrica", value_name="Valor")
        fig = px.bar(largo, x="Modelo", y="Valor", color="Métrica", barmode="group", text_auto=".3f",
                     title="F1 macro y F1 micro por modelo (test)")
        fig.update_layout(height=420, plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Las salidas inválidas (sin ningún género de la lista) cuentan como error: quedan en el denominador.")

        # ── F1 por género ──
        g_path = COMPARE_DIR / "f1_por_genero.csv"
        if g_path.exists():
            st.markdown("---")
            st.markdown("### F1 por género")
            gdf = pd.read_csv(g_path, index_col=0)
            modelos = [c for c in gdf.columns if c not in ("grupo", "n_train")]
            st.markdown("**F1 medio por grupo de géneros**")
            st.dataframe(gdf.groupby("grupo")[modelos].mean().style.format("{:.3f}"), width="stretch")
            elegidos = st.multiselect("Modelos a graficar", modelos, default=[m for m in modelos if not m.startswith("Trivial")])
            if elegidos:
                gl = gdf.reset_index(names="Género").melt(id_vars=["Género", "grupo", "n_train"], value_vars=elegidos,
                                                         var_name="Modelo", value_name="F1")
                orden = gdf.sort_values("n_train", ascending=False).index.tolist()
                figg = px.bar(gl, x="Género", y="F1", color="Modelo", barmode="group",
                              category_orders={"Género": orden}, title="F1 por género (de más a menos frecuente en train)")
                figg.update_layout(height=460, xaxis_tickangle=-45, plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(figg, width="stretch")

        # ── Bootstrap ──
        b_path = COMPARE_DIR / "bootstrap.csv"
        if b_path.exists():
            st.markdown("---")
            st.markdown("### ¿La diferencia es real? (bootstrap, IC 95 %)")
            bdf = pd.read_csv(b_path)
            bdf["incluye_0"] = bdf["incluye_0"].map({True: "Sí", False: "No"})
            st.dataframe(bdf.rename(columns={
                "comparación": "Comparación", "dif_F1_macro": "Dif. F1 macro", "IC95_inf": "IC 95 % inf.",
                "IC95_sup": "IC 95 % sup.", "incluye_0": "El IC incluye 0"}).style.format(
                {"Dif. F1 macro": "{:+.4f}", "IC 95 % inf.": "{:+.4f}", "IC 95 % sup.": "{:+.4f}"}),
                width="stretch", hide_index=True)
            st.caption("Si el intervalo no incluye 0, la diferencia no es atribuible solo al azar del muestreo de los títulos de test.")

        # ── Sensibilidad al límite de géneros por título ──
        s_path = COMPARE_DIR / "sensibilidad_limite_test.csv"
        if s_path.exists():
            st.markdown("---")
            st.markdown("### ¿Cuántos géneros por título? (sensibilidad al límite)")
            st.caption(
                "Cada modelo conserva como máximo N géneros por título. El límite se decidió con validación (N = 5 para todos); "
                "aquí se ve cómo cambia el resultado en test con otros límites. La comparación entre modelos depende de este valor."
            )
            sens = pd.read_csv(s_path)
            sens["límite"] = sens["límite"].astype(str)
            for metrica, titulo in (("f1_macro", "F1 macro"), ("f1_micro", "F1 micro")):
                piv = sens.pivot(index="modelo", columns="límite", values=metrica)
                piv = piv.reindex(columns=[c for c in ["3", "4", "5", "sin límite"] if c in piv.columns])
                st.markdown(f"**{titulo}**")
                st.dataframe(piv.style.format("{:.3f}"), width="stretch")

        # ── Ejemplos ──
        e_path = COMPARE_DIR / "ejemplos_corregidos_danados.csv"
        if e_path.exists():
            st.markdown("---")
            st.markdown("### Títulos corregidos y dañados por LoRA frente al baseline")
            ej = pd.read_csv(e_path)
            tipo = st.radio("Mostrar", sorted(ej["tipo"].unique()), horizontal=True)
            st.dataframe(ej[ej["tipo"] == tipo].drop(columns="tipo"), width="stretch", hide_index=True)