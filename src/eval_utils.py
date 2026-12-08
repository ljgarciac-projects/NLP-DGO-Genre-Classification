"""
Utilidades compartidas por todos los scripts: datos, métricas, parser de salidas, bootstrap y MLflow.
Un solo lugar para las métricas garantiza que baseline, zero-shot y LoRA se midan igual.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

# En Windows la consola usa cp1252 y falla con caracteres como «→» o «−»: forzamos UTF-8 en la salida de todos los scripts.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SEED = 42
MAX_LABELS = 5                      # máximo de géneros por título para TODOS los modelos (decidido con validación: ver cap_sensitivity.py)
# Rutas relativas a la raíz del repositorio (esta carpeta es src/), sin importar desde dónde se ejecute.
ROOT = Path(__file__).resolve().parent.parent
DATA, OUT, MODELS = ROOT / "data", ROOT / "results", ROOT / "models"    # OUT = results/ (tablas que lee Streamlit)
for _p in (DATA, OUT, MODELS):
    _p.mkdir(exist_ok=True)


# ── Datos ──────────────────────────────────────────────────────────────────
def load_data():
    """Devuelve (df limpio, split {train,val,test: lista de ids}, lista de 27 géneros)."""
    df = pd.read_csv(DATA / "clean.csv", index_col="id")
    df["genres"] = df["genres"].apply(json.loads)
    split = json.loads((DATA / "split.json").read_text())
    genres = json.loads((DATA / "genres.json").read_text())
    return df, split, genres


def get_split(name, limit=None):
    """DataFrame de un conjunto ('train', 'val' o 'test'). `limit` sirve para pruebas rápidas."""
    df, split, genres = load_data()
    sub = df.loc[split[name]]
    return (sub.head(limit) if limit else sub), genres


def binarize(genre_lists, genres):
    idx = {g: i for i, g in enumerate(genres)}
    y = np.zeros((len(genre_lists), len(genres)), dtype=int)
    for r, gs in enumerate(genre_lists):
        for g in gs:
            y[r, idx[g]] = 1
    return y


def genre_groups(train_df, genres, minor_frac=0.05):
    """Frecuentes vs minoritarios: minoritario = aparece en menos del 5 % de los títulos de train."""
    counts = binarize(train_df["genres"], genres).sum(0)
    return pd.DataFrame({"genre": genres, "n_train": counts,
                         "group": np.where(counts < minor_frac * len(train_df), "minoritario", "frecuente")})


# ── Salidas de un modelo generativo ───────────────────────────────────────
def _norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def parse_generation(text, genres, max_labels=MAX_LABELS):
    """Convierte 'Crime, Drama, Sci Fi' en ['Crime','Drama','Sci-Fi'].
    Ignora lo que no está en la lista de 27; si no queda ningún género válido, la salida es INVÁLIDA (lista vacía)."""
    lookup = {_norm(g): g for g in genres}
    out = []
    for part in re.split(r"[,;\n]", text):
        g = lookup.get(_norm(part))
        if g and g not in out:
            out.append(g)
    return out[:max_labels]


# ── Métricas ───────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred):
    """F1 macro (principal), F1 micro, precisión y recall micro, y tasa de inválidas (filas sin ningún género)."""
    return {
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_micro": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "precision_micro": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "recall_micro": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "invalid_rate": float((y_pred.sum(1) == 0).mean()),   # los inválidos cuentan como error: quedan en el denominador
    }


def per_genre_table(y_true, y_pred, groups):
    """F1 por género con su grupo (frecuente / minoritario)."""
    t = groups.copy()
    t["support_test"] = y_true.sum(0)
    t["f1"] = f1_score(y_true, y_pred, average=None, zero_division=0)
    return t


def _macro_f1(y, p):
    tp, fp, fn = (y & p).sum(0), ((1 - y) & p).sum(0), (y & (1 - p)).sum(0)
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean()


def bootstrap_diff(y_true, pred_a, pred_b, n=1000, seed=SEED):
    """Diferencia de F1 macro (A − B) con intervalo del 95 % remuestreando títulos."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        diffs.append(_macro_f1(y_true[i], pred_a[i]) - _macro_f1(y_true[i], pred_b[i]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(_macro_f1(y_true, pred_a) - _macro_f1(y_true, pred_b)), float(lo), float(hi)


# ── Guardar / cargar predicciones ─────────────────────────────────────────
def save_predictions(name, split_name, ids, y_pred, genres, raw=None):
    rows = {"id": list(ids), "pred": [json.dumps([g for g, v in zip(genres, r) if v]) for r in y_pred]}
    if raw is not None:
        rows["raw_output"] = list(raw)
    path = OUT / f"pred_{name}_{split_name}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def load_predictions(name, split_name, genres):
    t = pd.read_csv(OUT / f"pred_{name}_{split_name}.csv")
    return t["id"].values, binarize(t["pred"].apply(json.loads), genres), t


# ── Evaluar, imprimir y registrar un run ───────────────────────────────────
def score_and_log(name, split_name, df, y_pred, genres, params=None, raw=None):
    """Calcula métricas, guarda predicciones y registra el run en MLflow. Devuelve el dict de métricas."""
    y_true = binarize(df["genres"], genres)
    m = compute_metrics(y_true, y_pred)
    path = save_predictions(name, split_name, df.index, y_pred, genres, raw)
    print(f"\n[{name} · {split_name}] " + " · ".join(f"{k}={v:.3f}" for k, v in m.items()))
    log_run(f"{name}-{split_name}", {**(params or {}), "split": split_name, "n": len(df)},
            {f"{split_name}_{k}": v for k, v in m.items()}, [path])
    return m


def log_run(run_name, params, metrics, artifacts=()):
    """Registra un run en MLflow local (SQLite + carpeta mlruns). Si MLflow no está instalado, solo avisa."""
    try:
        import mlflow
    except ImportError:
        print("  (MLflow no instalado: no se registra el run)")
        return
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("scene2genre-llm") is None:
        mlflow.create_experiment("scene2genre-llm", artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment("scene2genre-llm")
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        for a in artifacts:
            mlflow.log_artifact(str(a))


# ── El test se usa UNA sola vez por configuración final ────────────────────
def check_test_unused(name, force=False):
    if (OUT / f".test_used_{name}").exists() and not force:
        sys.exit(f"El test ya se usó para '{name}'. El protocolo permite una sola evaluación; use --force solo si es un error.")


def mark_test_used(name):
    (OUT / f".test_used_{name}").write_text("test evaluado")


# ── Utilidades de caché y de la app ────────────────────────────────────────
def data_fingerprint():
    """Huella corta de data/clean.csv: las cachés (lemas, embeddings) se invalidan solas si se vuelve a preparar el dataset."""
    return hashlib.md5((DATA / "clean.csv").read_bytes()).hexdigest()[:8]


def update_flan_config(**kw):
    """models/flan_config.json: qué versión del prompt usa cada modelo FLAN-T5 en la app de Streamlit."""
    path = MODELS / "flan_config.json"
    cfg = json.loads(path.read_text()) if path.exists() else {}
    cfg.update(kw)
    path.write_text(json.dumps(cfg, indent=1))
