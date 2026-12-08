from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack

MODELS_DIR = Path(__file__).parent.parent / "models"

_REQUIRED = [
    "classifier.joblib",
    "tfidf.joblib",
    "scaler_emb.joblib",
    "scaler_final.joblib",
    "mlb.joblib",
    "threshold_vec.npy",
]


def models_exist() -> bool:
    return all((MODELS_DIR / f).exists() for f in _REQUIRED)


def load_artifacts() -> dict:
    return {
        "clf": joblib.load(MODELS_DIR / "classifier.joblib"),
        "tfidf": joblib.load(MODELS_DIR / "tfidf.joblib"),
        "scaler_emb": joblib.load(MODELS_DIR / "scaler_emb.joblib"),
        "scaler_final": joblib.load(MODELS_DIR / "scaler_final.joblib"),
        "mlb": joblib.load(MODELS_DIR / "mlb.joblib"),
        "threshold_vec": np.load(MODELS_DIR / "threshold_vec.npy"),
    }


def predict_genres(
    text: str,
    artifacts: dict,
    nlp,
    emb_model,
    min_ratio: float = 0.80,
    max_labels: int = 5,
) -> dict:
    """Run the full hybrid pipeline and return probabilities + predicted genres."""
    from src.preprocessing import preprocess_text

    lemmas = preprocess_text(text, nlp)

    emb = emb_model.encode([text])
    emb_scaled = artifacts["scaler_emb"].transform(emb)

    tfidf_vec = artifacts["tfidf"].transform([lemmas])

    combined = hstack([emb_scaled, tfidf_vec])
    combined_scaled = artifacts["scaler_final"].transform(combined)

    probs = artifacts["clf"].predict_proba(combined_scaled)[0]
    classes = artifacts["mlb"].classes_
    threshold_vec = artifacts["threshold_vec"]

    # Replicate decode_row from the notebook
    active = np.where(probs >= threshold_vec)[0].tolist()
    top1 = int(np.argmax(probs))
    top1_prob = probs[top1]

    if not active:
        active = [top1]
    elif top1 not in active:
        active = [top1] + active

    filtered = [
        idx for idx in active
        if idx == top1 or probs[idx] >= top1_prob * min_ratio
    ]
    filtered = sorted(filtered, key=lambda i: probs[i], reverse=True)[:max_labels]

    return {
        "probabilities": dict(zip(classes, probs.tolist())),
        "predicted": [classes[i] for i in filtered],
        "thresholds": dict(zip(classes, threshold_vec.tolist())),
        "lemmas": lemmas,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Modelos FLAN-T5 (zero-shot y LoRA) para la pestaña «Predicción» de la app.
# Los imports pesados (torch, transformers, peft) son perezosos: la app abre aunque no estén instalados.
# ─────────────────────────────────────────────────────────────────────────────
import importlib.util
import json

FLAN_ZEROSHOT = "FLAN-T5 zero-shot"
FLAN_LORA = "FLAN-T5 + LoRA"
LORA_DIR = MODELS_DIR / "lora_final"          # lo copia flan_lora.py --test
FLAN_CONFIG = MODELS_DIR / "flan_config.json"  # versión del prompt de cada modelo


def flan_options() -> list:
    """Modelos FLAN-T5 que se pueden usar ahora: requieren torch+transformers; LoRA además necesita el adapter entrenado."""
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        return []
    opts = [FLAN_ZEROSHOT]
    if LORA_DIR.exists() and importlib.util.find_spec("peft") is not None:
        opts.append(FLAN_LORA)
    return opts


def flan_prompt_version(model_name: str) -> str:
    cfg = json.loads(FLAN_CONFIG.read_text()) if FLAN_CONFIG.exists() else {}
    return cfg.get("lora_prompt" if model_name == FLAN_LORA else "zeroshot_prompt", "v1")


def load_flan(model_name: str):
    """Carga FLAN-T5-base y, si corresponde, el adapter LoRA. Devuelve (tokenizer, modelo)."""
    from src.flan_common import get_device, load_model
    tok, model = load_model()
    if model_name == FLAN_LORA:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(LORA_DIR))
    return tok, model.to(get_device()).eval()


def generate_flan_raw(text: str, tok, model, genres: list, model_name: str) -> str:
    """Salida cruda de FLAN-T5 (decoding greedy, mismo prompt que en la evaluación). El parser y el límite se aplican aparte."""
    from src.flan_common import build_prompt, generate_texts
    return generate_texts(model, tok, [build_prompt(text, genres, flan_prompt_version(model_name))])[0]


def predict_flan(text: str, tok, model, genres: list, model_name: str, max_labels: int = 5) -> dict:
    """Genera con el mismo prompt y el mismo parser que en la evaluación. Si no hay géneros válidos, la salida es inválida."""
    from src.eval_utils import parse_generation
    from src.flan_common import build_prompt, generate_texts
    raw = generate_texts(model, tok, [build_prompt(text, genres, flan_prompt_version(model_name))])[0]
    return {"raw": raw, "predicted": parse_generation(raw, genres, max_labels)}
