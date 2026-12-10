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
# Modelos FLAN-T5 (zero-shot, few-shot y LoRA) para la pestaña «Predicción» de la app.
# Los imports pesados (torch, transformers, peft) son perezosos: la app abre aunque no estén instalados.
# ─────────────────────────────────────────────────────────────────────────────
import importlib.util
import json

FLAN_ZEROSHOT = "FLAN-T5 zero-shot"
FLAN_FEWSHOT = "FLAN-T5 few-shot"
FLAN_LORA = "FLAN-T5 + LoRA"
LORA_DIR = MODELS_DIR / "lora_final"          # lo copia flan_lora.py --test
FLAN_CONFIG = MODELS_DIR / "flan_config.json"  # versión del prompt de cada modelo
FEWSHOT_BANK = MODELS_DIR.parent / "results" / "fewshot_bank.json"   # banco fijo de ejemplos (lo escribe flan_fewshot.py)


def flan_options() -> list:
    """Modelos FLAN-T5 que se pueden usar ahora: requieren torch+transformers; LoRA además necesita el adapter entrenado."""
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        return []
    opts = [FLAN_ZEROSHOT]
    if FEWSHOT_BANK.exists():
        opts.append(FLAN_FEWSHOT)
    if LORA_DIR.exists() and importlib.util.find_spec("peft") is not None:
        opts.append(FLAN_LORA)
    return opts


def _flan_config() -> dict:
    return json.loads(FLAN_CONFIG.read_text()) if FLAN_CONFIG.exists() else {}


def flan_prompt_version(model_name: str) -> str:
    key = {FLAN_LORA: "lora_prompt", FLAN_FEWSHOT: "fewshot_prompt"}.get(model_name, "zeroshot_prompt")
    return _flan_config().get(key, "v1")


def fewshot_k() -> int:
    """k elegido en validación (flan_config.json); 4 si aún no se guardó."""
    return int(_flan_config().get("fewshot_k", 4))


def _flan_input(text: str, tok, genres: list, model_name: str):
    """(prompt, max_input_tokens) igual que en la evaluación: few-shot usa los k primeros ejemplos del banco fijo."""
    from src.flan_common import FEWSHOT_MAX_IN, MAX_INPUT_TOKENS, build_prompt, fit_fewshot_prompt
    version = flan_prompt_version(model_name)
    if model_name == FLAN_FEWSHOT:
        bank = json.loads(FEWSHOT_BANK.read_text(encoding="utf-8"))["ejemplos"]
        shots = [(b["plot"], b["genres"]) for b in bank[:fewshot_k()]]
        return fit_fewshot_prompt(text, genres, shots, tok, version)[0], FEWSHOT_MAX_IN
    return build_prompt(text, genres, version), MAX_INPUT_TOKENS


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
    from src.flan_common import generate_texts
    prompt, max_in = _flan_input(text, tok, genres, model_name)
    return generate_texts(model, tok, [prompt], max_input_tokens=max_in)[0]


def predict_flan(text: str, tok, model, genres: list, model_name: str, max_labels: int = 5) -> dict:
    """Genera con el mismo prompt y el mismo parser que en la evaluación. Si no hay géneros válidos, la salida es inválida."""
    from src.eval_utils import parse_generation
    raw = generate_flan_raw(text, tok, model, genres, model_name)
    return {"raw": raw, "predicted": parse_generation(raw, genres, max_labels)}
