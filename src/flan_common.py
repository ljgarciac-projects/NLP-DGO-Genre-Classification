"""Prompt, carga del modelo y generación greedy: compartidos por el zero-shot, el few-shot y LoRA."""
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-base"      # 250 M parámetros, encoder-decoder
MAX_INPUT_TOKENS = 384
FEWSHOT_MAX_IN = 1024     # FLAN-T5 se ajustó con entradas de hasta 2048 tokens; 8 ejemplos ocupan unos 600
MIN_SHOT_WORDS = 10       # si un prompt few-shot no cabe, los EJEMPLOS se acortan hasta este mínimo (la sinopsis objetivo, nunca)

# Los prompts viven en src/prompts.py (sin torch: también los usa el script de Claude); se re-exportan aquí.
from src.prompts import PROMPTS, build_fewshot_prompt, build_prompt  # noqa: F401


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name=MODEL_NAME):
    return AutoTokenizer.from_pretrained(name), AutoModelForSeq2SeqLM.from_pretrained(name)


def generate_texts(model, tok, prompts, batch_size=32, max_new_tokens=40, max_input_tokens=MAX_INPUT_TOKENS):
    """Decoding greedy (sin muestreo): la misma entrada siempre da la misma salida."""
    device = next(model.parameters()).device
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))      # agrupa por longitud: menos relleno
    texts = [None] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_input_tokens).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
        for i, t in zip(idx, tok.batch_decode(out, skip_special_tokens=True)):
            texts[i] = t.strip()
        print(f"  generado {min(s + batch_size, len(order))}/{len(order)}", end="\r")
    print()
    return texts


def fit_fewshot_prompt(plot, genres, shots, tok, version="v2", max_in=FEWSHOT_MAX_IN, min_words=MIN_SHOT_WORDS):
    """Arma el prompt few-shot; si pasa de max_in tokens acorta las sinopsis de los ejemplos (nunca la del título).
    Devuelve (prompt, n_tokens, recortado). Lo usan flan_fewshot.py y la app."""
    words = [s[0].split() for s in shots]
    n = max(len(w) for w in words)
    while True:
        cur = [(" ".join(w[:n]) + ("…" if len(w) > n else ""), a) for w, (_, a) in zip(words, shots)]
        prompt = build_fewshot_prompt(plot, genres, cur, version)
        n_tok = len(tok(prompt)["input_ids"])
        if n_tok <= max_in or n <= min_words:
            return prompt, n_tok, n < max(len(w) for w in words)
        n -= 5
