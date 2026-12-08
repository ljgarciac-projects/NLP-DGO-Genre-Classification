"""Prompt, carga del modelo y generación greedy: compartidos por el zero-shot y por LoRA."""
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_NAME = "google/flan-t5-base"      # 250 M parámetros, encoder-decoder
MAX_INPUT_TOKENS = 384

# Dos redacciones del mismo prompt: la elección entre ellas se hace en VALIDACIÓN, nunca en test.
# Nunca se incluye el título (el modelo podría conocer la obra por su preentrenamiento).
PROMPTS = {
    "v1": ("Classify the movie or TV series plot into 1 to 3 genres. Choose only from this list: {genres}. "
           "Answer with the genres separated by commas.\n\nPlot: {plot}\n\nGenres:"),
    "v2": ("Genres list: {genres}.\n\nRead the plot of a movie or TV series and name its 1 to 3 most likely genres "
           "from the list above. Write only the genre names, separated by commas.\n\nPlot: {plot}\n\nAnswer:"),
}


def build_prompt(plot, genres, version="v1"):
    return PROMPTS[version].format(genres=", ".join(genres), plot=plot)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name=MODEL_NAME):
    return AutoTokenizer.from_pretrained(name), AutoModelForSeq2SeqLM.from_pretrained(name)


def generate_texts(model, tok, prompts, batch_size=32, max_new_tokens=40):
    """Decoding greedy (sin muestreo): la misma entrada siempre da la misma salida."""
    device = next(model.parameters()).device
    model.eval()
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))      # agrupa por longitud: menos relleno
    texts = [None] * len(prompts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_INPUT_TOKENS).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=1, do_sample=False)
        for i, t in zip(idx, tok.batch_decode(out, skip_special_tokens=True)):
            texts[i] = t.strip()
        print(f"  generado {min(s + batch_size, len(order))}/{len(order)}", end="\r")
    print()
    return texts
