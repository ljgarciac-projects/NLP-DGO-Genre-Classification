"""
Prompts compartidos por FLAN-T5 (zero-shot, few-shot y LoRA) y por Claude Sonnet.
No importa torch: el script de Claude lo usa sin cargar el modelo local.
"""
import numpy as np

from src.eval_utils import SEED, binarize

# Dos redacciones del mismo prompt: la elección entre ellas se hace en VALIDACIÓN, nunca en test.
# Nunca se incluye el título (el modelo podría conocer la obra por su preentrenamiento).
PROMPTS = {
    "v1": ("Classify the movie or TV series plot into 1 to 3 genres. Choose only from this list: {genres}. "
           "Answer with the genres separated by commas.\n\nPlot: {plot}\n\nGenres:"),
    "v2": ("Genres list: {genres}.\n\nRead the plot of a movie or TV series and name its 1 to 3 most likely genres "
           "from the list above. Write only the genre names, separated by commas.\n\nPlot: {plot}\n\nAnswer:"),
}
# Formato de cada ejemplo few-shot: el mismo «Plot: … Answer:» del prompt v2, con la respuesta escrita.
SHOT_TEMPLATE = "Plot: {plot}\n\nAnswer: {answer}\n\n"


def build_prompt(plot, genres, version="v1"):
    return PROMPTS[version].format(genres=", ".join(genres), plot=plot)


def build_fewshot_prompt(plot, genres, shots, version="v2"):
    """Prompt v2 con k ejemplos resueltos entre la instrucción y la sinopsis a clasificar.
    `shots` es una lista de (sinopsis, "Género1, Género2")."""
    base = build_prompt(plot, genres, version)
    cut = base.rindex("Plot: ")                       # los ejemplos van justo antes de la sinopsis objetivo
    ejemplos = "".join(SHOT_TEMPLATE.format(plot=p, answer=a) for p, a in shots)
    return base[:cut] + ejemplos + base[cut:]


def answer_text(gs, freq):
    """Géneros de un ejemplo, del más al menos frecuente en train (el mismo orden que el objetivo de LoRA)."""
    return ", ".join(sorted(gs, key=lambda g: -freq[g]))


def select_fewshot_bank(train_df, genres, k_max=8, min_words=25, max_words=45, max_genres=3, seed=SEED):
    """Banco FIJO y DIVERSO de ejemplos de train (el mismo para todos los títulos).

    Selección greedy: en cada paso se elige el título que más aporta en géneros todavía no cubiertos,
    con más peso para los géneros raros (peso 1/√n_train). Solo se consideran sinopsis de 25 a 45 palabras
    y de 1 a 3 géneros, para que el prompt no crezca. El orden de selección deja los bancos ANIDADOS:
    los 2 primeros son el banco de k = 2, los 4 primeros el de k = 4, etc.
    Devuelve una lista de ids de train en el orden de selección.
    """
    Y = binarize(train_df["genres"], genres)
    n_g = Y.sum(0)
    w = 1.0 / np.sqrt(np.maximum(n_g, 1))
    words = train_df["plot"].str.split().str.len().values
    ok = (words >= min_words) & (words <= max_words) & (Y.sum(1) >= 1) & (Y.sum(1) <= max_genres)
    cand = np.where(ok)[0]
    cand = cand[np.random.default_rng(seed).permutation(len(cand))]       # desempate reproducible
    covered = np.zeros(len(genres), dtype=bool)
    chosen = []
    for _ in range(k_max):
        gain = (Y[cand] * (~covered) * w).sum(1)
        gain[np.isin(cand, chosen)] = -1
        best = cand[int(np.argmax(gain))]
        chosen.append(best)
        covered |= Y[best].astype(bool)
    return [train_df.index[i] for i in chosen]
