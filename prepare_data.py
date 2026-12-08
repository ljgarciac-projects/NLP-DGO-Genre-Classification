"""
PASO 1 · Preparar los datos (se ejecuta una sola vez).

Qué hace:
  1. Lee notebooks/KLUSTERS.xlsx y se queda con title, year, plot y genres (sin nulos).
  2. Elimina los duplicados exactos (mismo title + mismo plot).
  3. Limpia la sinopsis (la columna `plot` guarda una lista de sinopsis con la firma del autor
     después de '::'; nos quedamos con la primera sinopsis, sin la firma).
  4. Divide 70/15/15 con estratificación multietiqueta iterativa y guarda los índices.

Genera:  data/clean.csv · data/split.json · data/genres.json
Todos los modelos (baseline, FLAN-T5 zero-shot, LoRA) leen ESTE mismo split.

Uso:  uv run python prepare_data.py     (paso 3 de la guía)
"""
import ast
import json

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from sklearn.preprocessing import MultiLabelBinarizer

from src.eval_utils import DATA, ROOT, SEED
from src.preprocessing import normalize_text   # ya existe en el repo (quita '::autor' y normaliza espacios)

XLSX = ROOT / "notebooks" / "KLUSTERS.xlsx"


def clean_plot(raw):
    """'plot' viene como texto de una lista de sinopsis: tomamos la primera y quitamos la firma '::autor'."""
    x = str(raw).strip()
    if x.startswith("["):
        try:
            items = [s for s in ast.literal_eval(x) if isinstance(s, str) and s.strip()]
            x = items[0] if items else ""
        except (ValueError, SyntaxError):
            x = x.strip("[]'\" ")
    return normalize_text(x)


def main():
    df = pd.read_excel(XLSX, engine="openpyxl")
    print(f"Filas en el archivo: {len(df):,}")

    df = df[["title", "year", "plot", "genres"]].dropna(subset=["plot", "genres"])
    print(f"Sin nulos en plot/genres: {len(df):,}")

    n = len(df)
    df = df.drop_duplicates(subset=["title", "plot"])
    print(f"Duplicados exactos eliminados: {n - len(df):,} ({(n - len(df)) / n:.0%}) -> {len(df):,} títulos únicos")

    df["plot"] = df["plot"].apply(clean_plot)
    df["genres"] = df["genres"].apply(ast.literal_eval)
    df = df[df["plot"].str.len() > 0].reset_index(drop=True)   # por si alguna sinopsis quedó vacía
    df.index.name = "id"

    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(df["genres"])
    genres = list(mlb.classes_)
    print(f"{len(genres)} géneros · {Y.sum(1).mean():.2f} por título · sinopsis: media {df['plot'].str.split().str.len().mean():.0f} palabras")

    # Split 70/15/15 con estratificación multietiqueta iterativa
    x_dummy = np.zeros(len(df))
    tr, tmp = next(MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED).split(x_dummy, Y))
    va_rel, te_rel = next(MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED).split(x_dummy[tmp], Y[tmp]))
    split = {"train": sorted(tr.tolist()), "val": sorted(tmp[va_rel].tolist()), "test": sorted(tmp[te_rel].tolist())}
    assert not (set(split["train"]) & set(split["test"])) and not (set(split["val"]) & set(split["test"]))
    print({k: len(v) for k, v in split.items()})

    out = df.copy()
    out["genres"] = out["genres"].apply(json.dumps)
    out.to_csv(DATA / "clean.csv")
    (DATA / "split.json").write_text(json.dumps(split))
    (DATA / "genres.json").write_text(json.dumps(genres))
    print("Guardado en data/: clean.csv, split.json, genres.json")

    # Revisión rápida: los géneros raros deben aparecer en los tres conjuntos
    prev = pd.DataFrame({k: Y[v].sum(0) for k, v in split.items()}, index=genres)
    print("\nEjemplos por género (los 6 menos frecuentes):")
    print(prev.sort_values("train").head(6).to_string())


if __name__ == "__main__":
    main()
