"""Paso 6b · Análisis de errores de las salidas de los LLM (test).

Clasifica automáticamente cada salida cruda de FLAN-T5 (zero-shot, few-shot, LoRA) y de Claude Sonnet:
  Errores de formato (la salida no es una lista limpia de géneros):
    · inválida: ningún género de la lista de 27 → cuenta como error en las métricas
    · fuera de la lista: menciona algo que no es uno de los 27 géneros (se ignora al parsear)
    · repetición: repite un mismo género (bucle de generación)
    · copia de la lista: 4+ géneros seguidos en el mismo orden alfabético del prompt
    · más de 5 géneros: el límite de 5 recorta la salida
  Errores de contenido (sobre la salida ya parseada, con el límite de 5):
    · acierto exacto · parcial (comparte al menos un género) · fallo total (ningún género en común)
    · predice más / menos géneros que los reales
    · los géneros con más falsos positivos y falsos negativos

Escribe results/errores_llm.csv (tasas por modelo), results/errores_llm_generos.csv (FP/FN por género)
y results/errores_llm_ejemplos.csv (un ejemplo por tipo de error y modelo).

    uv run python error_analysis.py
"""
import re
from collections import Counter

import pandas as pd

from src.eval_utils import OUT, _norm, get_split, parse_generation

MODELOS = {"FLAN-T5 zero-shot": "zeroshot_v2", "FLAN-T5 few-shot (k=4)": "fewshot_k4_v2",
           "FLAN-T5 + LoRA": "lora", "Claude Sonnet 5.5": "sonnet_v2"}


def partes(raw):
    return [p.strip() for p in re.split(r"[,;\n]", str(raw)) if p.strip()]


def copia_lista(raw, orden, n=4):
    """True si la salida tiene n o más géneros seguidos en el orden de la lista del prompt."""
    idx = [orden.get(_norm(p)) for p in partes(raw)]
    racha = 1
    for a, b in zip(idx, idx[1:]):
        racha = racha + 1 if a is not None and b is not None and b == a + 1 else 1
        if racha >= n:
            return True
    return False


def main():
    test, genres = get_split("test")
    real = dict(zip(test.index, test["genres"]))
    validos = {_norm(g) for g in genres}
    orden = {_norm(g): i for i, g in enumerate(genres)}

    filas, fp_fn, ejemplos, preds = [], [], [], {}
    for modelo, name in MODELOS.items():
        df = pd.read_csv(OUT / f"pred_{name}_test.csv", keep_default_na=False).set_index("id")
        raw = df["raw_output"].astype(str)
        pred = {i: parse_generation(r, genres) for i, r in raw.items()}
        preds[modelo] = pred
        flags = pd.DataFrame({
            "inválida": [len(pred[i]) == 0 for i in raw.index],
            "fuera de la lista": [any(_norm(p) not in validos for p in partes(r)) for r in raw],
            "repetición": [max(Counter(_norm(p) for p in partes(r)).values(), default=0) > 1 for r in raw],
            "copia de la lista": [copia_lista(r, orden) for r in raw],
            "más de 5 géneros": [len(set(_norm(p) for p in partes(r)) & validos) > 5 for r in raw],
        }, index=raw.index)
        inter = pd.Series({i: len(set(pred[i]) & set(real[i])) for i in raw.index})
        n_pred = pd.Series({i: len(pred[i]) for i in raw.index})
        n_real = pd.Series({i: len(real[i]) for i in raw.index})
        exacto = pd.Series({i: set(pred[i]) == set(real[i]) for i in raw.index})
        fila = {"modelo": modelo, **flags.mean().to_dict(),
                "acierto exacto": exacto.mean(), "parcial": ((inter > 0) & ~exacto).mean(),
                "fallo total": (inter == 0).mean(),
                "predice más géneros": (n_pred > n_real).mean(), "predice menos géneros": (n_pred < n_real).mean(),
                "géneros predichos (media)": n_pred.mean(), "géneros reales (media)": n_real.mean()}
        filas.append(fila)

        c_fp, c_fn = Counter(), Counter()
        for i in raw.index:
            c_fp.update(set(pred[i]) - set(real[i]))
            c_fn.update(set(real[i]) - set(pred[i]))
        for g in genres:
            fp_fn.append({"modelo": modelo, "género": g, "falsos_positivos": c_fp[g], "falsos_negativos": c_fn[g]})

        tipos = {**{c: flags[c] for c in flags.columns}, "fallo total": inter == 0}
        for tipo, mask in tipos.items():
            if mask.any():
                i = mask[mask].index[0]
                ejemplos.append({"modelo": modelo, "tipo": tipo, "id": i, "titulo": test.loc[i, "title"],
                                 "real": ", ".join(real[i]), "salida_cruda": raw[i][:200], "parseado": ", ".join(pred[i])})

    tabla = pd.DataFrame(filas).set_index("modelo")
    tabla.to_csv(OUT / "errores_llm.csv")
    pd.DataFrame(fp_fn).to_csv(OUT / "errores_llm_generos.csv", index=False)
    pd.DataFrame(ejemplos).to_csv(OUT / "errores_llm_ejemplos.csv", index=False)

    pd.set_option("display.width", 200)
    print(tabla.T.round(3).to_string())
    g = pd.DataFrame(fp_fn)
    for m in MODELOS:
        s = g[g.modelo == m]
        print(f"\n{m}: más FP {s.nlargest(3, 'falsos_positivos')[['género', 'falsos_positivos']].values.tolist()}"
              f" · más FN {s.nlargest(3, 'falsos_negativos')[['género', 'falsos_negativos']].values.tolist()}")


if __name__ == "__main__":
    main()
