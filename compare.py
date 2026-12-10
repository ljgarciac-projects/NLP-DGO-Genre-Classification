"""
PASO 6 · Comparación final sobre el MISMO test: tabla de métricas, F1 por género, intervalo bootstrap,
ejemplos corregidos/dañados y una muestra de errores para revisar a mano.

Uso:  python compare.py                      (usa el prompt v1 de zero-shot)
      python compare.py --zeroshot v2        (si v2 ganó en validación)
      python compare.py --zeroshot v2 --fewshot 4 --sonnet     (agrega few-shot con el k elegido y Claude Sonnet)
Genera en results/ (los lee la pestaña «Comparación de modelos» de Streamlit): tabla_resultados.csv · f1_por_genero.csv/.png · bootstrap.csv · costos.csv · ejemplos_corregidos_danados.csv · errores_para_revision.csv
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.eval_utils import (MAX_LABELS, OUT, SEED, bootstrap_diff, binarize, compute_metrics, genre_groups, get_split,
                            load_predictions, per_genre_table, load_data)


def sample_f1(y, p):
    """F1 por título (entre sus géneros reales y los predichos)."""
    tp = (y & p).sum(1)
    den = y.sum(1) + p.sum(1)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zeroshot", default="v1", choices=["v1", "v2"])
    ap.add_argument("--fewshot", type=int, choices=[2, 4, 8], default=None, help="k de few-shot elegido en validación")
    ap.add_argument("--sonnet", action="store_true", help="incluir Claude Sonnet 5.5 (claude_sonnet.py)")
    args = ap.parse_args()

    test_df, genres = get_split("test")
    train_df, _ = get_split("train")
    y_true = binarize(test_df["genres"], genres)
    groups = genre_groups(train_df, genres)

    runs = {"Trivial (Drama + Comedy)": "trivial", "Baseline híbrido": "baseline",
            f"FLAN-T5 zero-shot ({args.zeroshot})": f"zeroshot_{args.zeroshot}", "FLAN-T5 + LoRA": "lora"}
    fs = f"FLAN-T5 few-shot (k={args.fewshot})"
    son = "Claude Sonnet 5.5 zero-shot"
    if args.fewshot:
        runs[fs] = f"fewshot_k{args.fewshot}_v2"
    if args.sonnet:
        runs[son] = "sonnet_v2"
    preds, raws = {}, {}
    for label, name in runs.items():
        if not (OUT / f"pred_{name}_test.csv").exists():
            print(f"(falta results/pred_{name}_test.csv: se omite '{label}')")
            continue
        ids, y_pred, t = load_predictions(name, "test", genres)
        assert list(ids) == list(test_df.index), f"{name}: los títulos de test no coinciden con el split"
        preds[label], raws[label] = y_pred, t.get("raw_output")

    # ── 0. Datos del protocolo, para mostrarlos en la app ──
    _, split, _ = load_data()
    (OUT / "info.json").write_text(json.dumps({
        "n_train": len(split["train"]), "n_val": len(split["val"]), "n_test": len(split["test"]),
        "n_generos": len(genres), "minoritarios": groups.loc[groups["group"] == "minoritario", "genre"].tolist(),
        "zeroshot_prompt": args.zeroshot, "max_labels": MAX_LABELS, "fewshot_k": args.fewshot,
        "sonnet_model": "claude-sonnet-5-5" if args.sonnet else None}, indent=1))

    # ── 0b. Predicciones de test de todos los modelos (las usa la pestaña «Métricas por modelo» de la app) ──
    nombres_g = lambda y: ", ".join(g for g, v in zip(genres, y) if v)
    pd.concat([pd.DataFrame({"modelo": label, "id": test_df.index,
                             "true_genres": [nombres_g(r) for r in y_true],
                             "predicted_genres": [nombres_g(r) for r in p]})
               for label, p in preds.items()]).to_csv(OUT / "test_predicciones.csv", index=False)

    # ── 1. Tabla principal ──
    tabla = pd.DataFrame({k: compute_metrics(y_true, p) for k, p in preds.items()}).T
    tabla.to_csv(OUT / "tabla_resultados.csv")
    print("\n=== Resultados sobre el test (mismos títulos para todos) ===")
    print(tabla.round(3).to_string())

    # ── 2. F1 por género y por grupo ──
    f1g = pd.DataFrame({k: per_genre_table(y_true, p, groups)["f1"].values for k, p in preds.items()}, index=genres)
    f1g.insert(0, "grupo", groups["group"].values)
    f1g.insert(1, "n_train", groups["n_train"].values)
    f1g = f1g.sort_values("n_train", ascending=False)
    f1g.to_csv(OUT / "f1_por_genero.csv")
    print("\n=== F1 medio por grupo de géneros ===")
    print(f1g.groupby("grupo").mean(numeric_only=True).drop(columns="n_train").round(3).to_string())
    cols = [c for c in preds if c != "Trivial (Drama + Comedy)"]
    ax = f1g[cols].plot.barh(figsize=(8, 8), width=0.8)
    ax.invert_yaxis(); ax.set_xlabel("F1 en test"); ax.set_title("F1 por género (de más a menos frecuente en train)")
    plt.tight_layout(); plt.savefig(OUT / "f1_por_genero.png", dpi=130); plt.close()

    # ── 3. Intervalo bootstrap de la diferencia de F1 macro (1 000 remuestreos de títulos) ──
    lora, base = "FLAN-T5 + LoRA", "Baseline híbrido"
    zs = f"FLAN-T5 zero-shot ({args.zeroshot})"
    filas = []
    for a, b in ((lora, base), (lora, zs), (zs, base), (fs, zs), (fs, base), (son, lora), (son, base)):
        if a in preds and b in preds:
            d, lo, hi = bootstrap_diff(y_true, preds[a], preds[b])
            filas.append({"comparación": f"{a} - {b}", "dif_F1_macro": d, "IC95_inf": lo, "IC95_sup": hi, "incluye_0": lo <= 0 <= hi})
    if filas:
        boot = pd.DataFrame(filas)
        boot.to_csv(OUT / "bootstrap.csv", index=False)
        print("\n=== Diferencia de F1 macro con IC 95 % (bootstrap) ===")
        print(boot.round(3).to_string(index=False))

    # ── 3b. Costo por título: tokens, latencia y USD (escritos por flan_fewshot.py, lora_latency.py y claude_sonnet.py) ──
    # La latencia de LoRA se mide en validación (lora_latency.py): si no hay archivo de test se usa el de validación.
    filas = []
    for label, name in runs.items():
        path = next((q for q in (OUT / f"costo_{name}_test.json", OUT / f"costo_{name}_val.json") if q.exists()), None)
        if label in preds and path is not None:
            d = json.loads(path.read_text(encoding="utf-8"))
            filas.append({"modelo": label, "medido_en": d.get("split", "test"), **{k: d.get(k) for k in (
                "tokens_entrada_por_titulo", "tokens_salida_por_titulo", "tokens_entrada_zeroshot_por_titulo",
                "latencia_s_por_titulo", "costo_usd_total", "costo_usd_por_1000_titulos", "dispositivo", "tarifa")}})
    if filas:
        costos = pd.DataFrame(filas).dropna(axis=1, how="all")
        costos.to_csv(OUT / "costos.csv", index=False)
        print("\n=== Costo por título (test) ===")
        print(costos.to_string(index=False))

    # ── 4. Títulos corregidos y dañados por LoRA frente al baseline ──
    if lora in preds and base in preds:
        diff = sample_f1(y_true, preds[lora]) - sample_f1(y_true, preds[base])
        def fila(i, tipo):
            nombres = lambda y: ", ".join(g for g, v in zip(genres, y) if v)
            return {"tipo": tipo, "titulo": test_df["title"].iloc[i], "sinopsis": test_df["plot"].iloc[i][:200],
                    "real": nombres(y_true[i]), "baseline": nombres(preds[base][i]), "lora": nombres(preds[lora][i]),
                    "mejora_F1_titulo": round(float(diff[i]), 2)}
        orden = np.argsort(diff)
        ej = pd.DataFrame([fila(i, "corregido por LoRA") for i in orden[::-1][:10]] + [fila(i, "dañado por LoRA") for i in orden[:10]])
        ej.to_csv(OUT / "ejemplos_corregidos_danados.csv", index=False)
        print(f"\nTítulos donde LoRA mejora: {(diff > 0).sum()} · empeora: {(diff < 0).sum()} · igual: {(diff == 0).sum()}")
        print("Guardados 10 corregidos y 10 dañados en results/ejemplos_corregidos_danados.csv")

        # ── 5. Muestra de 30 errores de LoRA para clasificar a mano (columna tipo_error vacía) ──
        err = np.where(sample_f1(y_true, preds[lora]) < 1)[0]
        pick = np.random.default_rng(SEED).choice(err, size=min(30, len(err)), replace=False)
        raw = raws[lora]
        rev = pd.DataFrame({"id": test_df.index[pick], "titulo": test_df["title"].values[pick],
                            "sinopsis": test_df["plot"].values[pick],
                            "n_palabras_sinopsis": test_df["plot"].str.split().str.len().values[pick],
                            "real": [", ".join(g for g, v in zip(genres, y_true[i]) if v) for i in pick],
                            "lora": [", ".join(g for g, v in zip(genres, preds[lora][i]) if v) for i in pick],
                            "salida_cruda": raw.values[pick] if raw is not None else "",
                            "salida_invalida": preds[lora][pick].sum(1) == 0,
                            "tipo_error (completar)": ""})
        rev.to_csv(OUT / "errores_para_revision.csv", index=False)
        print("Muestra de 30 errores para revisar a mano en results/errores_para_revision.csv")


if __name__ == "__main__":
    main()
