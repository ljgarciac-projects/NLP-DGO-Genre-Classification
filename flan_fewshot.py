"""
PASO 5d · FLAN-T5-base en few-shot: el prompt v2 con k ejemplos resueltos de train (sin entrenar nada).

Los ejemplos salen de un banco FIJO y DIVERSO (src/prompts.py · select_fewshot_bank): los mismos k ejemplos para
todos los títulos, elegidos para cubrir el mayor número de géneros. Los bancos están anidados (k=2 ⊂ k=4 ⊂ k=8).

  Elegir k en VALIDACIÓN:          python flan_fewshot.py --split val --k 2
                                   python flan_fewshot.py --split val --k 4
                                   python flan_fewshot.py --split val --k 8
  Evaluación final, UNA sola vez:  python flan_fewshot.py --split test --k <el mejor>
  Prueba rápida (20 títulos):      python flan_fewshot.py --split val --k 8 --limit 20
"""
import argparse
import json
import time

from src.eval_utils import (OUT, binarize, check_test_unused, get_split, mark_test_used, parse_generation,
                            score_and_log, update_flan_config)
from src.flan_common import (FEWSHOT_MAX_IN, MIN_SHOT_WORDS, MODEL_NAME, build_prompt, fit_fewshot_prompt,  # noqa: F401
                              generate_texts, get_device, load_model)
from src.prompts import answer_text, select_fewshot_bank

PROMPT = "v2"               # el prompt que ganó en zero-shot (validación)
K_MAX = 8
MAX_IN = FEWSHOT_MAX_IN


def get_bank(genres):
    """Calcula el banco sobre train (determinista) y lo guarda en results/ para el informe."""
    train_df, _ = get_split("train")
    freq = dict(zip(genres, binarize(train_df["genres"], genres).sum(0)))
    ids = select_fewshot_bank(train_df, genres, k_max=K_MAX)
    bank = [{"id": int(i), "plot": train_df.loc[i, "plot"], "genres": answer_text(train_df.loc[i, "genres"], freq)}
            for i in ids]
    cubiertos = {g for b in bank for g in b["genres"].split(", ")}
    (OUT / "fewshot_bank.json").write_text(json.dumps(
        {"prompt": PROMPT, "ejemplos": bank, "generos_sin_ejemplo_k8": [g for g in genres if g not in cubiertos]},
        indent=1, ensure_ascii=False), encoding="utf-8")
    return bank


def fit_prompt(plot, genres, shots, tok):
    """Arma el prompt (src/flan_common.fit_fewshot_prompt). Devuelve (prompt, n_tokens, recortado)."""
    return fit_fewshot_prompt(plot, genres, shots, tok, PROMPT, MAX_IN, MIN_SHOT_WORDS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--k", type=int, choices=[2, 4, 8], default=4)
    ap.add_argument("--limit", type=int, default=None, help="usar solo los primeros N títulos (prueba rápida)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    name = f"fewshot_k{args.k}_{PROMPT}"
    final = args.split == "test" and not args.limit
    if final:
        check_test_unused("fewshot", args.force)

    df, genres = get_split(args.split, args.limit)
    bank = get_bank(genres)
    shots = [(b["plot"], b["genres"]) for b in bank[:args.k]]
    device = get_device()
    print(f"Dispositivo: {device} · k = {args.k} · {len(df)} títulos de {args.split}")
    print("Ejemplos del prompt:\n" + "\n".join(f"  [{b['id']}] {b['genres']}" for b in bank[:args.k]))
    tok, model = load_model()
    model.to(device)

    built = [fit_prompt(p, genres, shots, tok) for p in df["plot"]]
    prompts = [b[0] for b in built]
    n_tok = [b[1] for b in built]
    n_recortados = sum(b[2] for b in built)
    n_objetivo_cortado = sum(t > MAX_IN for t in n_tok)       # solo pasa si la sinopsis objetivo sola no cabe
    zs_tok = sum(len(tok(build_prompt(p, genres, PROMPT))["input_ids"]) for p in df["plot"]) / len(df)
    print(f"Tokens de entrada por título: media {sum(n_tok) / len(n_tok):.0f} · máx {max(n_tok)} "
          f"(zero-shot: {zs_tok:.0f}) · ejemplos acortados en {n_recortados} prompts · "
          f"objetivo recortado en {n_objetivo_cortado}")
    print("\n--- Prompt de ejemplo ---\n" + prompts[0] + "\n-------------------------")

    t0 = time.time()
    texts = generate_texts(model, tok, prompts, batch_size=16, max_input_tokens=MAX_IN)
    seg = (time.time() - t0) / len(df)
    out_tok = sum(len(tok(t)["input_ids"]) for t in texts) / len(df)

    y_pred = binarize([parse_generation(t, genres) for t in texts], genres)
    m = score_and_log(name, args.split, df, y_pred, genres,
                      {"modelo": MODEL_NAME, "variante": "few-shot", "prompt": PROMPT, "k": args.k,
                       "ejemplos_ids": [b["id"] for b in bank[:args.k]], "decoding": "greedy", "max_input": MAX_IN,
                       "tokens_entrada_media": round(sum(n_tok) / len(n_tok), 1),
                       "tokens_entrada_zeroshot_media": round(zs_tok, 1), "prompts_acortados": n_recortados,
                       "objetivo_recortado": n_objetivo_cortado, "latencia_s_por_titulo": round(seg, 3)}, raw=texts)
    (OUT / f"costo_{name}_{args.split}.json").write_text(json.dumps({
        "modelo": f"FLAN-T5 few-shot (k={args.k})", "split": args.split, "n": len(df),
        "tokens_entrada_por_titulo": round(sum(n_tok) / len(n_tok), 1), "tokens_salida_por_titulo": round(out_tok, 1),
        "tokens_entrada_zeroshot_por_titulo": round(zs_tok, 1), "latencia_s_por_titulo": round(seg, 3),
        "costo_usd_total": 0.0, "dispositivo": device, "f1_macro": m["f1_macro"]}, indent=1), encoding="utf-8")

    if final:
        mark_test_used("fewshot")
        update_flan_config(fewshot_k=args.k, fewshot_prompt=PROMPT)

    print("\nEjemplos (salida cruda -> géneros reales):")
    for t, gs in list(zip(texts, df["genres"]))[:5]:
        print(f"  {t!r}  ->  {gs}")


if __name__ == "__main__":
    main()
