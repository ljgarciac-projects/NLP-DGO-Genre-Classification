"""
PASO 5 · FLAN-T5-base en zero-shot (sin entrenar nada: solo el prompt).

  Elegir el prompt en VALIDACIÓN:   python flan_zeroshot.py --split val --prompt v1
                                    python flan_zeroshot.py --split val --prompt v2
  Evaluación final, UNA sola vez:   python flan_zeroshot.py --split test --prompt <el mejor>
  Prueba rápida (20 títulos):       python flan_zeroshot.py --split val --limit 20
"""
import argparse
import time

from src.eval_utils import (binarize, check_test_unused, get_split, mark_test_used, parse_generation,
                            score_and_log, update_flan_config)
from src.flan_common import MODEL_NAME, build_prompt, generate_texts, get_device, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    ap.add_argument("--limit", type=int, default=None, help="usar solo los primeros N títulos (prueba rápida)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    name = f"zeroshot_{args.prompt}"
    if args.split == "test" and not args.limit:
        check_test_unused(name, args.force)

    df, genres = get_split(args.split, args.limit)
    device = get_device()
    print(f"Dispositivo: {device} · {len(df)} títulos de {args.split}")
    tok, model = load_model()
    model.to(device)

    prompts = [build_prompt(p, genres, args.prompt) for p in df["plot"]]
    t0 = time.time()
    texts = generate_texts(model, tok, prompts)
    seg = (time.time() - t0) / len(df)

    y_pred = binarize([parse_generation(t, genres) for t in texts], genres)
    score_and_log(name, args.split, df, y_pred, genres,
                  {"modelo": MODEL_NAME, "variante": "zero-shot", "prompt": args.prompt, "decoding": "greedy",
                   "latencia_s_por_titulo": round(seg, 3)}, raw=texts)

    if args.split == "test" and not args.limit:                 # primero lo importante: bloquear el test y fijar el prompt de la app
        mark_test_used(name)
        update_flan_config(zeroshot_prompt=args.prompt)

    print("\nEjemplos (salida cruda -> generos reales):")
    for t, gs in list(zip(texts, df["genres"]))[:5]:
        print(f"  {t!r}  ->  {gs}")


if __name__ == "__main__":
    main()
