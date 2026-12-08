"""
Evalúa un adapter LoRA YA ENTRENADO, sin reentrenar.

Sirve para el test final: se evalúa exactamente el adapter que se eligió con validación (no uno nuevo reentrenado,
que por el no determinismo de la GPU podría diferir un poco), y se ahorra más de una hora.

  Test final, UNA sola vez:   python flan_lora_eval.py --adapter lora_r16_lr0.001_e5_v1 --split test
  Revisar en validación:      python flan_lora_eval.py --adapter lora_r16_lr0.001_e5_v1 --split val
Con --split test deja el adapter en models/lora_final/ (lo usa la app) y escribe results/pred_lora_test.csv (lo lee compare.py).
"""
import argparse
import shutil

from src.eval_utils import (MODELS, binarize, check_test_unused, get_split, mark_test_used, parse_generation,
                            score_and_log, update_flan_config)
from src.flan_common import MODEL_NAME, build_prompt, generate_texts, get_device, load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="nombre de la carpeta del adapter dentro de models/")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--prompt", choices=["v1", "v2"], default=None, help="por defecto, el del nombre del adapter (…_v1 / …_v2)")
    ap.add_argument("--limit", type=int, default=None, help="usar solo los primeros N títulos (prueba rápida)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    adapter_dir = MODELS / args.adapter
    if not adapter_dir.exists():
        raise SystemExit(f"No existe {adapter_dir}. Revise el nombre con: dir models")
    prompt = args.prompt or ("v2" if args.adapter.endswith("_v2") else "v1")
    final = args.split == "test" and not args.limit
    if final:
        check_test_unused("lora", args.force)

    df, genres = get_split(args.split, args.limit)
    device = get_device()
    print(f"Dispositivo: {device} · adapter {args.adapter} · prompt {prompt} · {len(df)} títulos de {args.split}")
    from peft import PeftModel
    tok, base = load_model()
    model = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)

    texts = generate_texts(model, tok, [build_prompt(p, genres, prompt) for p in df["plot"]])
    y_pred = binarize([parse_generation(t, genres) for t in texts], genres)
    name = "lora" if args.split == "test" else f"{args.adapter}_reeval"
    score_and_log(name, args.split, df, y_pred, genres,
                  {"modelo": MODEL_NAME, "variante": "LoRA (adapter ya entrenado)", "adapter": args.adapter,
                   "prompt": prompt, "decoding": "greedy"}, raw=texts)

    if final:
        mark_test_used("lora")
        shutil.copytree(adapter_dir, MODELS / "lora_final", dirs_exist_ok=True)     # el adapter que usa la app de Streamlit
        update_flan_config(lora_prompt=prompt, lora_run=args.adapter)
        print("Listo: results/pred_lora_test.csv (compare.py) y models/lora_final/ (app).")


if __name__ == "__main__":
    main()
