"""Paso 5c-bis · Latencia por título de FLAN-T5 + LoRA (el adapter final), para la tabla de costos.

Se mide sobre 300 títulos de VALIDACIÓN (no toca el test) en lotes, igual que la latencia del few-shot.
El costo de API es 0: corre en la GPU local. Escribe results/costo_lora_val.json; compare.py lo agrega a costos.csv.

    uv run python lora_latency.py
"""
import json
import time

from peft import PeftModel

from src.eval_utils import OUT, get_split
from src.flan_common import build_prompt, generate_texts, get_device, load_model
from src.model_utils import FLAN_LORA, LORA_DIR, flan_prompt_version

N = 300


def main():
    df, genres = get_split("val", N)
    device = get_device()
    tok, base = load_model()
    model = PeftModel.from_pretrained(base, str(LORA_DIR)).to(device)
    prompts = [build_prompt(p, genres, flan_prompt_version(FLAN_LORA)) for p in df["plot"]]
    generate_texts(model, tok, prompts[:32])                    # calentamiento (carga de kernels CUDA)
    t0 = time.time()
    texts = generate_texts(model, tok, prompts)
    seg = (time.time() - t0) / len(prompts)
    res = {
        "modelo": "FLAN-T5 + LoRA", "split": "val", "n": len(prompts),
        "tokens_entrada_por_titulo": round(sum(len(tok(p)["input_ids"]) for p in prompts) / len(prompts), 1),
        "tokens_salida_por_titulo": round(sum(len(tok(t)["input_ids"]) for t in texts) / len(texts), 1),
        "latencia_s_por_titulo": round(seg, 3), "costo_usd_total": 0.0, "dispositivo": device,
    }
    (OUT / "costo_lora_val.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
