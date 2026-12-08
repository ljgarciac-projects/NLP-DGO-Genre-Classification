"""
PASO 5 · FLAN-T5-base + LoRA (se entrena un adapter pequeño; los pesos del modelo base quedan congelados).

  Elegir hiperparámetros en VALIDACIÓN (ejemplos):
      python flan_lora.py --r 8  --lr 1e-3
      python flan_lora.py --r 16 --lr 5e-4
  Evaluación final, UNA sola vez, con la mejor configuración:
      python flan_lora.py --r 8 --lr 1e-3 --test
  Prueba rápida (humo):  python flan_lora.py --limit 64 --epochs 1

El texto objetivo es la lista de géneros reales separados por comas (los más frecuentes primero).
Se guarda el adapter con menor pérdida en validación; el test no interviene en ninguna decisión.
"""
import argparse
import math
import shutil
import time

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import get_linear_schedule_with_warmup

from src.eval_utils import (MODELS, SEED, binarize, check_test_unused, get_split, mark_test_used, parse_generation,
                            score_and_log, update_flan_config)
from src.flan_common import MODEL_NAME, build_prompt, generate_texts, get_device, load_model

MAX_IN, MAX_OUT = 384, 48


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=int, default=8, help="rango de LoRA")
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2, help="acumulación de gradiente (batch efectivo = batch × accum)")
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v1")
    ap.add_argument("--test", action="store_true", help="evaluar también en test (UNA sola vez)")
    ap.add_argument("--limit", type=int, default=None, help="usar solo N títulos (prueba rápida)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.test and not args.limit:
        check_test_unused("lora", args.force)

    np.random.seed(SEED); torch.manual_seed(SEED)
    device = get_device()
    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda" and torch.cuda.is_bf16_supported()))
    run = f"lora_r{args.r}_lr{args.lr}_e{args.epochs}_{args.prompt}"
    adapter_dir = MODELS / run

    # ── Datos: entrada = prompt con la sinopsis; objetivo = géneros reales (más frecuentes primero) ──
    train_df, genres = get_split("train", args.limit)
    val_df, _ = get_split("val", args.limit)
    freq = dict(zip(genres, binarize(train_df["genres"], genres).sum(0)))
    tok, base = load_model()

    def encode(df):
        X = tok([build_prompt(p, genres, args.prompt) for p in df["plot"]], truncation=True, max_length=MAX_IN)["input_ids"]
        Y = tok([", ".join(sorted(gs, key=lambda g: -freq[g])) for gs in df["genres"]], truncation=True, max_length=MAX_OUT)["input_ids"]
        return X, Y

    (Xtr, Ytr), (Xva, Yva) = encode(train_df), encode(val_df)

    def batches(X, Y, shuffle):
        idx = np.random.permutation(len(X)) if shuffle else np.arange(len(X))
        for s in range(0, len(idx), args.batch):
            b = idx[s:s + args.batch]
            enc = tok.pad({"input_ids": [X[i] for i in b]}, return_tensors="pt")
            L = max(len(Y[i]) for i in b)
            labels = torch.tensor([Y[i] + [-100] * (L - len(Y[i])) for i in b])        # -100: el relleno no cuenta en la pérdida
            yield enc["input_ids"].to(device), enc["attention_mask"].to(device), labels.to(device)

    # ── Modelo con LoRA en las proyecciones q y v de la atención ──
    model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=args.r, lora_alpha=args.alpha,
                                            lora_dropout=0.05, target_modules=["q", "v"])).to(device)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    steps = math.ceil(len(Xtr) / (args.batch * args.accum)) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)

    # ── Entrenamiento: nos quedamos con el adapter de menor pérdida en validación ──
    best, history, t0 = float("inf"), [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        n_b = math.ceil(len(Xtr) / args.batch)
        for i, (ids, mask, labels) in enumerate(batches(Xtr, Ytr, shuffle=True)):
            with amp:
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss / args.accum
            loss.backward()
            if (i + 1) % args.accum == 0 or i + 1 == n_b:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        model.eval()
        with torch.no_grad(), amp:
            losses = [model(input_ids=a, attention_mask=m, labels=l).loss.item() for a, m, l in batches(Xva, Yva, shuffle=False)]
        val_loss = float(np.mean(losses))
        history.append(round(val_loss, 4))
        print(f"época {ep}/{args.epochs} · pérdida en validación {val_loss:.4f} · {(time.time() - t0) / 60:.1f} min")
        if val_loss < best:
            best = val_loss
            model.save_pretrained(adapter_dir)
    train_min = (time.time() - t0) / 60

    # ── Recargar el mejor adapter y evaluar ──
    _, base2 = load_model()
    model = PeftModel.from_pretrained(base2, str(adapter_dir)).to(device)
    params = {"modelo": MODEL_NAME, "variante": "LoRA", "r": args.r, "alpha": args.alpha, "lr": args.lr, "epochs": args.epochs,
              "batch_efectivo": args.batch * args.accum, "prompt": args.prompt, "decoding": "greedy",
              "val_loss_por_epoca": history, "train_minutos": round(train_min, 1), "adapter": str(adapter_dir)}

    def evaluar(split_name, df, name):
        texts = generate_texts(model, tok, [build_prompt(p, genres, args.prompt) for p in df["plot"]])
        y_pred = binarize([parse_generation(t, genres) for t in texts], genres)
        score_and_log(name, split_name, df, y_pred, genres, params, raw=texts)

    evaluar("val", val_df, run)
    if args.test:
        test_df, _ = get_split("test", args.limit)
        evaluar("test", test_df, "lora")                       # pred_lora_test.csv: lo que lee compare.py
        if not args.limit:
            mark_test_used("lora")
            shutil.copytree(adapter_dir, MODELS / "lora_final", dirs_exist_ok=True)   # el adapter que usa la app de Streamlit
            update_flan_config(lora_prompt=args.prompt, lora_run=run)


if __name__ == "__main__":
    main()
