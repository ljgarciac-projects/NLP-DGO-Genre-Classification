"""
Sensibilidad al LÍMITE DE GÉNEROS por título (3, 4, 5 o sin límite), para TODOS los modelos con la misma regla.

Por qué existe: el parser de FLAN-T5 y el decodificador del baseline conservan como máximo N géneros. Con N = 3 se descartaban
géneros que el modelo sí había generado. Para que la comparación sea justa, N debe ser el mismo para todos los modelos
y debe decidirse con VALIDACIÓN, no con test.

  Decidir N con validación:     python cap_sensitivity.py --split val --lora lora_r16_lr0.001_e5_v1 --zeroshot zeroshot_v2
  Reportar en test (informe):   python cap_sensitivity.py --split test
  Con few-shot y Sonnet:         python cap_sensitivity.py --split test --fewshot fewshot_k4_v2 --sonnet sonnet_v2
No genera nada nuevo con los modelos: re-lee las salidas crudas de FLAN-T5 y las probabilidades del baseline ya guardadas.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.eval_utils import OUT, binarize, compute_metrics, get_split, parse_generation
from train import decode_row

CAPS = (3, 4, 5, 27)          # 27 = sin límite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--zeroshot", default="zeroshot_v2")
    ap.add_argument("--lora", default="lora", help="nombre del run de LoRA (en val: p. ej. lora_r16_lr0.001_e5_v1; en test: lora)")
    ap.add_argument("--fewshot", default=None, help="nombre del run few-shot (p. ej. fewshot_k4_v2)")
    ap.add_argument("--sonnet", default=None, help="nombre del run de Claude Sonnet (sonnet_v2)")
    args = ap.parse_args()

    df, genres = get_split(args.split)
    y_true = binarize(df["genres"], genres)
    rows = []

    # Baseline: se re-decodifica con las probabilidades guardadas y los mismos umbrales
    p_path = OUT / f"proba_baseline_{args.split}.npy"
    if p_path.exists():
        proba = np.load(p_path)
        thr = json.loads((OUT / "baseline_thresholds.json").read_text())
        thr_vec = np.array([thr[g] for g in genres])
        for cap in CAPS:
            y = np.zeros(proba.shape, dtype=int)
            for r, p in enumerate(proba):
                y[r, decode_row(p, thr_vec, max_labels=cap)] = 1
            rows.append(("Baseline híbrido", cap, y))
    else:
        print(f"(falta {p_path.name}: ejecute train.py de nuevo para incluir el baseline)")

    # FLAN-T5 y Claude: se re-lee la salida cruda guardada y se vuelve a parsear con otro límite
    generativos = [("FLAN-T5 zero-shot", args.zeroshot), ("FLAN-T5 + LoRA", args.lora)]
    if args.fewshot:
        generativos.append(("FLAN-T5 few-shot", args.fewshot))
    if args.sonnet:
        generativos.append(("Claude Sonnet 5.5", args.sonnet))
    for label, name in generativos:
        path = OUT / f"pred_{name}_{args.split}.csv"
        if not path.exists():
            print(f"(falta {path.name}: se omite '{label}')")
            continue
        raw = pd.read_csv(path)["raw_output"].fillna("")
        for cap in CAPS:
            rows.append((label, cap, binarize([parse_generation(t, genres, max_labels=cap) for t in raw], genres)))

    tabla = pd.DataFrame([{"modelo": m, "límite": ("sin límite" if c == 27 else c), **compute_metrics(y_true, y),
                           "géneros_por_título": round(float(y.sum(1).mean()), 2)} for m, c, y in rows])
    print(f"\n=== {args.split}: F1 según el límite de géneros por título (reales: {y_true.sum(1).mean():.2f} por título) ===")
    print(tabla.pivot(index="modelo", columns="límite", values="f1_macro").round(3).reindex(columns=[3, 4, 5, "sin límite"]).to_string())
    print("\nF1 micro:")
    print(tabla.pivot(index="modelo", columns="límite", values="f1_micro").round(3).reindex(columns=[3, 4, 5, "sin límite"]).to_string())
    print("\nGéneros predichos por título:")
    print(tabla.pivot(index="modelo", columns="límite", values="géneros_por_título").reindex(columns=[3, 4, 5, "sin límite"]).to_string())
    tabla.to_csv(OUT / f"sensibilidad_limite_{args.split}.csv", index=False)
    print(f"\nGuardado en results/sensibilidad_limite_{args.split}.csv")


if __name__ == "__main__":
    main()
