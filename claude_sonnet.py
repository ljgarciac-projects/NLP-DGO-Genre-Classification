"""
PASO 5e · Claude Sonnet 5.5 (API de Anthropic) como referencia sin entrenamiento: zero-shot con el MISMO prompt v2
de FLAN-T5, respuesta en texto libre y el MISMO parser (parse_generation). No se entrena ni se ajusta nada.

Se usa la Batch API (50 % más barata, asíncrona: normalmente minutos, máximo 24 h). La clave se lee de la variable
ANTHROPIC_API_KEY, que se puede poner en un archivo .env en la raíz del repositorio (ver .env.example; .env no va a git).

  Prueba rápida (5 títulos):       python claude_sonnet.py submit --split val --limit 5
                                   python claude_sonnet.py collect --split val
  Validación completa:             python claude_sonnet.py submit --split val
                                   python claude_sonnet.py collect --split val
  Test, UNA sola vez:              python claude_sonnet.py submit --split test
                                   python claude_sonnet.py collect --split test
  Reintentar solo los fallidos:    python claude_sonnet.py submit --split test --retry-failed
  Latencia en tiempo real (H4):    python claude_sonnet.py latency --n 20

Sonnet 5.5 no acepta temperature ni thinking «disabled»: se usa thinking «between_tools», que en una llamada sin
herramientas equivale a responder sin razonamiento previo. La salida no es determinista: se reporta una sola corrida.
"""
import argparse
import json
import os
import sys
import time

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request
from dotenv import load_dotenv

from src.eval_utils import (OUT, ROOT, binarize, check_test_unused, get_split, mark_test_used, parse_generation,
                            score_and_log)
from src.prompts import build_prompt

MODEL = "claude-sonnet-5-5"
PROMPT = "v2"
NAME = f"sonnet_{PROMPT}"
MAX_TOKENS = 128                     # la respuesta son 1 a 3 géneros: unas 15 palabras
PRICE_IN, PRICE_OUT = 2.00, 10.00    # USD por millón de tokens (tarifa estándar); la Batch API cobra el 50 %
CLAUDE_DIR = OUT / "claude"


def params(prompt):
    return MessageCreateParamsNonStreaming(
        model=MODEL, max_tokens=MAX_TOKENS,
        thinking={"type": "between_tools"},
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": prompt}],
    )


def get_client():
    load_dotenv(ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("No se encontró ANTHROPIC_API_KEY.\nCree un archivo .env en la raíz del repositorio con "
                 "ANTHROPIC_API_KEY=sk-ant-... (ver .env.example).")
    return anthropic.Anthropic()


def call_api(fn):
    """Errores de la API con un mensaje claro, del más específico al más general."""
    try:
        return fn()
    except anthropic.AuthenticationError:
        sys.exit("La API rechazó la clave (401). Revise ANTHROPIC_API_KEY en .env.")
    except anthropic.PermissionDeniedError as e:
        sys.exit(f"La clave no tiene permiso para esta operación (403): {e.message}")
    except anthropic.RateLimitError:
        sys.exit("Límite de uso de la API (429). Espere un momento y repita.")
    except anthropic.APIStatusError as e:
        sys.exit(f"Error de la API ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("No hay conexión con la API de Anthropic. Revise la red.")


def state_path(split):
    return CLAUDE_DIR / f"batch_{split}.json"


def raw_path(split):
    return CLAUDE_DIR / f"raw_{split}.json"


# ── submit ────────────────────────────────────────────────────────────────────
def submit(args):
    final = args.split == "test" and not args.limit
    if final and not args.retry_failed:
        check_test_unused("sonnet", args.force)
    CLAUDE_DIR.mkdir(exist_ok=True)
    st = json.loads(state_path(args.split).read_text()) if state_path(args.split).exists() else None

    df, genres = get_split(args.split, args.limit)
    if args.retry_failed:
        if not raw_path(args.split).exists():
            sys.exit("No hay resultados previos: ejecute primero collect.")
        raw = json.loads(raw_path(args.split).read_text(encoding="utf-8"))
        pendientes = [i for i in df.index if raw.get(str(i), {}).get("status") != "succeeded"]
        df = df.loc[pendientes]
        if df.empty:
            sys.exit("No hay títulos fallidos: nada que reenviar.")
    elif st and st.get("limit") is None and not args.force:     # una prueba con --limit no bloquea el envío completo
        sys.exit(f"Ya se envió un batch para {args.split} ({st['batches']}). Ejecute collect, "
                 "o use --force para enviar uno nuevo (se cobra otra vez).")

    reqs = [Request(custom_id=f"{args.split}-{i}", params=params(build_prompt(p, genres, PROMPT)))
            for i, p in zip(df.index, df["plot"])]
    client = get_client()
    batch = call_api(lambda: client.messages.batches.create(requests=reqs))
    batches = (st["batches"] if (st and args.retry_failed) else []) + [batch.id]
    state_path(args.split).write_text(json.dumps(
        {"batches": batches, "limit": args.limit, "model": MODEL, "prompt": PROMPT}, indent=1))
    print(f"Batch {batch.id} enviado con {len(reqs)} títulos de {args.split} · estado: {batch.processing_status}")
    print(f"Cuando termine: python claude_sonnet.py collect --split {args.split}")


# ── collect ───────────────────────────────────────────────────────────────────
def collect(args):
    if not state_path(args.split).exists():
        sys.exit(f"No hay batch enviado para {args.split}: ejecute submit primero.")
    st = json.loads(state_path(args.split).read_text())
    client = get_client()

    raw = {}
    for bid in st["batches"]:                     # los reintentos van después: si un título tuvo éxito, se conserva
        while True:
            b = call_api(lambda: client.messages.batches.retrieve(bid))
            if b.processing_status == "ended":
                break
            c = b.request_counts
            print(f"  {bid}: {b.processing_status} · en proceso {c.processing} · listos {c.succeeded}", end="\r")
            time.sleep(args.poll)
        for r in call_api(lambda: list(client.messages.batches.results(bid))):
            i = r.custom_id.split("-", 1)[1]
            if r.result.type == "succeeded":
                msg = r.result.message
                text = "".join(b.text for b in msg.content if b.type == "text")
                if msg.stop_reason == "refusal":
                    text = ""                     # una negativa cuenta como salida inválida
                raw[i] = {"status": "succeeded", "text": text, "stop_reason": msg.stop_reason,
                          "in": msg.usage.input_tokens, "out": msg.usage.output_tokens}
            elif raw.get(i, {}).get("status") != "succeeded":
                raw[i] = {"status": r.result.type, "text": "", "stop_reason": None, "in": 0, "out": 0}
    raw_path(args.split).write_text(json.dumps(raw, indent=1, ensure_ascii=False), encoding="utf-8")

    df, genres = get_split(args.split, st.get("limit"))
    faltan = [i for i in df.index if raw.get(str(i), {}).get("status") != "succeeded"]
    if faltan:
        print(f"\n{len(faltan)} títulos sin respuesta (errored/expired/canceled). Se cuentan como inválidos; "
              f"para reenviarlos: python claude_sonnet.py submit --split {args.split} --retry-failed")
    texts = [raw.get(str(i), {}).get("text", "") for i in df.index]
    y_pred = binarize([parse_generation(t, genres) for t in texts], genres)

    tin = sum(raw[k]["in"] for k in raw)
    tout = sum(raw[k]["out"] for k in raw)
    costo = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6 * 0.5
    n_ref = sum(raw[k]["stop_reason"] == "refusal" for k in raw)
    m = score_and_log(NAME, args.split, df, y_pred, genres,
                      {"modelo": MODEL, "variante": "zero-shot (API, Batch)", "prompt": PROMPT,
                       "thinking": "between_tools", "effort": "low", "max_tokens": MAX_TOKENS, "batches": st["batches"],
                       "tokens_entrada_total": tin, "tokens_salida_total": tout, "costo_usd": round(costo, 4),
                       "negativas": n_ref, "sin_respuesta": len(faltan)}, raw=texts)
    costo_path = OUT / f"costo_{NAME}_{args.split}.json"
    prev = json.loads(costo_path.read_text()) if costo_path.exists() else {}
    costo_path.write_text(json.dumps({
        **prev, "modelo": "Claude Sonnet 5.5 zero-shot", "split": args.split, "n": len(df),
        "tokens_entrada_por_titulo": round(tin / len(df), 1), "tokens_salida_por_titulo": round(tout / len(df), 1),
        "costo_usd_total": round(costo, 4), "costo_usd_por_1000_titulos": round(costo / len(df) * 1000, 4),
        "tarifa": "Batch API (50 % de la tarifa estándar)", "negativas": n_ref, "sin_respuesta": len(faltan),
        "f1_macro": m["f1_macro"]}, indent=1), encoding="utf-8")
    print(f"Tokens: entrada {tin:,} · salida {tout:,} · costo ≈ US${costo:.3f} · negativas {n_ref}")

    if args.split == "test" and not st.get("limit"):
        mark_test_used("sonnet")

    print("\nEjemplos (salida cruda -> géneros reales):")
    for t, gs in list(zip(texts, df["genres"]))[:5]:
        print(f"  {t!r}  ->  {gs}")


# ── latency ───────────────────────────────────────────────────────────────────
def latency(args):
    """Llamadas normales (no batch) sobre los primeros N títulos de VALIDACIÓN, para medir la latencia por título."""
    df, genres = get_split("val", args.n)
    client = get_client()
    tiempos, tin, tout = [], 0, 0
    for p in df["plot"]:
        t0 = time.time()
        msg = call_api(lambda: client.messages.create(**params(build_prompt(p, genres, PROMPT))))
        tiempos.append(time.time() - t0)
        tin += msg.usage.input_tokens
        tout += msg.usage.output_tokens
    tiempos.sort()
    med = tiempos[len(tiempos) // 2]
    costo = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
    print(f"Latencia por título (n = {len(tiempos)}): mediana {med:.2f} s · media {sum(tiempos) / len(tiempos):.2f} s "
          f"· costo de la prueba ≈ US${costo:.4f}")
    for split in ("val", "test"):
        path = OUT / f"costo_{NAME}_{split}.json"
        d = json.loads(path.read_text()) if path.exists() else {"modelo": "Claude Sonnet 5.5 zero-shot", "split": split}
        d.update({"latencia_s_por_titulo": round(med, 3), "latencia_medida_en": f"{len(tiempos)} llamadas en tiempo real"})
        path.write_text(json.dumps(d, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--split", choices=["val", "test"], default="val")
    s.add_argument("--limit", type=int, default=None, help="usar solo los primeros N títulos (prueba rápida)")
    s.add_argument("--retry-failed", action="store_true", help="reenviar solo los títulos sin respuesta")
    s.add_argument("--force", action="store_true")
    c = sub.add_parser("collect")
    c.add_argument("--split", choices=["val", "test"], default="val")
    c.add_argument("--poll", type=int, default=30, help="segundos entre consultas del estado del batch")
    lat = sub.add_parser("latency")
    lat.add_argument("--n", type=int, default=20)
    args = ap.parse_args()
    {"submit": submit, "collect": collect, "latency": latency}[args.cmd](args)


if __name__ == "__main__":
    main()
