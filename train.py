"""
PASO 4 · Entrenar el baseline híbrido de Scene2Genre (TF-IDF de lemas + embeddings MiniLM → OneVsRest LogReg).

Es el train.py original, adaptado al proyecto de comparación de modelos:
  · usa el split deduplicado y estratificado de prepare_data.py (data/split.json), no un train_test_split aleatorio;
  · la entrada es la sinopsis limpia, la misma que reciben los modelos FLAN-T5;
  · los umbrales manuales («matching the notebook») están APAGADOS por defecto (MANUAL_OVERRIDES = False): así ningún umbral
    depende de haber mirado resultados anteriores. Ponga True para reproducir el train.py original;
  · además de los artefactos de models/ (que usa la app), guarda las predicciones en results/ y registra los runs en MLflow;
  · calcula también la referencia trivial (predecir siempre Drama y Comedy).

Uso:  uv run python train.py        (los lemas y embeddings se calculan una vez y quedan en data/)
"""
import json

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MaxAbsScaler, MultiLabelBinarizer, StandardScaler

from src.eval_utils import DATA, MAX_LABELS, MODELS, OUT, binarize, data_fingerprint, load_data, score_and_log
from src.preprocessing import load_spacy_model, preprocess_text

MANUAL_OVERRIDES = False


def get_lemmas(df, fp):
    """Lemas con spaCy (lento): se calculan una vez y se guardan en data/."""
    path = DATA / f"lemmas_{fp}.json"
    if path.exists():
        return json.loads(path.read_text())
    print("Preprocesando sinopsis con spaCy (varios minutos, solo la primera vez)...")
    nlp = load_spacy_model()
    lemmas = [preprocess_text(t, nlp) for t in df["plot"]]
    path.write_text(json.dumps(lemmas))
    return lemmas


def get_embeddings(df, fp):
    """Embeddings all-MiniLM-L6-v2: se calculan una vez y se guardan en data/."""
    path = DATA / f"emb_minilm_{fp}.npy"
    if path.exists():
        return np.load(path)
    print("Codificando embeddings con all-MiniLM-L6-v2...")
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("all-MiniLM-L6-v2").encode(df["plot"].tolist(), show_progress_bar=True)
    np.save(path, emb)
    return emb


def decode_row(probs, thr_vec, min_ratio=0.80, max_labels=MAX_LABELS):
    """Regla del train.py original: géneros sobre su umbral, siempre el más probable, y como máximo MAX_LABELS (el original usaba 3)."""
    active = np.where(probs >= thr_vec)[0].tolist()
    top1 = int(np.argmax(probs))
    top1_prob = probs[top1]
    if not active:
        return [top1]
    if top1 not in active:
        active = [top1] + active
    filtered = [i for i in active if i == top1 or probs[i] >= top1_prob * min_ratio]
    return sorted(filtered, key=lambda i: probs[i], reverse=True)[:max_labels]


def predict(proba, thr_vec):
    y = np.zeros(proba.shape, dtype=int)
    for r, p in enumerate(proba):
        y[r, decode_row(p, thr_vec)] = 1
    return y


def main():
    print("Cargando datos (data/clean.csv y data/split.json)...")
    df, split, genres = load_data()
    assert (df.index.values == np.arange(len(df))).all()        # id = posición: se indexan los arrays directamente
    mlb = MultiLabelBinarizer(classes=genres).fit(df["genres"])
    Y = binarize(df["genres"], genres)
    tr, va, te = split["train"], split["val"], split["test"]
    print(f"  Split: {len(tr)} train / {len(va)} val / {len(te)} test · {len(genres)} géneros")

    # ── Referencia trivial: siempre Drama y Comedy ──
    for name, ids in (("val", va), ("test", te)):
        y = np.zeros((len(ids), len(genres)), dtype=int)
        y[:, [genres.index("Drama"), genres.index("Comedy")]] = 1
        score_and_log("trivial", name, df.loc[ids], y, genres, {"modelo": "siempre Drama y Comedy"})

    # ── Características ──
    fp = data_fingerprint()
    lemmas, emb = get_lemmas(df, fp), get_embeddings(df, fp)
    print("Construyendo TF-IDF...")
    tfidf = TfidfVectorizer(max_features=30000, ngram_range=(1, 3), min_df=3, max_df=0.90, sublinear_tf=True)
    X_tfidf = {"train": tfidf.fit_transform([lemmas[i] for i in tr])}
    X_tfidf["val"], X_tfidf["test"] = (tfidf.transform([lemmas[i] for i in ids]) for ids in (va, te))

    print("Escalando y combinando características...")
    scaler_emb = StandardScaler(with_mean=False).fit(emb[tr])
    X = {k: hstack([scaler_emb.transform(emb[ids]), X_tfidf[k]]) for k, ids in (("train", tr), ("val", va), ("test", te))}
    scaler_final = MaxAbsScaler().fit(X["train"])
    X = {k: scaler_final.transform(v) for k, v in X.items()}

    # ── Clasificador ──
    print("Entrenando OneVsRest LogisticRegression...")
    clf = OneVsRestClassifier(LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0, solver="liblinear"))
    clf.fit(X["train"], Y[tr])

    # ── Umbral por género, ajustado SOLO en validación ──
    print("Ajustando umbrales en validación...")
    proba_val = clf.predict_proba(X["val"])
    thr = {}
    for i, g in enumerate(genres):
        best_thr, best_f1 = 0.5, 0.0
        for t in np.arange(0.10, 0.80, 0.05):
            f1 = f1_score(Y[va][:, i], (proba_val[:, i] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_thr = f1, t
        thr[g] = best_thr
    if MANUAL_OVERRIDES:                                         # los ajustes manuales del train.py original
        for g in ["Sci-Fi", "Short", "Horror", "Fantasy"]:
            thr[g] = max(thr[g], 0.50)
        thr["Drama"] = min(thr["Drama"], 0.30)
    thr_vec = np.array([thr[g] for g in genres])

    # ── Evaluación (el baseline no tiene más decisiones que tomar: se mide val y test en la misma corrida) ──
    params = {"modelo": "TF-IDF lemas + MiniLM + OvR LogReg", "C": 2.0, "ngram": "1-3", "manual_overrides": MANUAL_OVERRIDES}
    proba_test = clf.predict_proba(X["test"])
    np.save(OUT / "proba_baseline_val.npy", proba_val)          # probabilidades: permiten re-decodificar con otro límite de géneros
    np.save(OUT / "proba_baseline_test.npy", proba_test)         # (lo usa cap_sensitivity.py)
    score_and_log("baseline", "val", df.loc[va], predict(proba_val, thr_vec), genres, params)
    y_test = predict(proba_test, thr_vec)
    score_and_log("baseline", "test", df.loc[te], y_test, genres, params)
    print("\nMétricas por género en test:")
    print(classification_report(Y[te], y_test, target_names=genres, zero_division=0))

    # ── Artefactos para la app (pestaña «Predicción») ──
    print("Guardando artefactos en models/...")
    joblib.dump(clf, MODELS / "classifier.joblib")
    joblib.dump(tfidf, MODELS / "tfidf.joblib")
    joblib.dump(scaler_emb, MODELS / "scaler_emb.joblib")
    joblib.dump(scaler_final, MODELS / "scaler_final.joblib")
    joblib.dump(mlb, MODELS / "mlb.joblib")
    np.save(MODELS / "threshold_vec.npy", thr_vec)
    (OUT / "baseline_thresholds.json").write_text(json.dumps({g: float(t) for g, t in thr.items()}, indent=1))
    print("Listo. Siguiente paso: flan_zeroshot.py y flan_lora.py (o compare.py si ya los ejecutó).")


if __name__ == "__main__":
    main()
