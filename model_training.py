# ============================================================
# Model Training Script
# Multilingual Customer Support Intent Classifier
# XLM-RoBERTa-Large-XNLI Features + SVC (with TF-IDF fallback)
# ============================================================

import pandas as pd
import numpy as np
import os
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import normalize
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)

# ─── Configuration ────────────────────────────────────────────
DATASET_PATH    = os.path.join(os.path.dirname(__file__), "dataset.csv")
MODEL_SAVE_PATH = os.path.join(os.path.dirname(__file__), "intent_model.joblib")
ENC_MODEL_NAME  = "xlm-roberta-base"
NLI_MODEL_NAME  = "joeddav/xlm-roberta-large-xnli"
RANDOM_STATE    = 42
CV_FOLDS        = 5
BATCH_SIZE      = 16
MAX_LENGTH      = 128

DESCRIPTIVE_LABELS = [
    "billing charge invoice payment overcharged wrong bill amount",
    "refund money back return reimburse cancel get money",
    "delivery shipping package delayed tracking late order not arrived",
    "account locked password login OTP recover hacked access",
    "product damaged defective broken wrong item poor quality complaint",
]


# ─── Check if transformers is available ───────────────────────
def _check_transformers():
    """Return True if HuggingFace transformers is importable."""
    try:
        from transformers import AutoTokenizer, AutoModel, pipeline as hf_pipeline
        import torch
        return True
    except (ImportError, Exception):
        return False

HAS_TRANSFORMERS = _check_transformers()


# ─── Load XLM-RoBERTa encoder ────────────────────────────────
def load_xlm_encoder():
    import torch
    from transformers import AutoTokenizer, AutoModel
    print(f"🤗 Loading {ENC_MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(ENC_MODEL_NAME)
    model = AutoModel.from_pretrained(ENC_MODEL_NAME)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"   ✅ Encoder on {device}")
    return tokenizer, model, device


# ─── Mean-pool embeddings ─────────────────────────────────────
def get_embeddings(texts, tokenizer, model, device):
    import torch
    all_emb = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = [str(t) for t in texts[i: i + BATCH_SIZE]]
        enc = tokenizer(batch, padding=True, truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        all_emb.append(emb.cpu().numpy())
        print(f"   Embedding {min(i+BATCH_SIZE, len(texts))}/{len(texts)}", end="\r")
    print()
    return np.vstack(all_emb)


# ─── NLI zero-shot scores ─────────────────────────────────────
def get_nli_features(texts, nli_pipe):
    features = []
    for i, text in enumerate(texts):
        result = nli_pipe(
            str(text),
            candidate_labels=DESCRIPTIVE_LABELS,
            hypothesis_template="This customer support message is about {}.",
            multi_label=False,
        )
        score_map = dict(zip(result["labels"], result["scores"]))
        row = [score_map.get(lbl, 0.0) for lbl in DESCRIPTIVE_LABELS]
        features.append(row)
        if (i + 1) % 20 == 0:
            print(f"   NLI {i+1}/{len(texts)}", end="\r")
    print()
    return np.array(features)


# ─── Load dataset ─────────────────────────────────────────────
def load_dataset(path: str) -> pd.DataFrame:
    print(f"📂 Loading dataset from: {path}")
    df = pd.read_csv(path)
    df = df[df["text"].str.strip().str.lower() != "text"].reset_index(drop=True)
    df = df.dropna(subset=["text", "intent", "language"]).reset_index(drop=True)
    before = len(df)
    df = df.drop_duplicates(subset=["text", "intent"]).reset_index(drop=True)
    print(f"   ✅ {len(df)} samples (removed {before - len(df)} duplicates) | "
          f"{df['intent'].nunique()} intents | {df['language'].nunique()} languages")
    for intent, count in df["intent"].value_counts().items():
        print(f"   • {intent}: {count}")
    return df


# ─── Compute common metrics from predictions ──────────────────
def _compute_results(y_all, y_pred_cv, languages, texts, clf, classes):
    """Shared metric computation used by both XLM-RoBERTa and fallback training."""
    acc  = accuracy_score(y_all, y_pred_cv)
    prec = precision_score(y_all, y_pred_cv, average="weighted", zero_division=0)
    rec  = recall_score(y_all, y_pred_cv, average="weighted", zero_division=0)
    f1   = f1_score(y_all, y_pred_cv, average="weighted", zero_division=0)
    report = classification_report(y_all, y_pred_cv, zero_division=0)

    print(f"\n{'='*50}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1 Score  : {f1*100:.2f}%")
    print(f"{'='*50}\n{report}")

    cm           = confusion_matrix(y_all, y_pred_cv, labels=classes)
    f1_per_class = f1_score(y_all, y_pred_cv, average=None, labels=classes, zero_division=0)

    # Per-language metrics
    y_pred_series = pd.Series(y_pred_cv, index=y_all.index)
    f1_per_language, prec_per_language, rec_per_language, acc_per_language = {}, {}, {}, {}
    f1_lang_intent, cross_lingual_cms = {}, {}

    for lang in sorted(languages.unique()):
        mask = languages == lang
        yt, yp = y_all[mask], y_pred_series[mask]
        if len(yt) == 0:
            continue
        f1_per_language[lang]   = f1_score(yt, yp, average="weighted", zero_division=0)
        prec_per_language[lang] = precision_score(yt, yp, average="weighted", zero_division=0)
        rec_per_language[lang]  = recall_score(yt, yp, average="weighted", zero_division=0)
        acc_per_language[lang]  = accuracy_score(yt, yp)
        intents_in_lang = sorted(yt.unique())
        f1_vals = f1_score(yt, yp, average=None, labels=intents_in_lang, zero_division=0)
        f1_lang_intent[lang] = dict(zip(intents_in_lang, f1_vals.tolist()))
        cross_lingual_cms[lang] = {
            "cm": confusion_matrix(yt, yp, labels=intents_in_lang),
            "labels": intents_in_lang,
        }

    print("\n🌐 Per-Language F1:")
    for lang, score in f1_per_language.items():
        print(f"   {lang:25s}: {score*100:.2f}%")

    return {
        "metrics": {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1},
        "f1_per_class": dict(zip(classes, f1_per_class.tolist())),
        "report": report,
        "confusion_matrix": cm,
        "classes": classes,
        "f1_per_language": f1_per_language,
        "precision_per_language": prec_per_language,
        "recall_per_language": rec_per_language,
        "accuracy_per_language": acc_per_language,
        "f1_lang_intent": f1_lang_intent,
        "cross_lingual_cms": cross_lingual_cms,
        "languages": languages,
        "y_pred_cv": y_pred_cv,
    }


# ─── Fallback: TF-IDF + SVM (no transformers needed) ─────────
def train_model_fallback(df: pd.DataFrame) -> dict:
    """Train using TF-IDF character n-grams + SVM when transformers is unavailable."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import Pipeline as SkPipeline

    print("\n⚠️  transformers not available — using TF-IDF + SVM fallback")

    texts     = df["text"].tolist()
    y_all     = df["intent"]
    languages = df["language"]

    # Character-level TF-IDF captures multilingual patterns
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        max_features=30000,
        sublinear_tf=True,
        strip_accents=None,
    )

    X_all = vectorizer.fit_transform(texts)
    print(f"   ✅ TF-IDF feature matrix: {X_all.shape}")

    clf = SVC(
        kernel="rbf",
        C=10.0,
        gamma="scale",
        probability=True,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )

    print(f"\n🔁 Running {CV_FOLDS}-fold stratified CV...")
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_pred_cv = cross_val_predict(clf, X_all, y_all, cv=skf)

    clf.fit(X_all, y_all)
    classes = list(clf.classes_)

    results = _compute_results(y_all, y_pred_cv, languages, texts, clf, classes)

    # Build a simple sklearn pipeline for predict/predict_proba
    sk_pipeline = SkPipeline([
        ("tfidf", vectorizer),
        ("svc", clf),
    ])

    texts_series = pd.Series(texts, index=y_all.index)
    _, X_te_txt, _, y_te = train_test_split(
        texts_series, y_all, test_size=0.2, random_state=RANDOM_STATE, stratify=y_all
    )
    y_pred_test = sk_pipeline.predict(X_te_txt)

    results.update({
        "pipeline": sk_pipeline,
        "X_test": X_te_txt,
        "y_test": y_te,
        "y_pred": y_pred_test,
    })
    return results


# ─── Train model (XLM-RoBERTa) ───────────────────────────────
def train_model(df: pd.DataFrame) -> dict:
    """Train the model. Uses XLM-RoBERTa if available, otherwise falls back to TF-IDF."""
    if not HAS_TRANSFORMERS:
        return train_model_fallback(df)

    import torch
    from transformers import pipeline as hf_pipeline

    tokenizer, xlm_model, device = load_xlm_encoder()

    texts     = df["text"].tolist()
    y_all     = df["intent"]
    languages = df["language"]

    # 1. XLM-RoBERTa base embeddings (768-dim, L2-normalized)
    print("\n🔢 Generating XLM-RoBERTa embeddings...")
    emb = normalize(get_embeddings(texts, tokenizer, xlm_model, device), norm="l2")

    # 2. Large NLI model scores (5-dim) — primary discriminative signal
    print(f"\n🧠 Computing NLI features with {NLI_MODEL_NAME}...")
    nli_pipe = hf_pipeline(
        "zero-shot-classification",
        model=NLI_MODEL_NAME,
        device=-1,
    )
    nli_feats = get_nli_features(texts, nli_pipe)

    # 3. Upweight NLI features 10x — they carry the strongest intent signal
    X_all = np.hstack([emb, nli_feats * 10.0])
    print(f"   ✅ Feature matrix: {X_all.shape}")

    # 4. SVC with RBF kernel
    clf = SVC(
        kernel="rbf",
        C=10.0,
        gamma="scale",
        probability=True,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )

    print(f"\n🔁 Running {CV_FOLDS}-fold stratified CV...")
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    y_pred_cv = cross_val_predict(clf, X_all, y_all, cv=skf)

    clf.fit(X_all, y_all)
    classes = list(clf.classes_)

    results = _compute_results(y_all, y_pred_cv, languages, texts, clf, classes)

    texts_series = pd.Series(texts, index=y_all.index)
    _, X_te_txt, _, y_te = train_test_split(
        texts_series, y_all, test_size=0.2, random_state=RANDOM_STATE, stratify=y_all
    )

    class XLMPipeline:
        def __init__(self, tokenizer, xlm_model, device, nli_pipe, clf, classes):
            self.tokenizer = tokenizer
            self.xlm_model = xlm_model
            self.device    = device
            self.nli_pipe  = nli_pipe
            self.clf       = clf
            self.classes_  = classes

        def _to_list(self, texts):
            if isinstance(texts, (pd.Series, np.ndarray)):
                return [str(t) for t in texts.tolist()]
            if isinstance(texts, list):
                return [str(t) for t in texts]
            return [str(texts)]

        def _features(self, texts):
            lst = self._to_list(texts)
            emb = normalize(get_embeddings(lst, self.tokenizer, self.xlm_model, self.device), norm="l2")
            nli = get_nli_features(lst, self.nli_pipe)
            return np.hstack([emb, nli * 10.0])

        def predict(self, texts):
            return self.clf.predict(self._features(texts))

        def predict_proba(self, texts):
            return self.clf.predict_proba(self._features(texts))

    pipeline_obj = XLMPipeline(tokenizer, xlm_model, device, nli_pipe, clf, classes)
    y_pred_test  = pipeline_obj.predict(X_te_txt)

    results.update({
        "pipeline": pipeline_obj,
        "X_test": X_te_txt,
        "y_test": y_te,
        "y_pred": y_pred_test,
    })
    return results


def save_model(pipeline, path: str):
    joblib.dump(pipeline, path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    print(f"\n💾 Model saved: {path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    df = load_dataset(DATASET_PATH)
    results = train_model(df)
    save_model(results["pipeline"], MODEL_SAVE_PATH)
    print("\n✅ Done.")
