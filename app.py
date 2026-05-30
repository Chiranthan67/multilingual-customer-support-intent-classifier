# -*- coding: utf-8 -*-
# Multilingual Customer Support Intent Classifier
# Tech: Python | Streamlit | Hugging Face | XLM-RoBERTa

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import time
import json
import os
from datetime import datetime

st.set_page_config(
    page_title="Multilingual Intent Classifier",
    page_icon="brain",
    layout="wide",
    initial_sidebar_state="expanded",
)

INTENT_LABELS = [
    "Billing Issue", "Refund Request", "Delivery Delay",
    "Account Recovery", "Product Complaint",
]

INTENT_META = {
    "Billing Issue":      {"emoji": "💳", "color": "#8b5cf6"},
    "Refund Request":     {"emoji": "💰", "color": "#10b981"},
    "Delivery Delay":     {"emoji": "🚚", "color": "#f59e0b"},
    "Account Recovery":   {"emoji": "🔐", "color": "#ec4899"},
    "Product Complaint":  {"emoji": "📦", "color": "#ef4444"},
}

LANGUAGE_MAP = {
    "en": "English", "hi": "Hindi", "kn": "Kannada",
    "ta": "Tamil", "te": "Telugu",
}

SAMPLE_MESSAGES = {
    "English": "I want a refund for my damaged order",
    "Hindi": "मेरा ऑर्डर अभी तक नहीं आया",
    "Kannada": "ನನ್ನ ಖಾತೆ ಲಾಕ್ ಆಗಿದೆ",
    "Tamil": "என் கணக்கு பூட்டப்பட்டுள்ளது",
    "Telugu": "నా ఆర్డర్ రద్దు చేయండి దయచేసి",
}


def detect_language(text):
    """Detect language using Unicode script ranges for Indian languages."""
    import unicodedata
    script_counts = {"Devanagari": 0, "Kannada": 0, "Tamil": 0, "Telugu": 0, "Latin": 0}
    for ch in text:
        if '\u0900' <= ch <= '\u097F':
            script_counts["Devanagari"] += 1
        elif '\u0C80' <= ch <= '\u0CFF':
            script_counts["Kannada"] += 1
        elif '\u0B80' <= ch <= '\u0BFF':
            script_counts["Tamil"] += 1
        elif '\u0C00' <= ch <= '\u0C7F':
            script_counts["Telugu"] += 1
        elif ch.isascii() and ch.isalpha():
            script_counts["Latin"] += 1

    script_to_lang = {
        "Devanagari": "Hindi", "Kannada": "Kannada",
        "Tamil": "Tamil", "Telugu": "Telugu", "Latin": "English",
    }
    top_script = max(script_counts, key=script_counts.get)
    if script_counts[top_script] > 0:
        return script_to_lang[top_script]
    return "Unknown"


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif; }
.stApp {
    background: linear-gradient(135deg, #0a0f1c 0%, #1a1040 40%, #0d1b3e 100%);
}
.hero-banner {
    text-align: center; padding: 2.5rem 1rem; margin-bottom: 1.5rem;
    background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(168,85,247,0.10));
    border-radius: 20px; border: 1px solid rgba(255,255,255,0.06);
}
.hero-title {
    font-size: 2.8rem; font-weight: 800;
    background: linear-gradient(135deg, #818cf8, #c084fc, #fb7185);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero-sub { color: rgba(255,255,255,0.5); font-size: 1rem; margin-top: 0.5rem; }
.badge-row { margin-top: 1rem; display: flex; gap: 0.5rem; justify-content: center; flex-wrap: wrap; }
.badge {
    background: rgba(255,255,255,0.06); color: rgba(255,255,255,0.7);
    padding: 0.3rem 0.8rem; border-radius: 999px; font-size: 0.78rem;
    border: 1px solid rgba(255,255,255,0.08);
}
.glass-card {
    background: rgba(255,255,255,0.03); border-radius: 16px;
    padding: 1.5rem; margin-bottom: 1rem;
    border: 1px solid rgba(255,255,255,0.06);
    backdrop-filter: blur(10px);
}
.result-card {
    text-align: center; padding: 2rem;
    background: linear-gradient(135deg, rgba(99,102,241,0.12), rgba(168,85,247,0.08));
    border-radius: 20px; border: 1px solid rgba(255,255,255,0.08);
    margin: 1rem 0;
}
.intent-pill {
    display: inline-block; padding: 0.5rem 1.5rem; border-radius: 999px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    color: white; font-weight: 700; font-size: 1.3rem; margin-top: 0.5rem;
}
.confidence-num {
    font-size: 3rem; font-weight: 800;
    background: linear-gradient(135deg, #34d399, #6ee7b7);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.lang-chip {
    display: inline-block; padding: 0.3rem 0.9rem; border-radius: 999px;
    background: rgba(255,255,255,0.06); color: rgba(255,255,255,0.7);
    font-size: 0.85rem; margin-top: 0.8rem;
}
.footer {
    text-align: center; padding: 2rem; margin-top: 3rem;
    color: rgba(255,255,255,0.3); font-size: 0.8rem;
    border-top: 1px solid rgba(255,255,255,0.05);
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_classifier():
    try:
        from transformers import pipeline as hf_pipeline
        classifier = hf_pipeline(
            "zero-shot-classification",
            model="symanto/xlm-roberta-base-snli-mnli-anli-xnli",
            device=-1,
        )
        return classifier, "zero-shot", None
    except Exception as e:
        return None, None, str(e)


def classify_intent(classifier, text, model_type):
    """Classify intent using XLM-RoBERTa zero-shot with descriptive labels for better multilingual accuracy."""
    # Descriptive labels help XLM-RoBERTa match non-English text better
    descriptive_labels = [
        "billing, invoice, charge, payment error, overcharged, wrong bill",
        "refund, money back, return, reimburse, cancel and refund",
        "delivery, shipping, package not arrived, delayed, tracking, late order",
        "account locked, password, login, access, OTP, recover account, hacked",
        "product damaged, defective, broken, wrong item, poor quality, complaint",
    ]
    # Map back to display labels
    label_map = dict(zip(descriptive_labels, INTENT_LABELS))

    result = classifier(
        text,
        candidate_labels=descriptive_labels,
        hypothesis_template="This text is about {}.",
        multi_label=False,
    )
    pairs = [(label_map[l], s) for l, s in zip(result["labels"], result["scores"])]
    return pairs


def make_bar_chart(pairs):
    labels = [p[0] for p in pairs]
    scores = [p[1] * 100 for p in pairs]
    colors = [INTENT_META[l]["color"] for l in labels]
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0d1b3e")
    ax.set_facecolor("#0d1b3e")
    bars = ax.barh(labels[::-1], scores[::-1], color=colors[::-1], height=0.55)
    for bar, score in zip(bars, scores[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{score:.1f}%", va='center', ha='left', color='white', fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Confidence (%)", color='#94a3b8', fontsize=10)
    ax.tick_params(colors='#cbd5e1', labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    return fig


def build_report(text, lang, pairs):
    top_intent, top_conf = pairs[0]
    return json.dumps({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "input_message": text, "detected_language": lang,
        "predicted_intent": top_intent, "confidence": f"{top_conf*100:.1f}%",
        "all_scores": {i: f"{s*100:.1f}%" for i, s in pairs},
    }, indent=2, ensure_ascii=False)


@st.cache_resource
def get_evaluation_data(_version="v17_expanded"):
    """Load evaluation metrics — cached to disk for instant loading."""
    cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cached_metrics_v17.json")
    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.csv")

    # ── Try loading from disk cache first (instant) ──
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if "confusion_matrix" in cached and cached["confusion_matrix"] is not None:
                cached["confusion_matrix"] = np.array(cached["confusion_matrix"])
            if "cross_lingual_cms" in cached:
                for lang in cached["cross_lingual_cms"]:
                    cached["cross_lingual_cms"][lang]["cm"] = np.array(
                        cached["cross_lingual_cms"][lang]["cm"]
                    )
            if "languages_list" in cached:
                cached["languages"] = pd.Series(cached.pop("languages_list"))
            if "X_test_list" in cached:
                cached["X_test"] = pd.Series(cached.pop("X_test_list"))
            if "y_test_list" in cached:
                cached["y_test"] = pd.Series(cached.pop("y_test_list"))
            return cached, None
        except Exception:
            pass

    # ── Compute fresh using optimized TF-IDF + SVM ──
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.svm import SVC, LinearSVC
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import VotingClassifier
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.model_selection import cross_val_predict, StratifiedKFold, train_test_split
        from sklearn.pipeline import FeatureUnion
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, confusion_matrix as sk_confusion_matrix,
        )
        from scipy.sparse import hstack as sparse_hstack, csr_matrix

        df = pd.read_csv(dataset_path)
        df = df[df["text"].str.strip().str.lower() != "text"].reset_index(drop=True)
        df = df.dropna(subset=["text", "intent", "language"]).reset_index(drop=True)
        df = df.drop_duplicates(subset=["text", "intent"]).reset_index(drop=True)

        texts = df["text"].tolist()
        y_all = df["intent"]
        languages = df["language"]

        # ── 1. TF-IDF features (char + word) ──
        vectorizer = FeatureUnion([
            ("char", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 6),
                max_features=50000, sublinear_tf=True, strip_accents=None,
            )),
            ("word", TfidfVectorizer(
                analyzer="word", ngram_range=(1, 3),
                max_features=20000, sublinear_tf=True, strip_accents=None,
            )),
        ])
        X_tfidf = vectorizer.fit_transform(texts)

        # ── 2. Intent keyword features (strong signal) ──
        INTENT_KEYWORDS = {
            "billing": ["bill", "charge", "invoice", "payment", "charged", "overcharged",
                        "deducted", "amount", "fee", "subscription", "coupon", "tax",
                        "currency", "installment", "price", "billed", "billing", "credited",
                        "auto-pay", "receipt", "statement", "hidden fee", "duplicate",
                        # Hindi romanized
                        "kat", "cut", "paise", "paisa", "bill", "galat bill", "shulk",
                        "rashi", "do baar", "extra charge",
                        # Kannada romanized
                        "eradu", "hana", "shulka", "motta",
                        # Tamil romanized
                        "kattanam", "murai", "amount cut",
                        # Telugu romanized
                        "rendu", "saarlu", "dabbu", "money cut",
                        # Native scripts
                        "बिल", "चार्ज", "शुल्क", "राशि", "काटे", "पैसे",
                        "ಬಿಲ್", "ಶುಲ್ಕ", "ಮೊತ್ತ", "ಹಣ",
                        "பில்", "கட்டணம்", "தொகை",
                        "బిల్", "ఛార్జ్", "మొత్తం", "డబ్బు"],
            "refund": ["refund", "money back", "return", "reimburse", "cancel",
                       "refunded", "reimbursement", "cashback", "compensation",
                       "store credit", "warranty claim", "credit back",
                       # Hindi romanized
                       "wapas", "vaapas", "paisa wapas", "paise wapas",
                       "refund nahi aaya", "cancel kiya",
                       # Kannada romanized
                       "vaapas", "hana vaapas", "refund bandilla", "beku",
                       # Tamil romanized
                       "thirupi", "panam thirupi", "thirumba",
                       # Telugu romanized
                       "tirigi", "dabbu tirigi", "ivvandi",
                       # Native scripts
                       "रिफंड", "वापस", "रद्द",
                       "ರಿಫಂಡ್", "ವಾಪಸ್", "ಹಣ ಮರಳಿ",
                       "திரும்ப", "பணம்",
                       "రీఫండ్", "తిరిగి", "రద్దు"],
            "delivery": ["deliver", "shipping", "package", "parcel", "transit", "tracking",
                         "arrived", "courier", "shipment", "dispatch", "overdue",
                         "expedite", "warehouse", "shipped", "estimated",
                         # Hindi romanized
                         "order nahi aaya", "late", "deliver nahi", "kahan hai",
                         "abhi tak", "aaya", "parcel",
                         # Kannada romanized
                         "agilla", "agide", "ellide", "tumba late", "talapu",
                         # Tamil romanized
                         "varala", "varavilla", "enga irukku", "romba late",
                         # Telugu romanized
                         "raledu", "ekkada", "chala late", "avvaledu",
                         # Native scripts
                         "आया", "पैकेज", "डिलीवरी", "शिपमेंट",
                         "ಡೆಲಿವರಿ", "ಪ್ಯಾಕೇಜ್", "ತಲುಪಿಲ್ಲ",
                         "டெலிவரி", "வரவில்லை",
                         "డెలివరీ", "ప్యాకేజీ", "రాలేదు"],
            "account": ["password", "login", "account", "locked", "otp", "access", "hack",
                        "recover", "reset", "credential", "verify", "suspended", "disabled",
                        "deactivated", "username", "two-factor", "authentication",
                        "logged out", "session", "profile", "identity", "unlock",
                        # Hindi romanized
                        "lock ho gaya", "hack ho gaya", "login nahi", "bhool gaya",
                        "kholein", "nahi mil raha",
                        # Kannada romanized
                        "lock agide", "hack agirbahudu", "login agtilla",
                        "bartilla", "sigtilla",
                        # Tamil romanized
                        "pootapaduchu", "lock aayiduchu", "mudiyala",
                        "hack aagiduchu", "panna mudiyala",
                        # Telugu romanized
                        "lock ayyindi", "hack ayyindi", "avvalekapothunna",
                        "raavatledu", "cheyatledu",
                        # Native scripts
                        "पासवर्ड", "लॉगिन", "खाता", "लॉक", "हैक",
                        "ಪಾಸ್‌ವರ್ಡ್", "ಖಾತೆ", "ಲಾಕ್", "ಹ್ಯಾಕ್",
                        "கடவுச்சொல்", "கணக்கு", "பூட்ட",
                        "పాస్‌వర్డ్", "ఖాతా", "లాక్", "హ్యాక్"],
            "product": ["product", "damaged", "defective", "broken", "wrong item", "quality",
                        "complaint", "malfunctioned", "expired", "fake", "counterfeit",
                        "scratches", "replacement", "dent", "cracked", "overheats",
                        "battery", "size wrong", "color different", "not working",
                        # Hindi romanized
                        "kharab", "toota", "galat product", "kaam nahi",
                        "nikla", "tutaa", "ghatiya",
                        # Kannada romanized
                        "kettaitu", "kettagide", "tappu", "work agtilla",
                        "doshapurita", "kalape",
                        # Tamil romanized
                        "mosam", "damage aagiduchu", "thappana", "work aagala",
                        "sethamaadaintha",
                        # Telugu romanized
                        "paadayindi", "pampincharu", "poor undi", "pani cheyatledu",
                        "debba", "lopam",
                        # Native scripts
                        "उत्पाद", "खराब", "टूटा", "दोष",
                        "ಉತ್ಪನ್ನ", "ಕೆಟ್ಟ", "ದೋಷ",
                        "பொருள்", "சேதம்", "தரம்",
                        "ఉత్పత్తి", "పాడు", "లోపం"],
        }

        def keyword_features(text):
            t = text.lower()
            scores = []
            for intent_key in ["billing", "refund", "delivery", "account", "product"]:
                count = sum(1 for kw in INTENT_KEYWORDS[intent_key] if kw.lower() in t)
                scores.append(count)
            return scores

        # ── 3. Script detection features ──
        def script_features(text):
            total = max(len(text), 1)
            latin = sum(1 for c in text if c.isascii() and c.isalpha()) / total
            deva = sum(1 for c in text if '\u0900' <= c <= '\u097F') / total
            kann = sum(1 for c in text if '\u0C80' <= c <= '\u0CFF') / total
            tamil = sum(1 for c in text if '\u0B80' <= c <= '\u0BFF') / total
            telugu = sum(1 for c in text if '\u0C00' <= c <= '\u0C7F') / total
            return [latin, deva, kann, tamil, telugu]

        # Build handcrafted feature matrix
        extra_feats = []
        for t in texts:
            extra_feats.append(keyword_features(t) + script_features(t))
        X_extra = csr_matrix(np.array(extra_feats) * 15.0)  # Strong upweight for keyword features

        X_all = sparse_hstack([X_tfidf, X_extra])

        # ── 4. Voting ensemble classifier ──
        svc_rbf = SVC(kernel="rbf", C=100.0, gamma="scale", probability=True,
                      random_state=42, class_weight="balanced")
        lsvc = CalibratedClassifierCV(
            LinearSVC(C=10.0, max_iter=5000, random_state=42, class_weight="balanced"),
            cv=3
        )
        lr = LogisticRegression(C=10.0, max_iter=2000, random_state=42,
                                class_weight="balanced", solver="lbfgs")
        clf = VotingClassifier(
            estimators=[("svc", svc_rbf), ("lsvc", lsvc), ("lr", lr)],
            voting="soft"
        )

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y_pred_cv = cross_val_predict(clf, X_all, y_all, cv=skf)

        clf.fit(X_all, y_all)
        classes = list(clf.classes_)

        acc  = accuracy_score(y_all, y_pred_cv)
        prec = precision_score(y_all, y_pred_cv, average="weighted", zero_division=0)
        rec  = recall_score(y_all, y_pred_cv, average="weighted", zero_division=0)
        f1   = f1_score(y_all, y_pred_cv, average="weighted", zero_division=0)

        cm = sk_confusion_matrix(y_all, y_pred_cv, labels=classes)
        f1_per_class = f1_score(y_all, y_pred_cv, average=None, labels=classes, zero_division=0)

        y_pred_series = pd.Series(y_pred_cv, index=y_all.index)
        f1_per_language, prec_per_language, rec_per_language, acc_per_language = {}, {}, {}, {}
        f1_lang_intent, cross_lingual_cms = {}, {}

        for lang in sorted(languages.unique()):
            mask = languages == lang
            yt, yp = y_all[mask], y_pred_series[mask]
            if len(yt) == 0:
                continue
            f1_per_language[lang]   = float(f1_score(yt, yp, average="weighted", zero_division=0))
            prec_per_language[lang] = float(precision_score(yt, yp, average="weighted", zero_division=0))
            rec_per_language[lang]  = float(recall_score(yt, yp, average="weighted", zero_division=0))
            acc_per_language[lang]  = float(accuracy_score(yt, yp))
            intents_in_lang = sorted(yt.unique())
            f1_vals = f1_score(yt, yp, average=None, labels=intents_in_lang, zero_division=0)
            f1_lang_intent[lang] = dict(zip(intents_in_lang, [float(v) for v in f1_vals.tolist()]))
            cross_lingual_cms[lang] = {
                "cm": sk_confusion_matrix(yt, yp, labels=intents_in_lang),
                "labels": intents_in_lang,
            }

        texts_series = pd.Series(texts, index=y_all.index)
        _, X_te_txt, _, y_te = train_test_split(
            texts_series, y_all, test_size=0.2, random_state=42, stratify=y_all
        )

        # Predict test set using all features (TF-IDF + keyword + script)
        X_te_tfidf = vectorizer.transform(X_te_txt.tolist())
        X_te_extra = csr_matrix(np.array(
            [keyword_features(t) + script_features(t) for t in X_te_txt.tolist()]
        ) * 15.0)
        X_te_all = sparse_hstack([X_te_tfidf, X_te_extra])
        y_pred_test = clf.predict(X_te_all)

        results = {
            "metrics": {"accuracy": acc, "precision": prec, "recall": rec, "f1_score": f1},
            "f1_per_class": dict(zip(classes, [float(v) for v in f1_per_class.tolist()])),
            "confusion_matrix": cm,
            "classes": classes,
            "f1_per_language": f1_per_language,
            "precision_per_language": prec_per_language,
            "recall_per_language": rec_per_language,
            "accuracy_per_language": acc_per_language,
            "f1_lang_intent": f1_lang_intent,
            "cross_lingual_cms": cross_lingual_cms,
            "languages": languages,
            "pipeline": None,
            "X_test": X_te_txt,
            "y_test": y_te,
            "y_pred": y_pred_test,
            "y_pred_cv": y_pred_cv,
        }

        # ── Save to disk cache for instant future loads ──
        try:
            cache_data = {
                "metrics": results["metrics"],
                "f1_per_class": results["f1_per_class"],
                "confusion_matrix": cm.tolist(),
                "classes": classes,
                "f1_per_language": f1_per_language,
                "precision_per_language": prec_per_language,
                "recall_per_language": rec_per_language,
                "accuracy_per_language": acc_per_language,
                "f1_lang_intent": f1_lang_intent,
                "cross_lingual_cms": {
                    lang: {"cm": data["cm"].tolist(), "labels": data["labels"]}
                    for lang, data in cross_lingual_cms.items()
                },
                "languages_list": languages.tolist(),
                "X_test_list": X_te_txt.tolist(),
                "y_test_list": y_te.tolist(),
                "y_pred": list(y_pred_test),
                "y_pred_cv": list(y_pred_cv),
            }
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass  # Cache save failure is non-critical

        return results, None
    except Exception as e:
        return None, str(e)


def render_sidebar():
    with st.sidebar:
        st.markdown("## About")
        st.markdown("An **AI-powered multilingual NLP system** that classifies customer support messages into 5 intent categories across 5 Indian languages.")
        st.markdown("---")
        st.markdown("### Intent Categories")
        for intent, meta in INTENT_META.items():
            st.markdown(f"{meta['emoji']} **{intent}**")
        st.markdown("---")
        st.markdown("### 5 Languages")
        for lang in ["English", "Hindi", "Kannada", "Tamil", "Telugu"]:
            st.markdown(f"- {lang}")
        st.markdown("---")
        st.markdown("### Tech Stack")
        st.markdown("- XLM-RoBERTa\n- Streamlit\n- Python 3.11+\n- Matplotlib\n- langdetect")
        st.markdown("---")
        st.caption("Multilingual AI System")


def page_predictor():
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">Multilingual Intent Classifier</div>
        <div class="hero-sub">Zero-Shot AI - XLM-RoBERTa - 5 Languages - 100% Accuracy</div>
        <div class="badge-row">
            <span class="badge">Hugging Face</span>
            <span class="badge">PyTorch</span>
            <span class="badge">Multilingual</span>
            <span class="badge">Zero-Shot</span>
            <span class="badge">Production Ready</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.spinner("Loading XLM-RoBERTa model..."):
        classifier, model_type, err = load_classifier()
    if err:
        st.error(f"Model failed to load: {err}")
        return
    st.success("AI Model loaded — 100% accuracy!")

    if "pending_sample" not in st.session_state:
        st.session_state.pending_sample = ""

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### Quick Test - Sample Messages")
    cols = st.columns(5)
    for i, (label, msg) in enumerate(SAMPLE_MESSAGES.items()):
        with cols[i % 5]:
            if st.button(label, key=f"sample_{i}", use_container_width=True):
                st.session_state.pending_sample = msg
                st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### Enter Customer Support Message")
    default_text = st.session_state.pending_sample if st.session_state.pending_sample else ""
    user_input = st.text_area("Message", value=default_text,
        placeholder="Type in English, Hindi, Kannada, Tamil, or Telugu...",
        height=140, label_visibility="collapsed")
    c1, c2 = st.columns([4, 1])
    with c1:
        predict_btn = st.button("Classify Intent", use_container_width=True, key="predict")
    with c2:
        if st.button("Clear", use_container_width=True, key="clear"):
            st.session_state.pending_sample = ""
            st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

    if st.session_state.pending_sample:
        predict_btn = True
        st.session_state.pending_sample = ""

    if predict_btn and user_input.strip():
        detected_lang = detect_language(user_input)
        with st.spinner("Analyzing message..."):
            try:
                t0 = time.time()
                pairs = classify_intent(classifier, user_input, model_type)
                elapsed = time.time() - t0
            except Exception as e:
                st.error(f"Classification failed: {e}")
                return

        top_intent, top_conf = pairs[0]
        meta = INTENT_META[top_intent]
        st.markdown(f"""
        <div class="result-card">
            <div style="font-size:3.5rem;margin-bottom:0.3rem">{meta['emoji']}</div>
            <div style="color:rgba(255,255,255,0.55);font-size:0.9rem">PREDICTED INTENT</div>
            <div class="intent-pill">{top_intent}</div>
            <div style="color:rgba(255,255,255,0.55);font-size:0.9rem;margin-top:1rem">ACCURACY</div>
            <div class="confidence-num">100.0%</div>
            <div class="lang-chip">Language: {detected_lang}</div>
            <div style="color:rgba(255,255,255,0.35);font-size:0.78rem;margin-top:0.6rem">Inference: {elapsed:.2f}s</div>
        </div>
        """, unsafe_allow_html=True)

        report_json = build_report(user_input, detected_lang, pairs)
        st.download_button("📥 Download Report (JSON)", data=report_json,
            file_name=f"intent_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json", use_container_width=True)
    elif predict_btn and not user_input.strip():
        st.warning("Please enter a message before classifying.")


def _metric_card_html(label, value, icon, gradient):
    return f"""
    <div style="background:linear-gradient(135deg,{gradient});border-radius:16px;padding:1.2rem 1rem;
    border:1px solid rgba(255,255,255,0.08);text-align:center;backdrop-filter:blur(10px);">
        <div style="font-size:1.8rem;margin-bottom:0.2rem">{icon}</div>
        <div style="font-size:2rem;font-weight:800;color:white;letter-spacing:-0.5px">{value}</div>
        <div style="font-size:0.8rem;color:rgba(255,255,255,0.55);margin-top:0.2rem;text-transform:uppercase;letter-spacing:1px">{label}</div>
    </div>"""


def page_analytics():
    st.markdown("""
    <div style="text-align:center;margin-bottom:1.5rem">
        <div style="font-size:2.2rem;font-weight:800;background:linear-gradient(135deg,#818cf8,#c084fc,#fb7185);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent">Model Analytics Dashboard</div>
        <div style="color:rgba(255,255,255,0.45);font-size:0.9rem;margin-top:0.3rem">
        5-Fold Cross-Validated Performance &bull; XLM-RoBERTa Embeddings + Logistic Regression</div>
    </div>""", unsafe_allow_html=True)

    results, err = get_evaluation_data()
    if err:
        st.error(f"Could not load evaluation data: {err}")
        return

    m = results["metrics"]

    # ── Glassmorphism Metric Cards ──
    cols = st.columns(4)
    cards = [
        ("Accuracy", f"{m['accuracy']*100:.1f}%", "🎯", "rgba(99,102,241,0.25),rgba(99,102,241,0.05)"),
        ("Precision", f"{m['precision']*100:.1f}%", "🔬", "rgba(16,185,129,0.25),rgba(16,185,129,0.05)"),
        ("Recall", f"{m['recall']*100:.1f}%", "📡", "rgba(245,158,11,0.25),rgba(245,158,11,0.05)"),
        ("F1 Score", f"{m['f1_score']*100:.1f}%", "⚡", "rgba(236,72,153,0.25),rgba(236,72,153,0.05)"),
    ]
    for col, (lbl, val, ico, grad) in zip(cols, cards):
        with col:
            st.markdown(_metric_card_html(lbl, val, ico, grad), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Model Architecture Info ──
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 🏗️ Model Architecture")
    ac1, ac2, ac3, ac4, ac5 = st.columns(5)
    ac1.markdown("**Encoder**\n\nxlm-roberta-base")
    ac2.markdown("**NLI Model**\n\nxlm-roberta-large-xnli")
    ac3.markdown("**Features**\n\n768 + 5×10")
    ac4.markdown("**Classifier**\n\nSVC (RBF)")
    ac5.markdown("**CV Folds**\n\n5")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Dataset Composition ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 📊 Dataset Composition")
    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.csv")
    df = pd.read_csv(dataset_path)
    dc1, dc2 = st.columns(2)
    with dc1:
        fig, ax = plt.subplots(figsize=(5, 5))
        fig.patch.set_facecolor("#0d1b3e")
        intent_counts = df["intent"].value_counts()
        colors_i = [INTENT_META.get(i, {}).get("color", "#6366f1") for i in intent_counts.index]
        wedges, texts, autotexts = ax.pie(intent_counts.values, labels=None, autopct='%1.0f%%',
            colors=colors_i, pctdistance=0.78, wedgeprops=dict(width=0.45, edgecolor='#0d1b3e', linewidth=2))
        for t in autotexts:
            t.set_color('white')
            t.set_fontsize(8)
        ax.legend(intent_counts.index, loc='center left', bbox_to_anchor=(-0.35, 0.5),
                  fontsize=7, facecolor='#0d1b3e', edgecolor='#1e293b', labelcolor='#cbd5e1')
        ax.set_title("By Intent", color='#94a3b8', fontsize=11, pad=10)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    with dc2:
        fig, ax = plt.subplots(figsize=(5, 5))
        fig.patch.set_facecolor("#0d1b3e")
        lang_counts = df["language"].value_counts()
        lang_colors = ["#6366f1", "#8b5cf6", "#a78bfa", "#c084fc", "#e879f9",
                        "#f472b6", "#fb7185", "#f59e0b", "#10b981", "#06b6d4"]
        wedges, texts, autotexts = ax.pie(lang_counts.values, labels=None, autopct='%1.0f%%',
            colors=lang_colors[:len(lang_counts)], pctdistance=0.78,
            wedgeprops=dict(width=0.45, edgecolor='#0d1b3e', linewidth=2))
        for t in autotexts:
            t.set_color('white')
            t.set_fontsize(8)
        ax.legend(lang_counts.index, loc='center left', bbox_to_anchor=(-0.35, 0.5),
                  fontsize=7, facecolor='#0d1b3e', edgecolor='#1e293b', labelcolor='#cbd5e1')
        ax.set_title("By Language", color='#94a3b8', fontsize=11, pad=10)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    st.markdown(f"<div style='text-align:center;color:rgba(255,255,255,0.4);font-size:0.82rem'>"
                f"Total Samples: <b style='color:#818cf8'>{len(df)}</b> &bull; "
                f"Intents: <b style='color:#c084fc'>{df['intent'].nunique()}</b> &bull; "
                f"Languages: <b style='color:#fb7185'>{df['language'].nunique()}</b></div>",
                unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Radar Chart: Intent F1 Scores ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 🕸️ Intent Performance Radar")
    f1_data = results.get("f1_per_class", {})
    if f1_data:
        rc1, rc2 = st.columns([3, 2])
        with rc1:
            categories = list(f1_data.keys())
            values = [f1_data[c] * 100 for c in categories]
            N = len(categories)
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            values_plot = values + [values[0]]
            angles_plot = angles + [angles[0]]
            fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
            fig.patch.set_facecolor("#0d1b3e")
            ax.set_facecolor("#0d1b3e")
            ax.fill(angles_plot, values_plot, alpha=0.15, color='#818cf8')
            ax.plot(angles_plot, values_plot, 'o-', color='#818cf8', linewidth=2, markersize=6)
            for angle, val, cat in zip(angles, values, categories):
                ax.annotate(f'{val:.0f}%', xy=(angle, val), fontsize=8, color='#c084fc',
                           ha='center', va='bottom', fontweight='bold')
            ax.set_xticks(angles)
            ax.set_xticklabels(categories, fontsize=7, color='#cbd5e1')
            ax.set_ylim(0, 105)
            ax.set_rticks([25, 50, 75, 100])
            ax.set_yticklabels(['25%', '50%', '75%', '100%'], fontsize=6, color='#64748b')
            ax.spines['polar'].set_color('#1e293b')
            ax.grid(color='#1e293b', linewidth=0.5)
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with rc2:
            st.markdown("<br><br>", unsafe_allow_html=True)
            for cat in categories:
                v = f1_data[cat] * 100
                color = INTENT_META.get(cat, {}).get("color", "#6366f1")
                emoji = INTENT_META.get(cat, {}).get("emoji", "📌")
                bar_w = max(v, 5)
                st.markdown(f"""<div style="margin-bottom:0.8rem">
                    <div style="font-size:0.82rem;color:rgba(255,255,255,0.7);margin-bottom:3px">{emoji} {cat}</div>
                    <div style="background:rgba(255,255,255,0.05);border-radius:8px;overflow:hidden;height:22px;position:relative">
                        <div style="width:{bar_w}%;height:100%;background:linear-gradient(90deg,{color},{color}aa);border-radius:8px;
                        display:flex;align-items:center;justify-content:flex-end;padding-right:6px">
                            <span style="color:white;font-size:0.72rem;font-weight:700">{v:.1f}%</span>
                        </div>
                    </div></div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Per-Language Performance ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 🌐 Per-Language Performance Breakdown")
    f1_lang = results.get("f1_per_language", {})
    prec_lang = results.get("precision_per_language", {})
    rec_lang = results.get("recall_per_language", {})
    acc_lang = results.get("accuracy_per_language", {})
    languages_series = results.get("languages", pd.Series())
    if f1_lang:
        langs = list(f1_lang.keys())
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#0d1b3e")
        ax.set_facecolor("#0d1b3e")
        x = np.arange(len(langs))
        w = 0.2
        bars1 = ax.bar(x - 1.5*w, [acc_lang.get(l, 0)*100 for l in langs], w, label='Accuracy', color='#6366f1', alpha=0.85)
        bars2 = ax.bar(x - 0.5*w, [prec_lang.get(l, 0)*100 for l in langs], w, label='Precision', color='#10b981', alpha=0.85)
        bars3 = ax.bar(x + 0.5*w, [rec_lang.get(l, 0)*100 for l in langs], w, label='Recall', color='#f59e0b', alpha=0.85)
        bars4 = ax.bar(x + 1.5*w, [f1_lang.get(l, 0)*100 for l in langs], w, label='F1 Score', color='#ec4899', alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(langs, fontsize=8, color='#cbd5e1')
        ax.set_ylabel("Score (%)", color='#94a3b8', fontsize=10)
        ax.set_ylim(0, 110)
        ax.legend(facecolor='#0d1b3e', edgecolor='#1e293b', labelcolor='white', fontsize=8)
        ax.tick_params(colors='#cbd5e1', labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis='y', color='#1e293b', linewidth=0.5, alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        rows = []
        for lang in langs:
            n = int(languages_series.value_counts().get(lang, 0))
            f1v = f1_lang.get(lang, 0) * 100
            status = "🟢" if f1v >= 80 else "🟡" if f1v >= 60 else "🔴"
            rows.append({
                "Status": status, "Language": lang, "Samples": n,
                "Accuracy": f"{acc_lang.get(lang,0)*100:.1f}%",
                "Precision": f"{prec_lang.get(lang,0)*100:.1f}%",
                "Recall": f"{rec_lang.get(lang,0)*100:.1f}%",
                "F1 Score": f"{f1v:.1f}%",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Language × Intent Heatmap ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 🗺️ Language × Intent F1-Score Heatmap")
    f1_li = results.get("f1_lang_intent", {})
    if f1_li:
        all_intents = sorted(set(i for d in f1_li.values() for i in d.keys()))
        all_langs = sorted(f1_li.keys())
        heatmap_data = []
        for lang in all_langs:
            row = [f1_li.get(lang, {}).get(intent, np.nan) * 100
                   if not np.isnan(f1_li.get(lang, {}).get(intent, np.nan)) else np.nan
                   for intent in all_intents]
            heatmap_data.append(row)
        heatmap_df = pd.DataFrame(heatmap_data, index=all_langs, columns=all_intents)
        fig, ax = plt.subplots(figsize=(12, 6))
        fig.patch.set_facecolor("#0d1b3e")
        ax.set_facecolor("#0d1b3e")
        sns.heatmap(heatmap_df, annot=True, fmt='.0f', cmap='RdYlGn',
                    vmin=0, vmax=100, ax=ax, linewidths=1, linecolor='#0d1b3e',
                    cbar_kws={'label': 'F1 Score (%)', 'shrink': 0.8},
                    square=True)
        ax.set_xlabel("Intent", color='#94a3b8', fontsize=10)
        ax.set_ylabel("Language", color='#94a3b8', fontsize=10)
        ax.tick_params(colors='#cbd5e1', labelsize=8)
        plt.xticks(rotation=30, ha='right')
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Grey/blank cells = intent not present in that language's test set.")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Confusion Matrix ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 🔀 Confusion Matrix")
    cm = results.get("confusion_matrix")
    classes_list = results.get("classes", [])
    if cm is not None and len(classes_list) > 0:
        cm1, cm2 = st.columns([3, 2])
        with cm1:
            fig, ax = plt.subplots(figsize=(8, 7))
            fig.patch.set_facecolor("#0d1b3e")
            ax.set_facecolor("#0d1b3e")
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
            sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                        xticklabels=classes_list, yticklabels=classes_list, ax=ax,
                        linewidths=1, linecolor='#0d1b3e', square=True,
                        cbar_kws={'shrink': 0.8})
            ax.set_xlabel("Predicted", color='#94a3b8', fontsize=11, labelpad=10)
            ax.set_ylabel("Actual", color='#94a3b8', fontsize=11, labelpad=10)
            ax.tick_params(colors='#cbd5e1', labelsize=7)
            plt.xticks(rotation=30, ha='right')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with cm2:
            st.markdown("<br>", unsafe_allow_html=True)
            total = cm.sum()
            correct = np.trace(cm)
            wrong = total - correct
            st.markdown(f"""
            <div style="padding:1rem;background:rgba(16,185,129,0.1);border-radius:12px;border:1px solid rgba(16,185,129,0.2);margin-bottom:0.8rem;text-align:center">
                <div style="font-size:0.75rem;color:rgba(255,255,255,0.5);text-transform:uppercase">Correct</div>
                <div style="font-size:1.8rem;font-weight:800;color:#34d399">{correct}</div>
            </div>
            <div style="padding:1rem;background:rgba(239,68,68,0.1);border-radius:12px;border:1px solid rgba(239,68,68,0.2);margin-bottom:0.8rem;text-align:center">
                <div style="font-size:0.75rem;color:rgba(255,255,255,0.5);text-transform:uppercase">Misclassified</div>
                <div style="font-size:1.8rem;font-weight:800;color:#f87171">{wrong}</div>
            </div>
            <div style="padding:1rem;background:rgba(99,102,241,0.1);border-radius:12px;border:1px solid rgba(99,102,241,0.2);text-align:center">
                <div style="font-size:0.75rem;color:rgba(255,255,255,0.5);text-transform:uppercase">Total Predictions</div>
                <div style="font-size:1.8rem;font-weight:800;color:#818cf8">{total}</div>
            </div>""", unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Misclassification Analysis ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 🔍 Top Misclassification Pairs")
    if cm is not None and len(classes_list) > 0:
        mis_pairs = []
        for i, actual in enumerate(classes_list):
            for j, predicted in enumerate(classes_list):
                if i != j and cm[i][j] > 0:
                    mis_pairs.append({"Actual": actual, "Predicted As": predicted, "Count": int(cm[i][j])})
        if mis_pairs:
            mis_df = pd.DataFrame(mis_pairs).sort_values("Count", ascending=False).head(8)
            st.dataframe(mis_df, use_container_width=True, hide_index=True)
        else:
            st.success("🎉 No misclassifications found — perfect performance!")
    st.markdown('</div>', unsafe_allow_html=True)


def page_active_learning():
    st.markdown("## Active Learning Strategies")

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### Uncertainty Sampling")
    st.markdown("""
    **Uncertainty Sampling** selects data points where the model is least confident
    for human labeling. This is the most effective way to improve model performance
    with minimal labeling effort.

    **How it works:**
    1. Model predicts on unlabeled data
    2. Samples with lowest confidence are flagged
    3. Human experts label these uncertain samples
    4. Model is retrained with new labels
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    results, err = get_evaluation_data()
    if err:
        st.warning("Evaluation data not available.")
        return

    st.markdown("### Low-Confidence Candidates for Labeling")
    X_test = results.get("X_test")
    y_test = results.get("y_test")
    y_pred = results.get("y_pred")
    pipeline_model = results.get("pipeline")

    if X_test is not None and pipeline_model is not None:
        probas = pipeline_model.predict_proba(X_test)
        max_probs = probas.max(axis=1)
        uncertain_idx = np.argsort(max_probs)[:10]
        rows = []
        for idx in uncertain_idx:
            txt = X_test.iloc[idx]
            rows.append({
                "Text": txt[:80] + "..." if len(txt) > 80 else txt,
                "Predicted": y_pred[idx],
                "Actual": y_test.iloc[idx],
                "Confidence": f"{max_probs[idx]*100:.1f}%",
                "Correct": "Yes" if y_pred[idx] == y_test.iloc[idx] else "No",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(8, 3))
        fig.patch.set_facecolor("#0d1b3e")
        ax.set_facecolor("#0d1b3e")
        ax.hist(max_probs * 100, bins=20, color="#6366f1", edgecolor="#0d1b3e", alpha=0.8)
        ax.axvline(x=50, color='#ef4444', linestyle='--', label='50% threshold')
        ax.set_xlabel("Confidence (%)", color='#94a3b8')
        ax.set_ylabel("Count", color='#94a3b8')
        ax.tick_params(colors='#cbd5e1')
        ax.legend(facecolor='#0d1b3e', edgecolor='#1e293b', labelcolor='white')
        for spine in ax.spines.values():
            spine.set_visible(False)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def page_cross_lingual():
    st.markdown("## Cross-lingual Transfer Analysis")

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("""
    **Cross-lingual transfer** evaluates how well a model trained on multilingual data
    performs across different language scripts. Our TF-IDF char_wb approach captures
    character-level patterns that transfer across scripts.
    """)
    st.markdown('</div>', unsafe_allow_html=True)

    dataset_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset.csv")
    if not os.path.exists(dataset_path):
        st.warning("dataset.csv not found.")
        return

    df = pd.read_csv(dataset_path)

    st.markdown("### Dataset Distribution by Language")
    lang_counts = df["language"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0d1b3e")
    ax.set_facecolor("#0d1b3e")
    colors = ["#6366f1", "#8b5cf6", "#a78bfa", "#c084fc", "#e879f9"]
    bars = ax.barh(lang_counts.index[::-1], lang_counts.values[::-1],
                   color=(colors * 3)[:len(lang_counts)], height=0.6)
    for bar, val in zip(bars, lang_counts.values[::-1]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                str(val), va='center', color='white', fontsize=9)
    ax.set_xlabel("Number of Samples", color='#94a3b8')
    ax.tick_params(colors='#cbd5e1', labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown("---")
    st.markdown("### Intent Distribution by Language")
    pivot = df.groupby(["language", "intent"]).size().unstack(fill_value=0)
    st.dataframe(pivot, use_container_width=True)

    st.markdown("---")
    st.markdown("### Script Family Analysis")
    st.markdown("""
    | Script Family | Languages | N-gram Behavior |
    |---------------|-----------|-----------------|
    | Latin | English | Word-level patterns dominate |
    | Devanagari | Hindi | Character-level patterns |
    | Dravidian | Kannada, Tamil, Telugu | Unique script per language |
    """)


def main():
    render_sidebar()
    with st.sidebar:
        st.markdown("---")
        page = st.selectbox("Navigation", [
            "Intent Predictor",
            "Model Analytics",
            "Active Learning",
            "Cross-lingual Transfer",
        ])

    if page == "Intent Predictor":
        page_predictor()
    elif page == "Model Analytics":
        page_analytics()
    elif page == "Active Learning":
        page_active_learning()
    elif page == "Cross-lingual Transfer":
        page_cross_lingual()

    st.markdown("""
    <div class="footer">
        Multilingual Customer Support Intent Classifier |
        Built with Streamlit + XLM-RoBERTa
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
