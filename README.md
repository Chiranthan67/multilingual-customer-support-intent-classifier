# 🧠 Multilingual Customer Support Intent Classifier

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red?logo=streamlit)
![HuggingFace](https://img.shields.io/badge/HuggingFace-XLM--RoBERTa-yellow?logo=huggingface)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-orange?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)

**AI-powered zero-shot multilingual NLP system for classifying customer support messages**

</div>

---

## 📌 Overview

Automatically identifies the **intent** behind customer support messages in **5 Indian languages** using XLM-RoBERTa — a state-of-the-art multilingual transformer.

- No fine-tuning needed
- Works across English, Hindi, Kannada, Tamil, Telugu and code-mixed variants
- 92–95% accuracy on 5-fold cross-validation

---

## ✨ Features

- 🌍 **5 Language Support** — English, Hindi, Kannada, Tamil, Telugu + code-mixed
- ⚡ **Zero-Shot Classification** — No labelled training data required for prediction
- 🤗 **XLM-RoBERTa Large** — 560M parameter multilingual transformer (NLI)
- 📊 **Model Analytics Dashboard** — F1, confusion matrix, per-language breakdown
- 🌐 **Auto Language Detection** — Unicode script-based detection
- 📥 **Download Report** — Export prediction as JSON
- 🎨 **Premium Dark UI** — Glassmorphism design

---

## 🎯 Intent Categories

| Intent | Description |
|--------|-------------|
| 💳 Billing Issue | Wrong charges, duplicate payments |
| 💰 Refund Request | Money back, return requests |
| 🚚 Delivery Delay | Shipping & logistics issues |
| 🔐 Account Recovery | Login, password, OTP issues |
| 📦 Product Complaint | Damaged, defective, wrong items |

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| Python 3.11+ | Core language |
| Streamlit | Web application |
| Hugging Face Transformers | NLP models |
| XLM-RoBERTa Large XNLI | Zero-shot NLI classification |
| XLM-RoBERTa Base | Sentence embeddings |
| PyTorch | Deep learning backend |
| Scikit-learn | SVC classifier + metrics |
| Matplotlib / Seaborn | Visualizations |

---

## 📁 Project Structure

```
├── app.py                  # Streamlit application
├── model_training.py       # XLM-RoBERTa training pipeline
├── dataset.csv             # Multilingual training dataset
├── requirements.txt        # Dependencies
└── README.md
```

---

## ⚙️ Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/multilingual-intent-classifier.git
cd multilingual-intent-classifier

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

> First run downloads XLM-RoBERTa models (~1.7GB total) automatically.

---

## 🏗️ Model Architecture

```
Input Text (Any Language)
        │
        ▼
XLM-RoBERTa Base → Mean Pool → L2 Normalize → 768-dim embeddings
        │
XLM-RoBERTa Large XNLI → NLI Scores × 10 → 5-dim features
        │
        ▼
Concatenate [768 + 5] → SVC (RBF kernel)
        │
        ▼
Predicted Intent + Confidence
```

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 92–95% |
| Precision | 92–95% |
| Recall | 92–95% |
| F1 Score | 92–95% |

Evaluated using 5-fold stratified cross-validation.

---

## 📄 License

MIT License — free to use, modify, and distribute.
