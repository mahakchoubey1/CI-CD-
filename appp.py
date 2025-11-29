import streamlit as st
import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from io import StringIO, BytesIO

# Try import transformers pipeline but handle gracefully if not installed
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

st.set_page_config(page_title="Universal Sentiment Analyzer", layout="wide")

# ----------------------
# Helper functions
# ----------------------
@st.cache_data
def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)  # remove urls
    text = re.sub(r"[^a-z0-9\s']", " ", text)  # keep alphanum and spaces and apostrophes
    text = re.sub(r"\s+", " ", text).strip()
    return text

def detect_text_columns(df: pd.DataFrame):
    # heuristics: string dtype and average length > 20 characters
    text_cols = []
    for col in df.columns:
        if df[col].dtype == object:
            sample = df[col].dropna().astype(str).head(200).tolist()
            if len(sample) == 0:
                continue
            avg_len = np.mean([len(s) for s in sample])
            if avg_len > 20:
                text_cols.append(col)
    return text_cols

@st.cache_resource
def load_transformer_model(model_name="distilbert-base-uncased-finetuned-sst-2-english"):
    if not TRANSFORMERS_AVAILABLE:
        raise RuntimeError("transformers library is not installed. Install it with pip install transformers")
    return pipeline("sentiment-analysis", model=model_name, return_all_scores=False)

def predict_with_transformer(model, texts):
    results = model(texts, truncation=True)
    # results is list of dicts: {'label': 'POSITIVE', 'score': 0.999}
    pred_labels = []
    pred_scores = []
    for r in results:
        label = r.get("label", "")
        score = r.get("score", 0.0)
        if label.upper().startswith("POS"):
            pred_labels.append("positive")
        elif label.upper().startswith("NEG"):
            pred_labels.append("negative")
        else:
            pred_labels.append(label.lower())
        pred_scores.append(float(score))
    return pred_labels, pred_scores

@st.cache_resource
def train_tfidf_logistic(texts, labels):
    vect = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
    X = vect.fit_transform(texts)
    model = LogisticRegression(max_iter=1000)
    model.fit(X, labels)
    return vect, model

def predict_with_tfidf(vect, model, texts):
    X = vect.transform(texts)
    probs = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    preds = model.predict(X)
    confs = []
    if probs is not None:
        confs = probs.max(axis=1).tolist()
    else:
        confs = [None] * len(preds)
    return preds.tolist(), confs

def to_csv_download(df):
    return df.to_csv(index=False).encode('utf-8')

# ----------------------
# UI: Sidebar options
# ----------------------
st.sidebar.title("Settings")
mode = st.sidebar.radio("Operation mode", ["Single / Batch text input", "Upload CSV (file)"])

model_choice = st.sidebar.radio("Model choice", [
    "Pretrained Transformer (best) — requires internet",
    "Train on uploaded labeled data (TF-IDF + LR)"
])

if model_choice.startswith("Pretrained"):
    st.sidebar.info("Transformer requires 'transformers' library and internet to download the model the first time.")

# ----------------------
# Main UI
# ----------------------
st.title("🌟 Universal Sentiment Analyzer")
st.markdown("""
Upload a CSV or paste text, then select a model.  
- If you upload labeled data (with a `label` column), you can train a TF-IDF + Logistic Regression classifier.
- Otherwise use the pretrained transformer for immediate inference.
""")

if mode == "Single / Batch text input":
    st.subheader("Enter text or multiple texts")
    text_input = st.text_area("Paste text(s) here — one document per line (or a single long text).", height=200)
    submit_btn = st.button("Analyze Text")
    if submit_btn:
        if not text_input.strip():
            st.error("Please enter some text.")
        else:
            texts = [t.strip() for t in text_input.splitlines() if t.strip()]
            cleaned = [clean_text(t) for t in texts]
            st.write("Detected", len(cleaned), "text(s).")
            if model_choice.startswith("Pretrained"):
                if not TRANSFORMERS_AVAILABLE:
                    st.error("Transformers not installed. Install with `pip install transformers`.")
                else:
                    with st.spinner("Loading transformer model and analyzing..."):
                        try:
                            transformer = load_transformer_model()
                            labels, scores = predict_with_transformer(transformer, texts)
                        except Exception as e:
                            st.exception(f"Transformer inference failed: {e}")
                            labels, scores = ["error"]*len(texts), [0]*len(texts)
            else:
                st.info("No uploaded labeled dataset provided in this mode. To train TF-IDF+LR, use 'Upload CSV' mode with a label column.")
                labels, scores = ["n/a"]*len(texts), [None]*len(texts)

            out_df = pd.DataFrame({"text": texts, "clean_text": cleaned, "prediction": labels, "confidence": scores})
            st.dataframe(out_df.head(200))
            st.markdown("### Summary")
            st.bar_chart(out_df['prediction'].value_counts())
            st.download_button("Download results CSV", to_csv_download(out_df), file_name="sentiment_results.csv", mime="text/csv")

else:
    st.subheader("Upload a CSV file")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], accept_multiple_files=False)
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            try:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding="latin-1")
            except Exception as e2:
                st.error(f"Could not read CSV: {e2}")
                st.stop()

        st.write("Preview:")
        st.dataframe(df.head(10))
        text_cols = detect_text_columns(df)
        if not text_cols:
            st.warning("No clear text columns detected. Pick a column manually or upload a different file.")
            text_col = st.selectbox("Choose text column", df.columns.tolist())
        else:
            text_col = st.selectbox("Detected text column", text_cols, index=0)

        has_label = False
        label_col = None
        if 'label' in df.columns:
            has_label = True
            label_col = 'label'
        else:
            # try detect common label column names
            for candidate in ['label', 'labels', 'sentiment', 'target']:
                if candidate in df.columns:
                    has_label = True
                    label_col = candidate
                    break

        if has_label:
            st.success(f"Detected label column: `{label_col}`")
            st.write("Unique labels:", df[label_col].dropna().unique().tolist())
        else:
            st.info("No label column detected. If you want to train a classifier, include a `label` column in your CSV.")

        # Cleaning step (on demand)
        st.markdown("### Text cleaning")
        if st.checkbox("Apply cleaning (lowercase, remove URLs/punctuation)"):
            df['_clean_text'] = df[text_col].astype(str).apply(clean_text)
            text_for_use = '_clean_text'
        else:
            df['_clean_text'] = df[text_col].astype(str)
            text_for_use = '_clean_text'

        # If user chose transformer
        if model_choice.startswith("Pretrained"):
            if not TRANSFORMERS_AVAILABLE:
                st.error("Install transformers (`pip install transformers`) to use pretrained transformer.")
            else:
                st.info("Using HuggingFace sentiment model. This requires internet to download the model the first time.")
                if st.button("Run transformer inference on dataset"):
                    with st.spinner("Running transformer inference (may take time)..."):
                        transformer = load_transformer_model()
                        texts = df[text_for_use].fillna("").astype(str).tolist()
                        labels, scores = predict_with_transformer(transformer, texts)
                        df['prediction'] = labels
                        df['confidence'] = scores
                        st.success("Inference complete.")
                        st.dataframe(df[[text_col, 'prediction', 'confidence']].head(200))
                        st.markdown("### Prediction distribution")
                        st.bar_chart(df['prediction'].value_counts())
                        st.download_button("Download predictions CSV", to_csv_download(df[[text_col, 'prediction', 'confidence']]), file_name="predictions.csv", mime="text/csv")

        else:
            # Train TF-IDF + Logistic Regression if labels present
            if has_label:
                st.markdown("### Train TF-IDF + Logistic Regression")
                test_size = st.slider("Test set proportion", min_value=0.05, max_value=0.5, value=0.2, step=0.05)
                if st.button("Train model"):
                    with st.spinner("Training TF-IDF + Logistic Regression..."):
                        texts = df[text_for_use].fillna("").astype(str).tolist()
                        labels_list = df[label_col].astype(str).tolist()
                        # Clean labels to simple strings
                        X_train, X_test, y_train, y_test = train_test_split(texts, labels_list, test_size=test_size, random_state=42, stratify=labels_list if len(set(labels_list))>1 else None)
                        vect, clf = train_tfidf_logistic(X_train, y_train)
                        # Evaluate
                        preds, confs = predict_with_tfidf(vect, clf, X_test)
                        st.subheader("Evaluation on test split")
                        st.text(classification_report(y_test, preds, zero_division=0))
                        cm = confusion_matrix(y_test, preds, labels=sorted(list(set(y_test))))
                        cm_df = pd.DataFrame(cm, index=sorted(list(set(y_test))), columns=sorted(list(set(y_test))))
                        st.write("Confusion Matrix")
                        st.dataframe(cm_df)
                        # Save model to memory (cache)
                        joblib.dump((vect, clf), "/tmp/tfidf_lr_model.joblib")
                        st.success("Model trained and cached locally at /tmp/tfidf_lr_model.joblib")
                        # Predict on full dataset
                        all_preds, all_confs = predict_with_tfidf(vect, clf, texts)
                        df['prediction'] = all_preds
                        df['confidence'] = all_confs
                        st.write("Sample predictions:")
                        st.dataframe(df[[text_col, 'prediction', 'confidence']].head(200))
                        st.download_button("Download predictions CSV", to_csv_download(df[[text_col, label_col, 'prediction', 'confidence']]), file_name="predictions_with_labels.csv", mime="text/csv")
            else:
                st.info("To train TF-IDF+LR you need a label column in your CSV. You can still use the transformer option for inference.")


