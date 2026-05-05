import numpy as np
import pandas as pd
import re
import pickle
import os

# ML
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC

# Streamlit + File handling
import streamlit as st
import docx
import PyPDF2

# =========================
# CLEAN TEXT FUNCTION
# =========================
def cleanResume(txt):
    txt = re.sub(r'http\S+\s', ' ', str(txt))
    txt = re.sub(r'RT|cc', ' ', txt)
    txt = re.sub(r'#\S+\s', ' ', txt)
    txt = re.sub(r'@\S+', ' ', txt)
    txt = re.sub(r'[^\w\s]', ' ', txt)
    txt = re.sub(r'[^\x00-\x7f]', ' ', txt)
    txt = re.sub(r'\s+', ' ', txt)
    return txt


# =========================
# TRAIN MODEL (RUN ONLY IF NEEDED)
# =========================
def train_model():
    print("Training model... (only first time)")

    df = pd.read_csv("Resume.csv")

    # Auto-detect columns
    text_col = [c for c in df.columns if "resume" in c.lower() or "text" in c.lower()][0]
    label_col = [c for c in df.columns if "category" in c.lower() or "label" in c.lower()][0]

    df = df[[text_col, label_col]]
    df.columns = ["Resume", "Category"]

    df['Resume'] = df['Resume'].apply(cleanResume)

    # Encode
    le = LabelEncoder()
    df['Category'] = le.fit_transform(df['Category'])

    # Vectorize
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    X = tfidf.fit_transform(df['Resume'])
    y = df['Category']

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Train SVM (faster version)
    model = OneVsRestClassifier(SVC(kernel='linear'))
    model.fit(X_train, y_train)

    # Save
    pickle.dump(model, open("clf.pkl", "wb"))
    pickle.dump(tfidf, open("tfidf.pkl", "wb"))
    pickle.dump(le, open("encoder.pkl", "wb"))

    print("✅ Model trained and saved!")


# =========================
# LOAD MODELS (CACHED)
# =========================
@st.cache_resource
def load_models():
    model = pickle.load(open("clf.pkl", "rb"))
    tfidf = pickle.load(open("tfidf.pkl", "rb"))
    le = pickle.load(open("encoder.pkl", "rb"))
    return model, tfidf, le


# =========================
# FILE EXTRACTION
# =========================
def extract_text_from_pdf(file):
    reader = PyPDF2.PdfReader(file)
    return " ".join([page.extract_text() or "" for page in reader.pages])


def extract_text_from_docx(file):
    doc = docx.Document(file)
    return "\n".join([p.text for p in doc.paragraphs])


def extract_text_from_txt(file):
    try:
        return file.read().decode("utf-8")
    except:
        return file.read().decode("latin-1")


def handle_file(uploaded_file):
    ext = uploaded_file.name.split('.')[-1].lower()

    if ext == "pdf":
        return extract_text_from_pdf(uploaded_file)
    elif ext == "docx":
        return extract_text_from_docx(uploaded_file)
    elif ext == "txt":
        return extract_text_from_txt(uploaded_file)
    else:
        raise ValueError("Unsupported file type")


# =========================
# PREDICTION
# =========================
def predict_resume(text, model, tfidf, le):
    cleaned = cleanResume(text)
    vector = tfidf.transform([cleaned])
    pred = model.predict(vector)
    return le.inverse_transform(pred)[0]


# =========================
# STREAMLIT UI
# =========================
def main():
    st.set_page_config(page_title="Resume Classifier", page_icon="📄")

    st.title("📄 Resume Category Prediction")
    st.write("Upload your resume (PDF, DOCX, TXT)")

    # Train if model not found
    if not os.path.exists("clf.pkl"):
        train_model()

    # Load models
    model, tfidf, le = load_models()

    uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx", "txt"])

    if uploaded_file:
        try:
            text = handle_file(uploaded_file)
            st.success("✅ Resume processed!")

            if st.checkbox("Show extracted text"):
                st.text_area("Resume Content", text, height=250)

            category = predict_resume(text, model, tfidf, le)

            st.subheader("🎯 Predicted Category")
            st.success(category)

        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()