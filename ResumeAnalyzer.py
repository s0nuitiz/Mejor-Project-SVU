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
from sklearn.metrics.pairwise import cosine_similarity

# ML MODELS
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Streamlit + File handling
import streamlit as st
import docx
import PyPDF2
import matplotlib.pyplot as plt
import seaborn as sns

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download once
nltk.download("punkt")
nltk.download("stopwords")

# =========================
# CONFIG
# =========================
st.set_page_config(page_title="Resume AI Analyzer", page_icon="📄", layout="wide")

# =========================
# CLEAN TEXT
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
# LOAD & PREPROCESS DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("Resume.csv")

    text_col = [c for c in df.columns if "resume" in c.lower() or "text" in c.lower()][0]
    label_col = [c for c in df.columns if "category" in c.lower() or "label" in c.lower()][0]

    df = df[[text_col, label_col]]
    df.columns = ["Resume", "Category"]

    # ✅ Missing values
    df[["Resume", "Category"]] = df[["Resume", "Category"]].ffill().bfill()

    df["Resume"] = df["Resume"].apply(cleanResume)

    # Numeric feature
    df["Resume_Length"] = df["Resume"].apply(lambda x: len(str(x)))

    return df

# =========================
# MODEL EVALUATION
# =========================
def evaluate_models(X_train, X_test, y_train, y_test):

    models = {
        "Logistic Regression": LogisticRegression(C=5, solver='lbfgs', max_iter=3000, class_weight='balanced'),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'),
        "SVM": OneVsRestClassifier(LinearSVC(C=2, class_weight='balanced', max_iter=5000))
    }

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average='macro', zero_division=0),
            "Recall": recall_score(y_test, y_pred, average='macro', zero_division=0),
            "F1 Score": f1_score(y_test, y_pred, average='macro', zero_division=0)
        })

    return pd.DataFrame(results), models

# =========================
# TRAIN MODEL (FIRST RUN)
# =========================
def train_model(df):
    le = LabelEncoder()
    df["Category"] = le.fit_transform(df["Category"])

    tfidf = TfidfVectorizer(stop_words='english', max_features=15000, ngram_range=(1,2), min_df=2)
    X = tfidf.fit_transform(df["Resume"])
    y = df["Category"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    results_df, models = evaluate_models(X_train, X_test, y_train, y_test)

    print("\nMODEL PERFORMANCE:\n", results_df)

    best_model_name = results_df.sort_values(by="F1 Score", ascending=False).iloc[0]["Model"]
    print(f"\nBest Model: {best_model_name}")

    best_model = models[best_model_name]
    best_model.fit(X_train, y_train)

    pickle.dump(best_model, open("clf.pkl", "wb"))
    pickle.dump(tfidf, open("tfidf.pkl", "wb"))
    pickle.dump(le, open("encoder.pkl", "wb"))

    return results_df

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_models():
    return (
        pickle.load(open("clf.pkl", "rb")),
        pickle.load(open("tfidf.pkl", "rb")),
        pickle.load(open("encoder.pkl", "rb"))
    )

# =========================
# FILE HANDLING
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

def handle_file(file):
    ext = file.name.split('.')[-1].lower()
    if ext == "pdf":
        return extract_text_from_pdf(file)
    elif ext == "docx":
        return extract_text_from_docx(file)
    elif ext == "txt":
        return extract_text_from_txt(file)
    else:
        raise ValueError("Unsupported file type")

# =========================
# PREDICTION
# =========================
def predict_category(text, model, tfidf, le):
    cleaned = cleanResume(text)
    vec = tfidf.transform([cleaned])
    pred = model.predict(vec)
    return le.inverse_transform(pred)[0]

# =========================
# MATCH SCORE
# =========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def remove_stopwords(text):
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(text)
    return " ".join([w for w in words if w not in stop_words])

def calculate_similarity(resume, job):
    r = remove_stopwords(clean_text(resume))
    j = remove_stopwords(clean_text(job))
    tfidf = TfidfVectorizer()
    mat = tfidf.fit_transform([r, j])
    return cosine_similarity(mat[0:1], mat[1:2])[0][0] * 100

# =========================
# Overall Summery
# =========================
def generate_explanation(resume, job, score, r_cat, j_cat):
    explanation = []

    r_words = set(remove_stopwords(clean_text(resume)).split())
    j_words = set(remove_stopwords(clean_text(job)).split())

    common = r_words.intersection(j_words)
    missing = j_words - r_words

    if score < 40:
        explanation.append(
            "Your resume and the job description do not align strongly at the moment. "
            "There is limited overlap between the skills and experience mentioned in your resume "
            "and what the job requires."
        )
    elif score < 70:
        explanation.append(
            "Your resume shows a moderate match with the job description. "
            "You have some relevant skills, but a few important areas required for this role "
            "are not clearly highlighted."
        )
    else:
        explanation.append(
            "Your resume aligns well with the job description. "
            "Most of the key skills and requirements for this role are reflected in your experience."
        )

    if r_cat == j_cat:
        explanation.append(
            "Both your resume and the job belong to the same domain, which is a positive sign."
        )
    else:
        explanation.append(
            f"Your resume is focused on '{r_cat}', while the job is more aligned with '{j_cat}'. "
            "This difference may reduce your overall match."
        )

    if len(missing) > 0:
        top_missing = list(missing)[:5]

        explanation.append(
            "The job emphasizes skills such as "
            + ", ".join(top_missing)
            + ", which are not clearly visible in your resume."
        )

        explanation.append(
            "Consider updating your resume by adding relevant projects, tools, or experiences "
            "that demonstrate these skills."
        )

    explanation.append(
        f"Overall, your resume matches approximately {round(score,2)}% of the job requirements."
    )

    return explanation

# =========================
# MAIN APP
# =========================
def main():
    st.title("📄 Resume AI Analyzer")

    df = load_data()

    with st.sidebar:
        st.header("📊 Data Visualization")

        option = st.sidebar.selectbox(
            "Select Visualization",
            ["None", "Outliers Boxplot", "Category Count", "Correlation Heatmap", "Model Comparison"]
        )

        if option == "Outliers Boxplot":
            fig, ax = plt.subplots()
            sns.boxplot(y=df["Resume_Length"], ax=ax)
            st.pyplot(fig)

        elif option == "Category Count":
            fig, ax = plt.subplots(figsize=(10,5))
            sns.countplot(x=df["Category"], order=df["Category"].value_counts().index, ax=ax)
            plt.xticks(rotation=90)
            st.pyplot(fig)

        elif option == "Correlation Heatmap":
            temp_df = df.copy()
            temp_df["Category"] = LabelEncoder().fit_transform(temp_df["Category"])
            numeric_df = temp_df.select_dtypes(include=["int64", "float64"])
            fig, ax = plt.subplots()
            sns.heatmap(numeric_df.corr(), annot=True, ax=ax)
            st.pyplot(fig)

        elif option == "Model Comparison":
            st.subheader("🤖 Model Performance Comparison")

            temp_df = df.copy()
            le_temp = LabelEncoder()
            temp_df["Category"] = le_temp.fit_transform(temp_df["Category"])

            tfidf_temp = TfidfVectorizer(stop_words='english', max_features=5000)
            X = tfidf_temp.fit_transform(temp_df["Resume"])
            y = temp_df["Category"]

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

            results_df, _ = evaluate_models(X_train, X_test, y_train, y_test)

            st.dataframe(results_df)

            fig, ax = plt.subplots()
            results_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1 Score"]].plot(kind="bar", ax=ax)
            st.pyplot(fig)

    if not os.path.exists("clf.pkl"):
        with st.spinner("Training models..."):
            results_df = train_model(df)
            st.subheader("📊 Model Comparison")
            st.dataframe(results_df)

    model, tfidf, le = load_models()

    uploaded_file = st.file_uploader("Upload Resume", type=["pdf","docx","txt"])
    job_desc = st.text_area("Paste Job Description")

    if st.button("Analyze Match"):
        if not uploaded_file or not job_desc:
            st.warning("Please upload resume and paste job description")
            return

        with st.spinner("Analyzing..."):

            resume_text = handle_file(uploaded_file)

            r_cat = predict_category(resume_text, model, tfidf, le)
            j_cat = predict_category(job_desc, model, tfidf, le)

            base_score = calculate_similarity(resume_text, job_desc)

            if r_cat == j_cat:
                final_score = min(base_score + 30, 100)
            else:
                final_score = base_score

            col1, col2 = st.columns(2)
            col1.metric("📄 Resume Category", r_cat)
            col2.metric("💼 Job Category", j_cat)

            col3, col4, col5 = st.columns([1, 2, 1])
            col4.metric("🎯 Match Score", f"{final_score:.2f}%")

            fig, ax = plt.subplots(figsize=(6,1))
            ax.barh([0],[final_score])
            ax.set_xlim(0,100)
            ax.set_yticks([])
            st.pyplot(fig)

            st.subheader("Overall Summery :")
            explanations = generate_explanation(resume_text, job_desc, final_score, r_cat, j_cat)

            for e in explanations:
                st.write(e)

if __name__ == "__main__":
    main()