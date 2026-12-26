import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pdfplumber
from datetime import datetime

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Smart Career Advisor",
    page_icon="🎓",
    layout="wide"
)

# ==================================================
# LOGIN SYSTEM
# ==================================================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.title("🔐 Login")
    user = st.text_input("Student ID / Email")
    pwd = st.text_input("Password", type="password")

    if st.button("Login"):
        if user and pwd:
            st.session_state.logged_in = True
            st.session_state.user = user
            st.rerun()
        else:
            st.error("Enter valid credentials")
    st.stop()

# ==================================================
# DATABASE SETUP
# ==================================================
def init_db():
    conn = sqlite3.connect("career_advisor.db")
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS training_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user TEXT,
        tenth REAL,
        twelfth REAL,
        cgpa REAL,
        coding INTEGER,
        communication INTEGER,
        leadership INTEGER,
        interest TEXT,
        career TEXT
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user TEXT,
        career TEXT,
        confidence REAL,
        time TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()

# ==================================================
# DATA LOADING
# ==================================================
def load_training_data(user=None):
    conn = sqlite3.connect("career_advisor.db")
    if user:
        df = pd.read_sql(
            "SELECT * FROM training_data WHERE user=?",
            conn,
            params=(user,)
        )
    else:
        df = pd.read_sql("SELECT * FROM training_data", conn)
    conn.close()
    return df

# ==================================================
# MODEL TRAINING
# ==================================================
def train_model(df):
    X = df.drop(["id", "user", "career"], axis=1)
    y = df["career"]

    le_interest = LabelEncoder()
    X["interest"] = le_interest.fit_transform(X["interest"])

    le_career = LabelEncoder()
    y_enc = le_career.fit_transform(y)

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
    model.fit(X, y_enc)

    return model, le_interest, le_career, X.columns

# ==================================================
# RESUME NLP & MATCHING
# ==================================================
SKILLS = [
    "python", "java", "machine learning", "data science",
    "sql", "html", "css", "javascript",
    "communication", "leadership"
]

CAREER_SKILL_MAP = {
    "Software Engineer": ["python", "java", "html", "css", "javascript"],
    "Data Scientist": ["python", "machine learning", "data science", "sql"],
    "AI Engineer": ["python", "machine learning"],
    "Business Analyst": ["sql", "communication"],
    "HR Manager": ["communication", "leadership"],
    "Mechanical Engineer": ["cad", "manufacturing"],
    "MBA": ["management", "leadership", "communication"]
}

def extract_skills(pdf):
    text = ""
    with pdfplumber.open(pdf) as p:
        for page in p.pages:
            if page.extract_text():
                text += page.extract_text().lower()
    return [s for s in SKILLS if s in text]

def rank_resume(skills, career):
    required = CAREER_SKILL_MAP.get(career, [])
    if not required:
        return 0, []

    matched = set(skills).intersection(required)
    score = int((len(matched) / len(required)) * 100)
    return score, list(matched)

def match_resume_to_job(skills, job):
    required = CAREER_SKILL_MAP.get(job, [])
    matched = set(skills).intersection(required)
    missing = list(set(required) - matched)
    percent = int((len(matched) / len(required)) * 100) if required else 0
    return percent, missing

# ==================================================
# UI HEADER
# ==================================================
st.title("🎓 Smart Career Advisor")
st.caption("Personalized ML • Resume Intelligence • Online Learning")

# ==================================================
# LOAD DATA
# ==================================================
global_df = load_training_data()
user_df = load_training_data(st.session_state.user)

# ==================================================
# INPUT FORM
# ==================================================
with st.form("career_form"):
    st.subheader("📋 Student Profile")

    col1, col2 = st.columns(2)
    with col1:
        tenth = st.slider("10th Percentage", 40, 100, 75)
        twelfth = st.slider("12th Percentage", 40, 100, 70)
        cgpa = st.slider("UG CGPA", 5.0, 10.0, 7.5)

    with col2:
        coding = st.slider("Coding Skill (1–5)", 1, 5, 3)
        communication = st.slider("Communication Skill (1–5)", 1, 5, 3)
        leadership = st.slider("Leadership Skill (1–5)", 1, 5, 3)

    interest = st.selectbox(
        "Area of Interest",
        ["Software", "Data Science", "Management", "Core Engineering"]
    )

    career_label = st.selectbox(
        "Current / Desired Career",
        list(CAREER_SKILL_MAP.keys())
    )

    resume = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

    submit = st.form_submit_button("Submit & Predict")

# ==================================================
# PROCESS LOGIC
# ==================================================
if submit:
    if resume:
        skills = extract_skills(resume)
        st.write("📄 Extracted Skills:", skills)

    # Store training data
    conn = sqlite3.connect("career_advisor.db")
    c = conn.cursor()
    c.execute("""
        INSERT INTO training_data
        (user, tenth, twelfth, cgpa, coding, communication, leadership, interest, career)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        st.session_state.user,
        tenth, twelfth, cgpa,
        coding, communication, leadership,
        interest, career_label
    ))
    conn.commit()
    conn.close()

    st.success("Profile stored for learning ✔")

    # Model selection
    if len(user_df) >= 3:
        df_use = user_df
        st.info("Using personalized model")
    elif len(global_df) >= 5:
        df_use = global_df
        st.info("Using global model")
    else:
        st.warning("System is still learning. Please add more data.")
        st.stop()

    model, le_interest, le_career, features = train_model(df_use)

    input_df = pd.DataFrame([[
        tenth, twelfth, cgpa,
        coding, communication, leadership,
        le_interest.transform([interest])[0]
    ]], columns=features)

    probs = model.predict_proba(input_df)[0]
    idx = np.argsort(probs)[::-1]
    careers = le_career.inverse_transform(idx)
    scores = probs[idx]

    st.success(f"🎯 Recommended Career: {careers[0]}")
    st.metric("Confidence Score", f"{scores[0]:.2f}")

    st.session_state.last_career = careers[0]

    # Resume ranking
    if resume:
        score, matched = rank_resume(skills, careers[0])
        st.subheader("🏆 Resume Ranking")
        st.metric("Resume Match Score", f"{score}/100")
        st.write("Matched Skills:", matched)

# ==================================================
# MULTI-RESUME LEADERBOARD
# ==================================================
st.markdown("---")
st.subheader("🏅 Multi-Resume Comparison Leaderboard")

multi_resumes = st.file_uploader(
    "Upload multiple resumes (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

if multi_resumes and "last_career" in st.session_state:
    leaderboard = []
    for file in multi_resumes:
        sk = extract_skills(file)
        sc, _ = rank_resume(sk, st.session_state.last_career)
        leaderboard.append({
            "Resume": file.name,
            "Score": sc
        })

    st.dataframe(
        pd.DataFrame(leaderboard).sort_values("Score", ascending=False)
    )

# ==================================================
# RESUME vs JOB-ROLE MATCHING
# ==================================================
st.markdown("---")
st.subheader("🎯 Resume vs Job-Role Matching")

job = st.selectbox(
    "Select Job Role",
    list(CAREER_SKILL_MAP.keys())
)

job_resume = st.file_uploader(
    "Upload Resume for Job Matching",
    type=["pdf"],
    key="job_resume"
)

if job_resume:
    js = extract_skills(job_resume)
    match, missing = match_resume_to_job(js, job)

    st.metric("Job Match Percentage", f"{match}%")
    st.write("Missing Skills:", missing)

# ==================================================
# FOOTER
# ==================================================
st.markdown("---")
st.caption("Smart Career Advisor")
