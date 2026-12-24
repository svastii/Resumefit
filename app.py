"""Streamlit web app for the Resume <-> Job Description matcher.

Run:  streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from matcher import flatten, match, read_file

SAMPLES = Path(__file__).parent / "sample_data"
JOBS = {
    "Business Development Associate": "jd_business_development.txt",
    "Data Analyst": "jd_data_analyst.txt",
    "ML Engineer": "jd_ml_engineer.txt",
}

st.set_page_config(page_title="Resume Job Matcher", page_icon="📄", layout="wide")
st.title("Resume ↔ Job Matcher")
st.caption("Scores how well a resume fits a job, shows matched and missing skills, "
           "and rewrites the profile summary for that job.")

left, right = st.columns(2)
with left:
    st.subheader("Resume")
    up = st.file_uploader("Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
    default_resume = read_file(up.name, up.getvalue()) if up else (SAMPLES / "resume_sample.txt").read_text()
    resume = st.text_area("Or paste text", default_resume, height=320)
with right:
    st.subheader("Job description")
    job = st.selectbox("Sample job", list(JOBS))
    jd = st.text_area("Paste any job description", (SAMPLES / JOBS[job]).read_text(), height=320)

use_semantic = st.toggle("Also use AI meaning-based similarity (needs sentence-transformers)", value=False)

# Streamlit re-runs this script whenever an input changes, so results stay live.
if len(resume.strip()) < 40 or len(jd.strip()) < 40:
    st.info("Paste a resume and a job description to see the match.")
    st.stop()

res = match(resume, jd, use_semantic=use_semantic)
st.divider()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Match score", f"{res.score}/100", res.verdict, delta_color="off")
c2.metric("Skill coverage", f"{res.skill_coverage:.0%}")
c3.metric("Text similarity", f"{res.similarity:.0%}", f"cosine {res.raw_cosine:.2f}", delta_color="off")
c4.metric("Resume quality", f"{res.quality:.0%}")
st.progress(res.score / 100)
st.write(f"**{res.verdict}.** {res.advice}")
if use_semantic and res.semantic is None:
    st.warning("sentence-transformers is not installed, so only keyword similarity was used.")

a, b = st.columns(2)
with a:
    st.subheader("✅ Skills you have")
    for group, items in res.matched.items():
        if items:
            st.markdown(f"**{group}:** " + ", ".join(items))
    if not flatten(res.matched):
        st.write("None of the job's listed skills were found yet.")
with b:
    st.subheader("❌ Missing skills")
    for group, items in res.missing.items():
        if items:
            st.markdown(f"**{group}:** " + ", ".join(items))
    if not flatten(res.missing):
        st.write("Nothing missing.")

if res.keywords:
    st.subheader("Job keywords not in your resume")
    st.caption("Use these exact words where they're true for you. Many companies filter resumes by keyword.")
    st.write(" · ".join(res.keywords))

st.subheader("Rewritten profile summary")
st.code(res.summary, language=None, wrap_lines=True)

st.subheader("Resume checks")
for ok, label, tip in res.checks:
    st.write(("✅ " if ok else "❌ ") + label + ("" if ok else f" — {tip}"))
