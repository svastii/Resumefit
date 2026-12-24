# Resume ↔ Job Description Matcher

An NLP tool that scores how well a resume fits a job description. It shows which skills match, which are missing, which keywords recruiters will search for, and rewrites the profile summary for that job.

![App screenshot](screenshot.png)

## The business problem

- Recruiters spend only a few seconds on each resume, and many companies filter resumes automatically by keyword (Applicant Tracking Systems).
- Students apply to many jobs with one resume and don't know why they get rejected.
- Career and edtech platforms need a fast, explainable way to tell each learner what to fix before applying.

This tool gives a score, a reason and a fix in one place.

## What it does

| Output | Meaning |
|---|---|
| **Match score (0–100)** | Overall fit, with a verdict: Strong, Good, Partial or Weak |
| **Skills you have / missing** | 60+ skills in Technical, Business and Soft-skill groups, with alternate names (ML = machine learning, HubSpot = CRM) |
| **Missing keywords** | Frequent words in the job post that never appear in the resume |
| **Rewritten summary** | A profile summary tailored to the job title, using the candidate's real skills and achievements |
| **Resume checks** | Contact details, sections, numbers in achievements, action verbs, length |

## How it works

```
Resume + JD ──► 1. Clean text ──► 2. Find skills (dictionary + regex)
                                  3. Text similarity (TF-IDF + cosine)
                                  4. Resume quality checks
                                         │
              Score = 60% skill coverage + 25% similarity + 15% quality
                                         │
                     5. Advice: missing skills, keywords, summary, fixes
```

- **TF-IDF** turns each text into a list of word weights: words that are frequent in one text but rare overall count more.
- **Cosine similarity** measures the angle between the two word-weight vectors: 0 means no shared words, 1 means identical.
- **Optional AI mode:** with `sentence-transformers` installed, the app also compares *meaning* using the `all-MiniLM-L6-v2` model, so "promoted courses to students" counts as close to "sales".

The weights are simple and visible, so every score can be explained. That's why there's no black-box model.

## Live web version (free public link with GitHub Pages)

`docs/index.html` is a complete web version of the app (3-step flow, PDF/Word/LinkedIn-PDF upload, one-tap fixes, auto-tailoring to the job post, and Word/PDF/TXT download). It runs entirely in the browser, so no server is needed.

1. Push this project to a public GitHub repository.
2. On GitHub, open **Settings → Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, branch `main`, folder `/docs`, then **Save**.
4. After about a minute your app is live at `https://<your-username>.github.io/<repo-name>/`, a public link that works on any phone or laptop.

The AI rewrite buttons appear only when the page runs inside Claude. On GitHub Pages, everything else works.

## Run it (Python / Streamlit version)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Command line:

```bash
python matcher.py sample_data/resume_sample.txt sample_data/jd_business_development.txt
```

Tests:

```bash
pytest -q
```

## Project structure

```
resume-matcher/
├── docs/index.html   # Web version for GitHub Pages (no server needed)
├── app.py            # Streamlit web app (upload PDF/DOCX/TXT or paste)
├── matcher.py        # Core logic: skills, similarity, scoring, advice
├── skills.py         # Skill dictionary with alternate names
├── sample_data/      # Sample resume (fictional) and three sample job posts
├── tests/            # Unit tests
└── requirements.txt
```

## Next steps

- Rank many resumes against one job (a recruiter view)
- Use an LLM to rewrite individual bullet points
- Learn the score weights from real hiring outcomes
- Track a candidate's score across versions of their resume
