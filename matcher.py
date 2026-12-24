"""Resume <-> Job Description matcher.

Pipeline:
    1. Read      - clean both texts
    2. Find      - detect skills from a dictionary (skills.py)
    3. Compare   - cosine similarity of TF-IDF vectors (optionally, sentence embeddings)
    4. Score     - 60% skill coverage + 25% text similarity + 15% resume quality
    5. Advise    - missing skills, missing keywords, rewritten summary, resume checks
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from skills import SKILLS

WEIGHTS = {"skills": 0.60, "similarity": 0.25, "quality": 0.15}
SIMILARITY_CAP = 0.45  # a cosine of 0.45+ between a resume and a JD is already a very close match

EXTRA_STOP = set(
    "job role candidate candidates looking strong good ability work working experience years year plus "
    "preferred required requirements responsibilities skills skill knowledge title join help choose right "
    "team comfortable environment including include basic excellent like based new".split()
)
STOP = ENGLISH_STOP_WORDS | EXTRA_STOP

ACTION_VERBS = r"\b(built|led|managed|created|converted|increased|reduced|designed|developed|launched|achieved|" \
               r"analysed|analyzed|presented|organised|organized|improved|delivered)\b"


# ---------- 1. Read ----------
def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    words = re.sub(r"[^a-z0-9+#\s-]", " ", text.lower()).split()
    return [w for w in words if len(w) > 1 and w not in STOP and not w.isdigit()]


# ---------- 2. Find skills ----------
def _pattern(aliases: list[str]) -> re.Pattern:
    alts = "|".join(re.escape(a).replace(r"\ ", r"\s+") for a in aliases)
    return re.compile(rf"(?<![a-z0-9+#])({alts})(?![a-z0-9+#])", re.IGNORECASE)


# The skill's own name always counts as an alias ("Target Achievement" finds "Target Achievement").
PATTERNS = {group: {skill: _pattern(al + [skill.lower()]) for skill, al in items.items()} for group, items in SKILLS.items()}


def find_skills(text: str) -> dict[str, list[str]]:
    # "Electronics and Communication Engineering" is a degree, not the Communication skill
    text = re.sub(r"communication\s+engineering", "comm-engineering", text, flags=re.I)
    return {g: [s for s, p in items.items() if p.search(text)] for g, items in PATTERNS.items()}


def flatten(groups: dict[str, list[str]]) -> list[str]:
    return [s for lst in groups.values() for s in lst]


# ---------- 3. Compare ----------
def tfidf_similarity(resume: str, jd: str) -> float:
    vec = TfidfVectorizer(stop_words=list(STOP), ngram_range=(1, 2))
    m = vec.fit_transform([resume, jd])
    return float(cosine_similarity(m[0], m[1])[0, 0])


def semantic_similarity(resume: str, jd: str) -> float | None:
    """Meaning-based similarity with a small transformer model, if installed.

    Understands that 'promoted courses to students' is close to 'sales', which
    keyword matching misses. Returns None when sentence-transformers isn't available.
    """
    try:
        from sentence_transformers import SentenceTransformer, util
    except ImportError:
        return None
    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode([resume, jd], convert_to_tensor=True)
    return float(util.cos_sim(emb[0], emb[1]))


# ---------- 4. Resume quality ----------
def quality_checks(resume: str) -> list[tuple[bool, str, str]]:
    lines = resume.splitlines()
    quant = sum(
        1 for l in lines
        if re.search(r"\d", l) and re.search(r"(%|\+|\d{2,}|x\b)", l, re.I)
        and not re.search(r"@|\+91|\b20\d\d\b.*-.*20\d\d", l)
    )
    words = len(resume.split())
    verbs = len(re.findall(ACTION_VERBS, resume, re.I))
    has_contact = bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", resume)) and bool(re.search(r"\d{5}", resume.replace(" ", "")))
    return [
        (has_contact, "Contact details (email and phone)", "Add your email and phone number at the top."),
        (bool(re.search(r"education", resume, re.I)), "Education section", "Add an Education section."),
        (bool(re.search(r"experience|internship", resume, re.I)), "Experience or internship section",
         "Add internships, campus roles or freelance work."),
        (bool(re.search(r"project", resume, re.I)), "Projects section", "Add 2-3 projects with results."),
        (quant >= 2, f"Numbers in achievements ({quant} found)", 'Add numbers: "converted 40 leads", "94% accuracy".'),
        (verbs >= 4, f"Action verbs ({verbs} found)", "Start bullets with built, led, converted, increased."),
        (150 <= words <= 800, f"Length: {words} words", "Aim for 250-600 words (one page)."),
    ]


# ---------- 5. Advise ----------
def job_title(jd: str) -> str:
    m = re.search(r"job title\s*[:\-]\s*(.+)", jd, re.I)
    if m:
        return re.sub(r"\s*\(.*\)$", "", m.group(1).strip())
    first = jd.strip().splitlines()[0] if jd.strip() else ""
    return first.strip() if 0 < len(first) < 60 else "this role"


def degree(resume: str) -> str:
    m = re.search(r"\b(B\.?\s?Tech|M\.?\s?Tech|B\.?E\.?|MBA|BBA|BCA|MCA|B\.?Sc|M\.?Sc|B\.?Com)\b", resume, re.I)
    return m.group(0).replace(" ", "") if m else "Graduate"


def _join(items: list[str]) -> str:
    return items[0] if len(items) < 2 else ", ".join(items[:-1]) + " and " + items[-1]


def rewrite_summary(resume: str, jd: str, matched: dict, missing: list[str]) -> str:
    lead = (matched["Business"] + matched["Technical"])[:3]
    soft = matched["Soft skills"][:2]
    proof = re.search(r"(converted|increased|led|built|achieved)[^.\n]{0,70}\d[^.\n]{0,40}", resume, re.I)
    s = f"{degree(resume)} candidate targeting the {job_title(jd)} role"
    s += f", with hands-on experience in {_join(lead)}." if lead else "."
    if proof:
        p = proof.group(0).strip()
        s += f" Track record: {p[0].lower() + p[1:]}."
    if soft:
        s += f" Known for strong {_join(soft).lower()} skills."
    if missing:
        s += f" Currently building skills in {_join(missing[:2])}."
    return s


def missing_keywords(resume: str, jd: str, skills_needed: list[str], n: int = 10) -> list[str]:
    have = set(tokens(resume))
    alias_words = {w for s in skills_needed for g in SKILLS.values() if s in g for a in g[s] for w in a.split()}
    title_words = set(job_title(jd).lower().split())
    counts = Counter(t for t in tokens(jd) if len(t) > 3 and t not in have and t not in alias_words and t not in title_words)
    return [w for w, _ in counts.most_common(n)]


@dataclass
class MatchResult:
    score: int
    verdict: str
    advice: str
    skill_coverage: float
    similarity: float
    raw_cosine: float
    semantic: float | None
    quality: float
    matched: dict = field(default_factory=dict)
    missing: dict = field(default_factory=dict)
    keywords: list = field(default_factory=list)
    summary: str = ""
    checks: list = field(default_factory=list)


def match(resume: str, jd: str, use_semantic: bool = False) -> MatchResult:
    r_sk, j_sk = find_skills(resume), find_skills(jd)
    matched = {g: [s for s in j_sk[g] if s in r_sk[g]] for g in j_sk}
    missing = {g: [s for s in j_sk[g] if s not in r_sk[g]] for g in j_sk}
    needed = flatten(j_sk)
    coverage = len(flatten(matched)) / len(needed) if needed else 0.0

    cos = tfidf_similarity(resume, jd)
    sem = semantic_similarity(resume, jd) if use_semantic else None
    sim = min(1.0, cos / SIMILARITY_CAP)
    if sem is not None:  # blend keyword and meaning similarity
        sim = 0.5 * sim + 0.5 * max(0.0, min(1.0, (sem - 0.2) / 0.5))

    checks = quality_checks(resume)
    quality = sum(c[0] for c in checks) / len(checks)

    score = round(100 * (WEIGHTS["skills"] * coverage + WEIGHTS["similarity"] * sim + WEIGHTS["quality"] * quality))
    if score >= 75:
        verdict, advice = "Strong match", "Apply now. Tailor the summary below."
    elif score >= 55:
        verdict, advice = "Good match", "Fill 2-3 of the missing skills, then apply."
    elif score >= 35:
        verdict, advice = "Partial match", "Rework the resume for this job before applying."
    else:
        verdict, advice = "Weak match", "Look for a closer role, or build the missing skills first."

    return MatchResult(
        score=score, verdict=verdict, advice=advice, skill_coverage=coverage, similarity=sim,
        raw_cosine=cos, semantic=sem, quality=quality, matched=matched, missing=missing,
        keywords=missing_keywords(resume, jd, needed),
        summary=rewrite_summary(resume, jd, matched, flatten(missing)), checks=checks,
    )


# ---------- File reading ----------
def read_file(name: str, data: bytes) -> str:
    """Extract text from an uploaded .pdf, .docx or .txt file."""
    name = name.lower()
    if name.endswith(".pdf"):
        import io
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages)
    if name.endswith(".docx"):
        import io
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        sys.exit("Usage: python matcher.py <resume.txt|pdf|docx> <job_description.txt>")
    paths = sys.argv[1:]
    texts = [read_file(p, open(p, "rb").read()) for p in paths]
    res = match(*texts)
    print(f"\nMatch score: {res.score}/100  ({res.verdict})  {res.advice}")
    print(f"Skill coverage {res.skill_coverage:.0%} | Text similarity {res.similarity:.0%} | Quality {res.quality:.0%}")
    print("Matched:", ", ".join(flatten(res.matched)) or "-")
    print("Missing:", ", ".join(flatten(res.missing)) or "-")
    print("Keywords to add:", ", ".join(res.keywords) or "-")
    print("\nSuggested summary:\n" + res.summary)
