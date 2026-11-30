
import re

import pymupdf
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# SKILL DICTIONARY WITH ALIASES
# --------------------------------------------------

SKILL_ALIASES = {
    "python": ["python", "python3"],
    "java": ["java", "core java"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "c sharp"],
    "html": ["html", "html5"],
    "css": ["css", "css3"],
    "react": ["react", "react.js", "reactjs"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vue.js", "vuejs"],
    "node.js": ["node.js", "nodejs", "node js"],
    "flask": ["flask"],
    "django": ["django"],
    "fastapi": ["fastapi", "fast api"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "natural language processing": [
        "natural language processing", "nlp"
    ],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch", "torch"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "sql": ["sql"],
    "mysql": ["mysql"],
    "postgresql": ["postgresql", "postgres"],
    "mongodb": ["mongodb", "mongo db"],
    "firebase": ["firebase"],
    "git": ["git"],
    "github": ["github", "git hub"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure", "microsoft azure"],
    "google cloud": ["google cloud", "gcp"],
    "linux": ["linux"],
    "rest api": [
        "rest api", "rest apis",
        "restful api", "restful apis"
    ],
    "api": ["api", "apis", "application programming interface"],
    "data analysis": ["data analysis", "data analytics"],
    "excel": ["excel", "microsoft excel"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "communication": ["communication", "communication skills"],
    "problem solving": ["problem solving", "problem-solving"],
    "data structures": ["data structures", "dsa"],
    "algorithms": ["algorithms"],
    "oop": ["oop", "object oriented programming"],
    "agile": ["agile", "agile methodology"],
    "bootstrap": ["bootstrap"],
    "express.js": ["express.js", "expressjs", "express js"],
    "php": ["php"],
    "ruby": ["ruby"],
    "swift": ["swift"],
    "kotlin": ["kotlin"],
    "wordpress": ["wordpress"],
    "redis": ["redis"],
    "oracle": ["oracle", "oracle database"],
    "gitlab": ["gitlab"],
    "bitbucket": ["bitbucket"],
    "jenkins": ["jenkins"],
    "ci/cd": ["ci/cd", "continuous integration"],
    "rest api development": ["rest api development"],
    "responsive web design": ["responsive web design", "responsive design"],
    "web development": ["web development"],
    "frontend development": ["frontend development", "front-end development"],
    "backend development": ["backend development", "back-end development"],
    "full stack development": ["full stack development", "full-stack development"],
}


# --------------------------------------------------
# PDF AND DOCX TEXT EXTRACTION
# --------------------------------------------------

def extract_text(path, extension):

    extension = extension.lower().replace(".", "")

    if extension == "pdf":
        doc = pymupdf.open(path)

        try:
            return "\n".join(
                page.get_text("text") for page in doc
            )
        finally:
            doc.close()

    if extension == "docx":
        doc = Document(path)

        parts = [paragraph.text for paragraph in doc.paragraphs]

        # Extract text from tables as well
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    parts.append(cell.text)

        return "\n".join(parts)

    raise ValueError("Unsupported file type. Upload PDF or DOCX.")


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text):

    if not text:
        return ""

    text = str(text).lower()
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"[^a-z0-9+#./ -]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# SKILL DETECTION
# --------------------------------------------------

def find_skills(text):

    normalized = clean_text(text)
    found = set()

    for canonical, aliases in SKILL_ALIASES.items():

        for alias in aliases:

            alias_pattern = re.escape(alias.lower())
            alias_pattern = alias_pattern.replace(r"\ ", r"\s+")

            pattern = (
                r"(?<![a-z0-9])"
                + alias_pattern
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, normalized):
                found.add(canonical)
                break

    # Avoid counting generic API separately when REST API
    # is already detected.
    if "rest api" in found:
        found.discard("api")

    return sorted(found)


# --------------------------------------------------
# TEXT SIMILARITY
# --------------------------------------------------

def calculate_text_similarity(job_text, resume_texts):

    if not resume_texts:
        return []

    documents = [clean_text(job_text)] + [
        clean_text(text) for text in resume_texts
    ]

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        matrix = vectorizer.fit_transform(documents)

        scores = cosine_similarity(
            matrix[0:1],
            matrix[1:]
        ).flatten()

        return [
            round(float(score) * 100, 2)
            for score in scores
        ]

    except ValueError:
        return [0.0] * len(resume_texts)


# --------------------------------------------------
# CANDIDATE ANALYSIS AND RANKING
# --------------------------------------------------

def analyze_candidates(job_description, candidates):

    if not candidates:
        return []

    job_skills = set(find_skills(job_description))

    resume_texts = [
        candidate.get("text", "")
        for candidate in candidates
    ]

    text_scores = calculate_text_similarity(
        job_description,
        resume_texts
    )

    results = []

    for candidate, text_score in zip(candidates, text_scores):

        candidate_text = candidate.get("text", "")

        candidate_skills = set(find_skills(candidate_text))

        matched = sorted(job_skills & candidate_skills)
        missing = sorted(job_skills - candidate_skills)

        # Required skill coverage percentage
        if job_skills:

            skill_score = (
                len(matched) / len(job_skills)
            ) * 100

            # Combined score:
            # 70% skill coverage + 30% text similarity
            final_score = (
                skill_score * 0.70
                + text_score * 0.30
            )

        else:

            # If no recognized job skills exist,
            # use text similarity alone.
            skill_score = 0.0
            final_score = text_score

        results.append({

            "filename": candidate.get(
                "filename", "Unknown Resume"
            ),

            "score": round(final_score, 2),

            "skill_match_score": round(
                skill_score, 2
            ),

            "text_similarity_score": round(
                text_score, 2
            ),

            "matched_skills": matched,

            "missing_skills": missing,

            "candidate_skills": sorted(
                candidate_skills
            ),

            "review_note": (
                "Combined score uses required skill coverage "
                "and text similarity. It is only a decision-support "
                "signal, not a prediction of job performance."
            )
        })

    # Highest combined score first
    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results
