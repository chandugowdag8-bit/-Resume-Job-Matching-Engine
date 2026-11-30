import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILL_TERMS = [
    "python", "java", "javascript", "typescript", "c", "c++", "c#", "html", "css",
    "react", "angular", "vue", "node.js", "flask", "django", "fastapi",
    "machine learning", "deep learning", "natural language processing", "nlp",
    "scikit-learn", "tensorflow", "pytorch", "pandas", "numpy", "sql", "mysql",
    "postgresql", "mongodb", "firebase", "git", "github", "docker", "kubernetes",
    "aws", "azure", "google cloud", "linux", "rest api", "api", "data analysis",
    "excel", "power bi", "tableau", "communication", "problem solving",
    "data structures", "algorithms", "oop", "agile", "html5", "bootstrap"
]

def extract_text(path, extension):
    if extension == "pdf":
        import fitz
        doc = fitz.open(path)
        return "\n".join(page.get_text("text") for page in doc)
    if extension == "docx":
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    raise ValueError("Unsupported file type")

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"[^a-z0-9+#. ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def find_skills(text):
    normalized = clean_text(text)
    found = []
    for skill in SKILL_TERMS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, normalized):
            found.append(skill)
    return sorted(set(found))

def analyze_candidates(job_description, candidates):
    job_clean = clean_text(job_description)
    documents = [job_clean] + [clean_text(c["text"]) for c in candidates]
    try:
        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit_transform(documents)
        scores = cosine_similarity(matrix[0:1], matrix[1:]).flatten()
    except ValueError:
        scores = [0.0] * len(candidates)

    job_skills = set(find_skills(job_description))
    results = []
    for candidate, score in zip(candidates, scores):
        candidate_skills = set(find_skills(candidate["text"]))
        matched = sorted(job_skills & candidate_skills)
        missing = sorted(job_skills - candidate_skills)
        results.append({
            "filename": candidate["filename"],
            "score": round(float(score) * 100, 2),
            "matched_skills": matched,
            "missing_skills": missing,
            "candidate_skills": sorted(candidate_skills),
            "review_note": "Similarity is an aid for recruiter review, not a hiring decision."
        })
    results.sort(key=lambda item: item["score"], reverse=True)
    return results
