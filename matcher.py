from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rapidfuzz import fuzz
import re
from collections import defaultdict

# =========================================================
# MODEL
# =========================================================

model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================================================
# CONFIG
# =========================================================

SKILL_CATEGORIES = {
    "Programming Languages": [
        "python", "javascript", "java", "typescript", "c++", "c#", "rust", "go",
        "php", "ruby", "swift", "kotlin", "scala", "r", "matlab", "perl", "groovy"
    ],

    "Web & Mobile Frameworks": [
        "react", "vue", "angular", "svelte", "next.js", "nuxt", "flutter",
        "react native", "ionic", "xamarin"
    ],

    "Backend & Server": [
        "node", "django", "flask", "fastapi", "spring", "express", "laravel",
        "rails", "asp.net", "microservices", "api rest", "graphql"
    ],

    "Databases": [
        "sql", "nosql", "mongodb", "postgresql", "mysql", "redis",
        "elasticsearch", "dynamodb", "cassandra", "firebase"
    ],

    "Data & AI": [
        "machine learning", "deep learning", "nlp", "tensorflow",
        "pytorch", "keras", "scikit-learn", "pandas", "numpy",
        "data science", "big data", "spark", "hadoop"
    ],

    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "ci/cd",
        "jenkins", "github actions", "terraform", "ansible",
        "linux", "bash", "git"
    ],

    "Soft Skills": [
        "communication", "leadership", "teamwork", "agile",
        "scrum", "project management", "problem solving",
        "collaboration", "adaptability", "organization"
    ],
}

# =========================================================
# SYNONYMS
# =========================================================

SKILL_SYNONYMS = {
    "javascript": ["js"],
    "typescript": ["ts"],
    "node": ["nodejs", "node.js"],
    "postgresql": ["postgres", "psql"],
    "machine learning": ["ml"],
    "deep learning": ["dl"],
    "ci/cd": ["cicd"],
    "api rest": ["rest api", "restful api"],
    "tensorflow": ["tf"],
    "pytorch": ["torch"],
    "github actions": ["gha"],
    "kubernetes": ["k8s"],
    "communication": ["communication skills"],
    "project management": ["gestion de projet"],
}

# =========================================================
# WEIGHTS
# =========================================================

SKILL_WEIGHTS = {
    "python": 5,
    "java": 5,
    "sql": 5,
    "aws": 5,
    "docker": 4,
    "kubernetes": 4,
    "tensorflow": 4,
    "pytorch": 4,
    "communication": 2,
    "teamwork": 2,
    "agile": 2,
}

DEFAULT_WEIGHT = 3

# =========================================================
# TEXT NORMALIZATION
# =========================================================

def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s+#./-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# =========================================================
# KEYWORD EXTRACTION
# =========================================================

def extract_keywords(text: str) -> set:
    text = normalize_text(text)
    tokens = re.findall(
        r"\b[a-zA-Z][a-zA-Z0-9+#./-]{1,}\b",
        text
    )

    return set(tokens)

# =========================================================
# FUZZY SKILL MATCHING
# =========================================================

def skill_exists(skill: str, text: str, threshold: int = 90) -> bool:
    text = normalize_text(text)
    variants = [skill]
    if skill in SKILL_SYNONYMS:
        variants.extend(SKILL_SYNONYMS[skill])

    for variant in variants:
        variant = normalize_text(variant)

        # Exact match
        if variant in text:
            return True

        # Fuzzy matching
        score = fuzz.partial_ratio(variant, text)

        if score >= threshold:
            return True

    return False

# =========================================================
# SKILL EXTRACTION
# =========================================================

def extract_skills(text: str) -> dict:
    detected = defaultdict(list)
    for category, skills in SKILL_CATEGORIES.items():
        for skill in skills:
            if skill_exists(skill, text):
                detected[category].append(skill)
    return detected

# =========================================================
# CATEGORY ANALYSIS
# =========================================================

def analyze_skills(cv_text: str, job_text: str) -> dict:
    cv_skills = extract_skills(cv_text)
    job_skills = extract_skills(job_text)
    results = {}
    for category in SKILL_CATEGORIES.keys():
        cv_set = set(cv_skills.get(category, []))
        job_set = set(job_skills.get(category, []))
        if not job_set:
            continue
        matched = cv_set & job_set
        missing = job_set - cv_set
        bonus = cv_set - job_set

        # Weighted score
        total_weight = sum(
            SKILL_WEIGHTS.get(skill, DEFAULT_WEIGHT)
            for skill in job_set
        )

        matched_weight = sum(
            SKILL_WEIGHTS.get(skill, DEFAULT_WEIGHT)
            for skill in matched
        )

        category_score = (
            matched_weight / total_weight * 100
            if total_weight > 0 else 100
        )

        results[category] = {
            "matched": sorted(matched),
            "missing": sorted(missing),
            "bonus": sorted(bonus),
            "category_score": round(category_score, 1),
        }

    return results

# =========================================================
# SEMANTIC SIMILARITY
# =========================================================

def compute_semantic_score(cv_text: str, job_text: str) -> float:
    embeddings = model.encode([cv_text, job_text])
    similarity = cosine_similarity(
        [embeddings[0]],
        [embeddings[1]]
    )[0][0]
    return float(similarity * 100)

# =========================================================
# KEYWORD SCORE
# =========================================================

def compute_keyword_score(cv_text: str, job_text: str):
    cv_keywords = extract_keywords(cv_text)
    job_keywords = extract_keywords(job_text)
    common = cv_keywords & job_keywords
    score = (
        len(common) / len(job_keywords) * 100
        if job_keywords else 0
    )

    return score, common, job_keywords

# =========================================================
# RECOMMENDATIONS
# =========================================================

def generate_recommendations(skill_analysis, semantic_score):
    recommendations = []
    for category, data in skill_analysis.items():
        missing = data["missing"]
        if missing:
            top_missing = ", ".join(missing[:3])
            recommendations.append(
                f"Add these missing skills in {category}: {top_missing}"
            )

    if semantic_score < 70:
        recommendations.append(
            "Improve semantic alignment by reusing keywords and terminology from the job description."
        )

    if semantic_score < 50:
        recommendations.append(
            "The profile appears partially aligned. Consider tailoring experiences and projects more specifically."
        )

    if not recommendations:
        recommendations.append(
            "Excellent alignment between the CV and the job description."
        )

    return recommendations

# =========================================================
# GLOBAL MATCH FUNCTION
# =========================================================

def compute_match(cv_text: str, job_text: str) -> dict:

    # -----------------------------------------------------
    # Semantic score
    # -----------------------------------------------------

    semantic_score = compute_semantic_score(
        cv_text,
        job_text
    )

    # -----------------------------------------------------
    # Keyword score
    # -----------------------------------------------------

    keyword_score, common_keywords, job_keywords = compute_keyword_score(
        cv_text,
        job_text
    )

    # -----------------------------------------------------
    # Skills analysis
    # -----------------------------------------------------

    skill_analysis = analyze_skills(
        cv_text,
        job_text
    )

    # -----------------------------------------------------
    # Average category score
    # -----------------------------------------------------

    category_scores = [
        data["category_score"]
        for data in skill_analysis.values()
    ]

    avg_skill_score = (
        sum(category_scores) / len(category_scores)
        if category_scores else 0
    )

    # -----------------------------------------------------
    # Final weighted score
    # -----------------------------------------------------

    global_score = (
        semantic_score * 0.5 +
        keyword_score * 0.2 +
        avg_skill_score * 0.3
    )

    global_score = round(max(0, min(100, global_score)), 1)

    # -----------------------------------------------------
    # Recommendations
    # -----------------------------------------------------

    recommendations = generate_recommendations(
        skill_analysis,
        semantic_score
    )

    # -----------------------------------------------------
    # Return
    # -----------------------------------------------------

    return {
        "global_score": global_score,
        "semantic_score": round(semantic_score, 1),
        "keyword_score": round(keyword_score, 1),
        "average_skill_score": round(avg_skill_score, 1),
        "skill_analysis": skill_analysis,
        "recommendations": recommendations,
        "common_keywords_count": len(common_keywords),
        "job_keywords_count": len(job_keywords),
        "matching_keywords": sorted(list(common_keywords))[:50],
    }