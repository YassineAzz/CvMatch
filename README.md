# CV / Job Matching Engine

Intelligent CV ↔ Job Description matching system using:

- Sentence Transformers
- Semantic Similarity
- Fuzzy Matching
- Keyword Analysis
- Weighted Skill Scoring

## Features

- Semantic similarity with `all-MiniLM-L6-v2`
- Skill extraction by category
- Fuzzy matching with synonyms
- Weighted scoring system
- Missing skills detection
- Automated recommendations

## Technologies

- Python
- sentence-transformers
- scikit-learn
- rapidfuzz

## Installation

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. Lancer le serveur (dans le dossier cv-matcher/)
uvicorn main:app --reload

# 3. Ouvrir le frontend
# → http://localhost:8000/app
