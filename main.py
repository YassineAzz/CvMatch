from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from matcher import compute_match

app = FastAPI(title="CV Matcher API", version="1.0.0")

# Autoriser les appels depuis le frontend (localhost dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# Servir le frontend statique
app.mount("/app", StaticFiles(directory="frontend", html=True), name="frontend")


class MatchRequest(BaseModel):
    cv_text: str
    job_text: str


@app.get("/")
def root():
    return {"message": "CV Matcher API is running. Frontend: /app, Docs: /docs"}


@app.post("/match")
def match(req: MatchRequest):
    if len(req.cv_text.strip()) < 50:
        raise HTTPException(status_code=400, detail="Le CV est trop court (minimum 50 caractères).")
    if len(req.job_text.strip()) < 50:
        raise HTTPException(status_code=400, detail="L'offre d'emploi est trop courte (minimum 50 caractères).")

    result = compute_match(req.cv_text, req.job_text)
    return result
