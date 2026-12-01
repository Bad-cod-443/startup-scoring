import joblib
import numpy as np
from catboost import CatBoostClassifier
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Startup Scoring API")

model = CatBoostClassifier()
model.load_model("startup_catboost.cbm")
nlp = joblib.load("nlp_pipeline.joblib")


class StartupRequest(BaseModel):
    description: str
    team_size: int = Field(gt=0)
    mrr_k_usd: float = Field(ge=0)
    burn_rate_k_usd: float = Field(ge=0)
    founder_exp_years: int = Field(ge=0)
    months_since_launch: int = Field(ge=0)


@app.post("/predict")
def predict(startup: StartupRequest):
    text_vec = nlp["svd"].transform(nlp["tfidf"].transform([startup.description]))
    num_feats = np.array([[
        startup.team_size,
        startup.mrr_k_usd,
        startup.burn_rate_k_usd,
        startup.founder_exp_years,
        startup.months_since_launch,
    ]])
    features = np.hstack([num_feats, text_vec])
    prob = float(model.predict_proba(features)[0, 1])

    return {
        "next_round_probability": round(prob, 4),
        "verdict": "High potential" if prob >= 0.5 else "Low potential",
    }