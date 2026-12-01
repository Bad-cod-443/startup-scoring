import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n_samples = 3000

good_texts = [
    "B2B SaaS AI platform for enterprise automation with recurring revenue",
    "Fintech payment infrastructure with banking API and high retention",
    "Cloud cybersecurity analytics engine for large corporate clients",
    "Machine learning logistics optimization platform reducing supply costs",
    "Biotech diagnostics software approved for clinical trials",
]
weak_texts = [
    "Local social network app for sharing pet photos without monetization",
    "Simple static website directory for neighborhood events",
    "Experimental crypto token game with unverified user base",
    "Basic mobile flashlight and wallpaper utility app",
    "Small handmade craft blog with occasional ad clicks",
]

is_strong = rng.binomial(1, 0.35, size=n_samples)
descriptions = [
    rng.choice(good_texts) if s == 1 else rng.choice(weak_texts)
    for s in is_strong
]

df = pd.DataFrame({
    "description": descriptions,
    "team_size": np.where(is_strong, rng.integers(5, 45, n_samples), rng.integers(1, 10, n_samples)),
    "mrr_k_usd": np.where(is_strong, rng.uniform(15, 250, n_samples), rng.uniform(0, 20, n_samples)),
    "burn_rate_k_usd": rng.uniform(5, 80, n_samples),
    "founder_exp_years": np.where(is_strong, rng.integers(4, 15, n_samples), rng.integers(0, 6, n_samples)),
    "months_since_launch": rng.integers(3, 48, n_samples),
})

noise = rng.normal(0, 0.35, n_samples)
logits = (
    1.2 * is_strong
    + 0.015 * df["mrr_k_usd"]
    - 0.01 * df["burn_rate_k_usd"]
    + 0.1 * df["founder_exp_years"]
    - 1.8
    + noise
)
probs = 1 / (1 + np.exp(-logits))
df["next_round"] = (probs > 0.5).astype(int)

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["next_round"])

tfidf = TfidfVectorizer(max_features=200)
svd = TruncatedSVD(n_components=8, random_state=42)

X_train_text = svd.fit_transform(tfidf.fit_transform(train_df["description"]))
X_test_text = svd.transform(tfidf.transform(test_df["description"]))

num_cols = ["team_size", "mrr_k_usd", "burn_rate_k_usd", "founder_exp_years", "months_since_launch"]
X_train = np.hstack([train_df[num_cols].values, X_train_text])
X_test = np.hstack([test_df[num_cols].values, X_test_text])

model = CatBoostClassifier(
    iterations=300,
    learning_rate=0.05,
    depth=5,
    eval_metric="AUC",
    verbose=100,
    random_seed=42,
)
model.fit(X_train, train_df["next_round"], eval_set=(X_test, test_df["next_round"]))

preds_proba = model.predict_proba(X_test)[:, 1]
preds_class = (preds_proba >= 0.5).astype(int)

print(f"ROC-AUC: {roc_auc_score(test_df['next_round'], preds_proba):.4f}")
print(f"F1-score: {f1_score(test_df['next_round'], preds_class):.4f}")

model.save_model("startup_catboost.cbm")
joblib.dump({"tfidf": tfidf, "svd": svd}, "nlp_pipeline.joblib")
print("Saved startup_catboost.cbm and nlp_pipeline.joblib")