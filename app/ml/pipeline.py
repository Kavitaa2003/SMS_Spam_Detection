"""Reusable training/inference preprocessing and leakage-safe model factories."""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from app.ml.heuristics import normalize_text, extract_features

MODEL_NAMES = ("naive_bayes", "linear_svm", "random_forest", "char_ngram_svm")

def clean_message(message):
    return normalize_text(str(message)).strip()

def deduplicate(frame):
    """Keep normalized unique messages; discard ambiguously labeled duplicates."""
    original = len(frame)
    frame = frame[["label","message"]].dropna().copy()
    frame = frame[frame.label.isin(["spam","ham"])]
    frame["message"] = frame.message.map(clean_message)
    frame = frame[frame.message.str.len()>0]
    frame["key"] = frame.message.map(lambda x:" ".join(x.casefold().split()))
    conflict = frame.groupby("key").label.nunique()
    ambiguous = set(conflict[conflict>1].index)
    frame = frame[~frame.key.isin(ambiguous)].drop_duplicates("key").reset_index(drop=True)
    frame["target"] = frame.label.map({"ham":0,"spam":1})
    return frame, {"raw_rows":original,"unique_rows":len(frame),"removed_rows":original-len(frame),"conflicting_keys":len(ambiguous)}

def make_models(seed=42):
    def word(model):return Pipeline([("tfidf",TfidfVectorizer(stop_words="english")),("classifier",model)])
    return {
        "naive_bayes":word(MultinomialNB()),
        "linear_svm":word(LinearSVC(random_state=seed)),
        "random_forest":word(RandomForestClassifier(n_estimators=100,random_state=seed,n_jobs=2)),
        "char_ngram_svm":Pipeline([("tfidf",TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5))),("classifier",LinearSVC(random_state=seed))]),
    }

def meta_features(votes,messages):
    h=np.array([extract_features(x) for x in messages],dtype=int)
    return np.column_stack([np.asarray(votes),h])
