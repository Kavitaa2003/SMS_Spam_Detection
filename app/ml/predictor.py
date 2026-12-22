"""Load one trusted locally trained artifact; never retrain per request."""
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
from app.ml.pipeline import MODEL_NAMES,clean_message,meta_features
from app.ml.heuristics import extract_features_dict

ARTIFACT=Path(__file__).resolve().parents[1]/"artifacts"/"ensemble_v2.joblib"

@lru_cache(maxsize=1)
def load_artifact():
    if not ARTIFACT.is_file():
        raise FileNotFoundError("Train v2 first: python -m app.ml.train")
    # joblib/pickle is unsafe for untrusted input: load only our local training artifact.
    bundle=joblib.load(ARTIFACT)
    if bundle.get("version")!=2 or tuple(bundle.get("model_names",()))!=MODEL_NAMES:
        raise ValueError("Incompatible artifact. Retrain with python -m app.ml.train")
    return bundle

def predict(message):
    bundle=load_artifact();clean=clean_message(message);models=bundle["models"];meta=bundle["meta_model"]
    votes={name:int(models[name].predict([clean])[0]) for name in MODEL_NAMES}
    row=meta_features([[votes[name] for name in MODEL_NAMES]],[clean])
    label=int(meta.predict(row)[0]);fraction=float(meta.predict_proba(row)[0,list(meta.classes_).index(label)])
    return {"message":message,"is_spam":bool(label),"label":"spam" if label else "ham","confidence":round(fraction,2),
            "model_votes":{name:"spam" if v else "ham" for name,v in votes.items()},
            "heuristic_flags":{k:bool(v) for k,v in extract_features_dict(clean).items()}}
