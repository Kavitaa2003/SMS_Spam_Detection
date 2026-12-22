"""Reproducible model training: deduplication, fold-local TF-IDF, holdout comparison."""
import argparse
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,roc_auc_score,average_precision_score
from app.ml.pipeline import MODEL_NAMES,deduplicate,make_models,meta_features

ROOT=Path(__file__).resolve().parents[2]

def metrics(y,pred,score=None):
    out={"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),
         "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
         "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}
    if score is not None:
        out["roc_auc"]=float(roc_auc_score(y,score));out["average_precision"]=float(average_precision_score(y,score))
    return out

def train(dataset,artifact_dir,results,seed=42):
    frame,quality=deduplicate(pd.read_csv(dataset,encoding="utf-8-sig"))
    xtr,xte,ytr,yte=train_test_split(frame.message,frame.target,test_size=.2,stratify=frame.target,random_state=seed)
    train_keys=set(frame.loc[xtr.index,"key"]);test_keys=set(frame.loc[xte.index,"key"])
    if train_keys & test_keys:raise RuntimeError("Duplicate messages crossed holdout split")
    xtr=xtr.tolist();xte=xte.tolist();ytr=ytr.to_numpy();yte=yte.to_numpy()
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed)
    models=make_models(seed)
    out_of_fold=[];heldout=[];report={}
    for name in MODEL_NAMES:
        m=models[name];start=time.perf_counter()
        print("Training",name,flush=True)
        out_of_fold.append(cross_val_predict(m,xtr,ytr,cv=cv,method="predict"))
        m.fit(xtr,ytr);p=m.predict(xte);heldout.append(p)
        report[name]={**metrics(yte,p),"train_seconds":round(time.perf_counter()-start,3)}
    metatr=meta_features(np.column_stack(out_of_fold),xtr);metate=meta_features(np.column_stack(heldout),xte)
    majority=(np.column_stack(heldout).sum(axis=1)>2).astype(int)
    report["majority_vote"]=metrics(yte,majority)
    meta=KNeighborsClassifier(n_neighbors=5);meta.fit(metatr,ytr)
    pred=meta.predict(metate);score=meta.predict_proba(metate)[:,list(meta.classes_).index(1)]
    report["stacked_knn"]=metrics(yte,pred,score)
    artifact_dir=Path(artifact_dir);artifact_dir.mkdir(parents=True,exist_ok=True)
    joblib.dump({"models":models,"meta_model":meta,"model_names":MODEL_NAMES,"version":2},artifact_dir/"ensemble_v2.joblib",compress=3)
    output={"seed":seed,"folds":5,"dataset":Path(dataset).name,"quality":quality,"train":len(xtr),"test":len(xte),
            "test_spam":int(yte.sum()),"test_ham":int(len(yte)-yte.sum()),"duplicate_overlap":0,
            "metrics":report,"caveat":"Single held-out split on historical dataset; not proof of current scam detection."}
    results=Path(results);results.mkdir(parents=True,exist_ok=True)
    (results/"evaluation.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    pd.DataFrame([{"model":name,**{k:v for k,v in row.items() if k!="confusion_matrix"}} for name,row in report.items()]).to_csv(results/"comparison.csv",index=False)
    print(json.dumps(output,indent=2));return output

def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",type=Path,default=ROOT/"data/spam.csv")
    p.add_argument("--artifacts",type=Path,default=ROOT/"app/artifacts");p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args();train(a.dataset,a.artifacts,a.results,a.seed)
if __name__=="__main__":main()
