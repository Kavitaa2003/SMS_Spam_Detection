"""Compare baseline and transformer only when the data/split recipe matches."""
import argparse,csv,json
from pathlib import Path
from experiments.transformer.data import ROOT, prepare_splits
def compare(baseline,transformer,output):
    base=json.loads(Path(baseline).read_text())
    neural=json.loads(Path(transformer).read_text())
    s=neural["split"]
    if neural.get("status")!="completed":raise ValueError("No completed transformer run.")
    if (base["seed"]!=s["seed"] or base["quality"]!=s["quality"] or base["train"]!=s["classical_training_rows"] or
        base["test"]!=s["test"]["rows"] or base["test_spam"]!=s["test"]["spam"] or base["test_ham"]!=s["test"]["ham"]):
        raise ValueError("Baseline and transformer do not share the same holdout recipe. Do not compare.")
    expected=prepare_splits(ROOT/"data/spam.csv",base["seed"],s["validation_fraction"]).manifest
    if s["dataset_sha256"]!=expected["dataset_sha256"] or s["test"]["fingerprint"]!=expected["test"]["fingerprint"]:
        raise ValueError("Dataset or held-out message fingerprint does not match the repository split.")
    rows=[]
    for model in ("char_ngram_svm","stacked_knn"):
        rows.append({"model":model,"training_rows":base["train"],"validation_rows":"5-fold OOF" if model=="stacked_knn" else "None (trained on full training partition)","test_rows":base["test"],
                     **{k:base["metrics"][model][k] for k in ("accuracy","precision","recall","f1")}})
    rows.append({"model":neural["model"]["model_id"],"training_rows":s["train"]["rows"],"validation_rows":s["validation"]["rows"],"test_rows":s["test"]["rows"],
                 **{k:neural["test_metrics"][k] for k in ("accuracy","precision","recall","f1")}})
    out=Path(output);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--baseline",type=Path,default=ROOT/"results/evaluation.json");p.add_argument("--transformer",type=Path,default=ROOT/"results/transformer/metrics.json")
    p.add_argument("--output",type=Path,default=ROOT/"results/transformer/comparison.csv");a=p.parse_args()
    print(json.dumps(compare(a.baseline,a.transformer,a.output),indent=2))
