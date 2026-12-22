"""Run a trained local BERT checkpoint; no download or retraining at inference."""
import argparse,json
from pathlib import Path
from app.ml.pipeline import clean_message
from experiments.transformer.data import ROOT

def predict(messages,artifact_dir):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    path=Path(artifact_dir)
    if not (path/"training_config.json").is_file():
        raise FileNotFoundError("Train the transformer experiment first.")
    config=json.loads((path/"training_config.json").read_text())
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_safetensors=True)
    model.eval()
    with torch.inference_mode():
        inputs=tokenizer([clean_message(x) for x in messages],padding=True,truncation=True,max_length=config["max_length"],return_tensors="pt")
        probs=torch.softmax(model(**inputs).logits,dim=-1)
    return [{"label":config["label_mapping"][str(int(row.argmax()))],"spam_probability":round(float(row[1]),6),
             "note":"Uncalibrated model score; not a guarantee."} for row in probs]
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("message",nargs="+");p.add_argument("--artifact-dir",type=Path,default=ROOT/"app/artifacts/transformer_tinybert")
    a=p.parse_args();print(json.dumps(predict(a.message,a.artifact_dir),indent=2))
