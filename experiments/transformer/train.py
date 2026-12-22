"""Fine-tune small pretrained BERT using an explicit PyTorch training loop.

No experiment metrics are generated if pretrained weights cannot be loaded.
The held-out test set is evaluated only after validation selects a checkpoint.
"""
import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score
from experiments.transformer.data import ROOT, SEED, prepare_splits

MODEL_ID="google/bert_uncased_L-2_H-128_A-2"

def metrics(y,pred,prob):
    return {"accuracy":float(accuracy_score(y,pred)),
            "precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),
            "f1":float(f1_score(y,pred,zero_division=0)),
            "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist(),
            "roc_auc":float(roc_auc_score(y,prob)),
            "average_precision":float(average_precision_score(y,prob))}

def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=ROOT/"data/spam.csv")
    p.add_argument("--artifact-dir",type=Path,default=ROOT/"app/artifacts/transformer_tinybert")
    p.add_argument("--output",type=Path,default=ROOT/"results/transformer")
    p.add_argument("--model",default=MODEL_ID)
    p.add_argument("--revision",default="main")
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--max-length",type=int,default=96)
    p.add_argument("--lr",type=float,default=5e-5)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--offline",action="store_true",help="Only use locally cached checkpoint files.")
    p.add_argument("--unweighted",action="store_true",help="Use ordinary cross-entropy instead of training-only inverse-frequency weights.")
    return p

def run(a):
    if not (1<=a.epochs<=20 and 1<=a.batch_size<=128 and 16<=a.max_length<=512 and 1<=a.threads<=16 and a.lr>0):
        raise ValueError("Invalid training settings.")
    if a.artifact_dir.exists() and any(a.artifact_dir.iterdir()):
        raise FileExistsError("Artifact directory already contains files. Choose a new --artifact-dir to preserve the prior model.")
    try:
        import torch
        from torch.utils.data import Dataset, DataLoader
        from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, get_linear_schedule_with_warmup, __version__ as hf_version
    except ImportError as exc:
        raise RuntimeError("Install CPU PyTorch and requirements-transformer.txt first.") from exc
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    if a.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu.")
    device=torch.device(a.device)
    if a.device=="cuda":torch.cuda.manual_seed_all(a.seed)
    split=prepare_splits(a.dataset,a.seed)
    print(json.dumps(split.manifest,indent=2),flush=True)
    # Safe format only; no remote Python execution. Record resolved immutable revision.
    tokenizer=AutoTokenizer.from_pretrained(a.model,revision=a.revision,local_files_only=a.offline,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(a.model,revision=a.revision,
          local_files_only=a.offline,trust_remote_code=False,use_safetensors=True,num_labels=2,
          id2label={0:"ham",1:"spam"},label2id={"ham":0,"spam":1})
    resolved_revision=getattr(model.config,"_commit_hash",None)
    model.to(device)
    class EncodedSMS(Dataset):
        def __init__(self,frame):
            self.encoded=tokenizer(frame.message.tolist(),truncation=True,max_length=a.max_length)
            self.labels=frame.target.tolist()
        def __len__(self):return len(self.labels)
        def __getitem__(self,i):
            return {**{k:v[i] for k,v in self.encoded.items()},"labels":self.labels[i]}
    collator=DataCollatorWithPadding(tokenizer=tokenizer,return_tensors="pt")
    train_loader=DataLoader(EncodedSMS(split.train),batch_size=a.batch_size,shuffle=True,
                           generator=torch.Generator().manual_seed(a.seed),collate_fn=collator,num_workers=0)
    val_loader=DataLoader(EncodedSMS(split.validation),batch_size=a.batch_size,shuffle=False,collate_fn=collator,num_workers=0)
    counts=np.bincount(split.train.target.to_numpy(),minlength=2)
    weights=None if a.unweighted else torch.tensor(len(split.train)/(2*counts),dtype=torch.float32,device=device)
    loss_fn=torch.nn.CrossEntropyLoss(weight=weights)
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=0.01)
    steps=len(train_loader)*a.epochs
    scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=int(steps*0.1),num_training_steps=steps)
    def eval_loader(loader):
        model.eval()
        labels=[];pred=[];prob=[];total_loss=0.;n=0;den=0.
        start=time.perf_counter()
        with torch.inference_mode():
            for batch in loader:
                targets=batch.pop("labels").to(device)
                inputs={k:v.to(device) for k,v in batch.items()}
                logits=model(**inputs).logits
                loss=torch.nn.functional.cross_entropy(logits,targets,weight=weights,reduction="sum")
                probabilities=torch.softmax(logits,dim=-1)
                labels.extend(targets.cpu().tolist());pred.extend(logits.argmax(-1).cpu().tolist())
                prob.extend(probabilities[:,1].cpu().tolist())
                total_loss+=float(loss.item());n+=len(targets)
                den+=float(weights[targets].sum().item()) if weights is not None else len(targets)
        elapsed=time.perf_counter()-start
        return {**metrics(labels,pred,prob),"loss":total_loss/den,
                "inference_seconds":round(elapsed,4),"ms_per_example":round(elapsed*1000/n,4)}
    best=None;history=[];best_state=None;start=time.perf_counter()
    for epoch in range(1,a.epochs+1):
        model.train();running=0.;den=0.;epoch_start=time.perf_counter()
        for step,batch in enumerate(train_loader,1):
            targets=batch.pop("labels").to(device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(**{k:v.to(device) for k,v in batch.items()}).logits
            loss=loss_fn(logits,targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step();scheduler.step()
            batch_weight=float(weights[targets].sum().item()) if weights is not None else len(targets)
            running+=float(loss.item())*batch_weight;den+=batch_weight
        val=eval_loader(val_loader)
        row={"epoch":epoch,"train_loss":running/den,"validation_loss":val["loss"],
             **{f"val_{k}":val[k] for k in ("accuracy","precision","recall","f1")},
             "seconds":round(time.perf_counter()-epoch_start,3)}
        history.append(row);print(json.dumps(row),flush=True)
        # Do not inspect test metrics or tune thresholds here.
        if best is None or (val["f1"],-val["loss"])>(best["validation_metrics"]["f1"],-best["validation_metrics"]["loss"]):
            best={"epoch":epoch,"validation_metrics":val}
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    # Build the test loader only after selecting the validation checkpoint.
    test_loader=DataLoader(EncodedSMS(split.test),batch_size=a.batch_size,shuffle=False,collate_fn=collator,num_workers=0)
    test=eval_loader(test_loader)
    a.artifact_dir.mkdir(parents=True,exist_ok=True)
    model.save_pretrained(a.artifact_dir,safe_serialization=True)
    tokenizer.save_pretrained(a.artifact_dir)
    config={"model_id":a.model,"requested_revision":a.revision,"resolved_revision":resolved_revision,
            "max_length":a.max_length,"label_mapping":{"0":"ham","1":"spam"}}
    (a.artifact_dir/"training_config.json").write_text(json.dumps(config,indent=2)+"\n")
    output={"status":"completed","experiment":"pretrained_transformer_fine_tuning",
            "model":config,"parameters":sum(p.numel() for p in model.parameters()),
            "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
            "device":a.device,"torch":torch.__version__,"transformers":hf_version,
            "settings":{"epochs":a.epochs,"batch_size":a.batch_size,"lr":a.lr,"threads":a.threads,"class_weights":weights.cpu().tolist() if weights is not None else None,
                        "max_length":a.max_length,"optimizer":"AdamW","scheduler":"linear warmup 10%","decision_threshold":0.5},
            "split":split.manifest,"best_checkpoint":best,"history":history,"test_metrics":test,
            "training_seconds":round(time.perf_counter()-start,3),
            "limitations":"One historical held-out split. Validation selected by F1; no test-driven tuning. Softmax is not calibrated confidence."}
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"metrics.json").write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
    with (a.output/"history.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    print(json.dumps(test,indent=2),flush=True)
    return output

if __name__=="__main__":
    run(options().parse_args())
