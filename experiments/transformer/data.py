"""Recreate the classical baseline holdout, then reserve validation from training."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split
from app.ml.pipeline import deduplicate

SEED = 42
ROOT = Path(__file__).resolve().parents[2]

@dataclass
class Splits:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    quality: dict
    manifest: dict

def fingerprint(frame):
    # Hash normalized message key and target in sorted order; no raw SMS in report.
    lines = [f"{k}\t{t}" for k,t in zip(frame.key,frame.target)]
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8")).hexdigest()

def prepare_splits(dataset, seed=SEED, validation_fraction=0.15):
    if not 0.05 <= validation_fraction <= 0.3:
        raise ValueError("Validation fraction must be between 0.05 and 0.3.")
    path=Path(dataset)
    frame, quality = deduplicate(pd.read_csv(path,encoding="utf-8-sig"))
    # Identical row order, stratification, random state and 80/20 test split as app.ml.train.
    tr, te, _, _ = train_test_split(frame.index, frame.target, test_size=0.2,
                                    stratify=frame.target, random_state=seed)
    classical_train=frame.loc[tr].copy()
    train,val,_,_=train_test_split(classical_train.index,classical_train.target,
                                  test_size=validation_fraction,stratify=classical_train.target,
                                  random_state=seed)
    a,b,c=frame.loc[train].copy(),frame.loc[val].copy(),frame.loc[te].copy()
    sets=[set(x.key) for x in (a,b,c)]
    if any(sets[i]&sets[j] for i,j in ((0,1),(0,2),(1,2))):
        raise RuntimeError("Duplicate normalized messages crossed splits.")
    manifest={"seed":seed,"validation_fraction":validation_fraction,
              "dataset_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
              "quality":quality,"classical_training_rows":len(classical_train),
              **{name:{"rows":len(part),"spam":int(part.target.sum()),"ham":int(len(part)-part.target.sum()),
                        "fingerprint":fingerprint(part)}
                 for name,part in (("train",a),("validation",b),("test",c))},
              "duplicate_overlap":0}
    return Splits(a,b,c,quality,manifest)
