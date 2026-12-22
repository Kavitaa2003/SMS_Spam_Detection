# SMS Spam Detection System
### Leakage-safe Ensemble NLP · Reproducible ML Evaluation · Local FastAPI

A local spam/ham classifier, extending the original ensemble system with rigorous data preprocessing and evaluation. The API and lightweight HTML/CSS/JavaScript interface are preserved.

## Architecture

```mermaid
flowchart LR
  D[Historical SMS dataset] --> N[Normalize and deduplicate]
  N --> T[Stratified train/test split]
  T --> CV[Five-fold TF-IDF pipelines]
  CV --> B[Naive Bayes / SVM / Random Forest / Character SVM]
  B --> M[KNN stacking plus 8 heuristics]
  M --> E[Held-out comparison]
  M --> A[Local FastAPI prediction]
```

## Key upgrades
- Consistent Unicode normalization across training and inference; preserve phone digits.
- Drop duplicate normalized messages before splitting; discard any contradictory labels.
- TF-IDF is fitted inside each cross-validation fold using Scikit-learn Pipeline.
- Out-of-fold base predictions train the KNN meta-model; the same untouched test split compares individual models, majority vote and the ensemble.
- Precision, recall, F1, confusion matrix, and (for the ensemble) ROC-AUC and average precision are recorded.
- One locally regenerated model bundle; do not load downloaded/untrusted pickle or joblib artifacts.
- Six additional automated data/pipeline tests, deterministic seed, explicit caveats.

## Measured evaluation

Dataset: 5,572 original SMS records, 5,157 unique records after removing 415 duplicates. Stratified 80/20 split: 4,125 training, 1,032 test (904 ham / 128 spam), zero duplicate overlap.

| Model | Accuracy | Spam precision | Spam recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Naive Bayes | 96.41% | 100% | 71.09% | 83.11% |
| Linear SVM | 98.74% | 100% | 89.84% | 94.65% |
| Random Forest | 97.29% | 97.17% | 80.47% | 88.03% |
| Character n-gram SVM | 99.13% | 100% | 92.97% | 96.36% |
| Majority vote | 97.58% | 100% | 80.47% | 89.18% |
| Stacked KNN | 99.13% | 100% | 92.97% | 96.36% |

The ensemble tied the strongest individual model on this split, rather than outperforming it. Its confusion matrix was TN=904, FP=0, FN=9, TP=119. A smaller character SVM may be the better deployment choice when simplicity and efficiency matter. A historical dataset and a single split do not establish accuracy on modern scam messages. Neighbor agreement in the UI is not calibrated probability.

See [full results](results/evaluation.json), [comparison CSV](results/comparison.csv) and [validation notes](docs/VALIDATION.md).

## Hugging Face + PyTorch fine-tuning experiment

An optional CPU-only experiment fine-tunes a small pretrained BERT encoder
(4,386,178 trainable parameters) for binary SMS classification using an
explicit PyTorch training loop. It includes tokenization, dynamic padding,
weighted cross-entropy, AdamW, backpropagation, validation checkpointing and
local safetensors inference.

On the same 1,032-message test set, the measured results were:

| Model | Accuracy | Spam precision | Spam recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Character n-gram SVM | 99.13% | 100% | 92.97% | 96.36% |
| Stacked KNN | 99.13% | 100% | 92.97% | 96.36% |
| Fine-tuned small BERT | 98.64% | 96.72% | 92.19% | 94.40% |

The transformer used 3,506 training messages and 619 validation messages;
epoch 3 was selected using validation F1 and loss, followed by one final
test evaluation. Four CPU epochs plus evaluation and saving took about
64 seconds in the experiment environment. The classical models used all
4,125 training messages, so this is a common-test-set comparison rather than
a controlled equal-training-budget comparison. The transformer made four
false-positive and ten false-negative errors on the test partition; the
classical baseline remains the default local app. The benchmark does not
establish reliability against current real-world spam.

- [Step-by-step implementation and learning guide](docs/TRANSFORMER_EXPERIMENT.md)
- [Fine-tuning source code](experiments/transformer/)
- [Actual metrics](results/transformer/metrics.json), [epoch history](results/transformer/history.csv),
  [comparison](results/transformer/comparison.csv), [13 passing tests](results/transformer/test-results.txt)
- [Local inference examples including a missed spam example](results/transformer/inference-example.json)

Separate optional CPU dependencies are installed in their own virtual
environment; first-time download requires internet. No deployed service
or cloud training is used.

## Local execution (Windows)
Install Python 3.12 and run from repository root:

    py -3.12 -m venv .venv
    .venv\Scripts\activate.bat
    python -m pip install -r requirements.txt
    copy .env.example .env
    python -m app.ml.train
    python -m unittest discover -s tests -v
    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000. First-time dependency installation requires internet. Model training and inference use the bundled dataset locally. Model artifacts are generated in app/artifacts and are not committed. Set a strong local SECRET_KEY in .env for persistent login sessions; without one a fresh random key is used for the process.

## Structure
```text
app/
  ml/
    pipeline.py       # preprocess, deduplicate, model pipelines
    heuristics.py     # 8 interpretable signals
    train.py          # train and measure
    predictor.py      # cached model bundle
  routers/           # authenticated API and predictions
  static/            # browser UI
data/spam.csv        # historical public corpus
experiments/transformer/ # optional pretrained BERT training, prediction, comparison
requirements-transformer.txt # optional neural experiment dependencies
tests/               # automated classical and transformer pipeline checks
results/             # measured comparison, JSON and training log
docs/                # validation and learning notes
```

## Scope and privacy

Local demonstration only. No cloud deployment, paid API or external SMS service. Scan history is stored locally in SQLite for authenticated users; do not enter private messages in a public/shared deployment. The current classification system should not be used as the only protection against phishing or fraud. Full API/authentication and browser testing still need confirmation in the target environment.
