# Hugging Face + PyTorch: supervised transformer fine-tuning

## Goal

Classify incoming SMS messages as legitimate (ham) or spam using a pretrained
BERT encoder and a two-class prediction head. This is a separate, optional
experiment; the original FastAPI app still uses the classical ensemble.
The question is whether transfer learning improves on strong TF-IDF/SVM and
stacking baselines on the **same held-out test messages**, not whether a neural
network is automatically better.

## Why these techniques?

| Component | Purpose | Alternative / trade-off |
|---|---|---|
| Hugging Face Transformers | Loads the pretrained encoder, tokenizer, and configuration | Implementing BERT yourself is educational but unnecessarily expensive for this experiment |
| PyTorch | Tensors, model forward pass, gradients, optimizer, checkpointing | Keras or Hugging Face Trainer; an explicit loop exposes the individual training operations |
| Google's small uncased BERT (2 encoder layers, hidden size 128, 2 attention heads) | Transfer learning with a compact model suited to CPU experiments | DistilBERT has greater capacity but a larger memory/compute footprint; TF-IDF remains very competitive |
| WordPiece tokenizer | Converts text to subword IDs and builds attention masks | Character n-grams avoid unknown-word issues and work well on obfuscated spam |
| Dynamic padding | Pads only to the longest sequence in each mini-batch, with truncation at 96 tokens | Fixed padding is simpler, but wastes compute on short SMS |
| Weighted cross-entropy | Gives the rare spam class more weight in the training objective | Unweighted loss (`--unweighted`), resampling, or validation-only threshold tuning |
| AdamW + linear warmup/decay | Updates model parameters with a small learning rate and gradual schedule | SGD is simpler; frozen encoder training is faster but adapts less |
| Validation F1 | Selects a checkpoint balancing spam precision and recall | Accuracy hides minority-class errors; choose a cost-based metric if business costs are known |
| Safetensors checkpoint | Save fine-tuned tensor weights locally, without pickle-based weight loading | Store only the code and regenerate locally (the repository uses this approach) |

The pretrained encoder already represents language using contextual embeddings.
The new, randomly initialized classification head projects BERT's pooled
representation to two logits (ham and spam). Both the encoder and the head are
updated by supervised training. This is **full fine-tuning**, not prompting,
RAG, training an LLM from scratch, or LoRA.

## Data and evaluation design

1. Reuse the original repository's cleaning and duplicate-removal functions.
2. Reproduce its stratified 80/20 split using seed 42 and identical row order.
3. Split 15% of the original training partition off for validation.

| Partition | SMS | Ham | Spam |
|---|---:|---:|---:|
| Fine-tuning train | 3,506 | 3,069 | 437 |
| Validation | 619 | 542 | 77 |
| Held-out test | 1,032 | 904 | 128 |
| Total unique | 5,157 | 4,515 | 642 |

No normalized message overlaps these partitions. The test data is not used for
optimization or checkpoint selection. The classical models were fit on all
4,125 original training messages (stacking uses five-fold out-of-fold
predictions); the transformer uses 3,506 for parameter updates and 619 for
validation. This is a shared test set comparison, **not an equal-training-budget
controlled experiment**. The comparison script checks the seed, data quality
and counts, plus fingerprints against the current bundled dataset and
recreated split. The historical classical report does not contain fingerprints.

## Training loop: what happens at each step?

1. Tokenize normalized SMS: input IDs, attention masks and segment IDs.
2. PyTorch DataLoader shuffles training examples into mini-batches.
3. Clear accumulated gradients with optimizer.zero_grad().
4. Forward pass through BERT yields two logits per example.
5. Cross-entropy compares logits to the correct class. Weights are calculated
   exclusively from the training partition using N/(2 × class count).
6. loss.backward() computes gradients with backpropagation.
7. Clip the gradient norm to 1.0, then optimizer.step() and scheduler.step().
8. Evaluate validation in model.eval() with gradients disabled.
9. Keep the checkpoint with highest validation F1, breaking ties using lower
   validation loss. Only after checkpoint selection, calculate the test metrics
   and save the model and tokenizer.

The model predicts the class with larger logit (equivalent to 0.5 spam softmax
threshold for two classes, ties favor ham). Softmax scores are **not calibrated
probabilities**. Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 is their
harmonic mean. Accuracy is the fraction correct. ROC-AUC measures ranking
across thresholds; average precision summarizes the precision-recall curve.
False positives may hide legitimate messages and false negatives may let scams
through. The reported confusion matrix is arranged as [[TN, FP], [FN, TP]].

## Run locally on a Windows laptop (8 GB RAM)

Open Command Prompt in the repository root. Python 3.12 recommended; use a
separate virtual environment so the existing application remains unchanged.
Initial package and public pretrained-weight downloads require internet.
No API key, GPU, cloud training or deployment is necessary.

```bat
py -3.12 -m venv .venv-transformer
.venv-transformer\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-transformer.txt
python -m unittest discover -s tests -v
python -m experiments.transformer.train --revision 30b0a37ccaaa32f332884b96992754e246e48c5f
python -m experiments.transformer.compare
python -m experiments.transformer.predict "Are we still meeting at 6?" "Congratulations! Claim your free prize now!"
```

Default settings: CPU, 2 threads, 4 epochs, batch size 16, maximum 96 tokens,
learning rate 0.00005, AdamW, 10% linear warmup, seed 42. Runtime depends on
processor speed, background processes, and available memory. If necessary,
start with a quick learning-only run using a smaller batch size and one epoch,
keeping the official benchmark separate:

```bat
python -m experiments.transformer.train --epochs 1 --batch-size 8 --threads 2 --artifact-dir app/artifacts/quick_bert --output results/transformer/quick
```

After first downloading the model, use `--offline` for a training run with cached
files. Inference always loads the trained checkpoint locally. To avoid overwriting
the saved checkpoint, use a fresh `--artifact-dir` and `--output` for new experiments.
Do not compare custom data or seeds directly to the canonical historical report.

## Measured outputs

- [Metrics and configuration](../results/transformer/metrics.json): test results,
  exact split fingerprints, checkpoint choice, hyperparameters and timing.
- [Epoch history](../results/transformer/history.csv): actual training and validation measurements.
- [Baseline comparison](../results/transformer/comparison.csv): traditional
  methods versus BERT on the same test partition.
- [Test report](../results/transformer/test-results.txt): automated tests.

Limitations: historical English-centric dataset, no modern scam distribution
shift testing, only one split, no calibration or production monitoring.
The timings are environment-specific; they do not predict your laptop's speed.
This is for learning and local evaluation, not a security guarantee.

## Interview practice

- Why fine-tune a pretrained encoder rather than train from scratch?
- What are token IDs, attention masks, logits, loss, gradients, and embeddings?
- Why do we separate validation from test data?
- Why might character TF-IDF outperform a neural encoder on short,
  noisy messages and small datasets?
- How would you evaluate drift, compare equal training budgets, or tune a
  decision threshold on validation data only?
