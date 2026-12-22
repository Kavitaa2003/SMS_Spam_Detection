# Validation and learning notes

Actual local training run: Python 3.12, Scikit-learn 1.8.0, Pandas 2.2.3. 6 automated unit tests passed and real model inference was smoke-tested using one example ham and one example spam message. API authentication and UI were not executed because the full application dependencies were unavailable. Model comparison and confusion matrices are in results/. Train with the pinned project requirements and rerun results if your environment differs.

## Why each choice?
- **TF-IDF:** gives sparse weighted text features; character n-grams capture variants of word spelling. Alternatives include count vectors, embeddings or a fine-tuned transformer.
- **Naive Bayes:** simple and economical probabilistic baseline. Linear SVM learns a separating hyperplane in sparse feature space. Random Forest tests nonlinear trees; KNN stacking combines model votes and heuristic signals.
- **Deduplication:** exact normalized duplicate messages must not leak between training and testing. Near-duplicates and source leakage can remain; a chronological/held-out modern corpus is a next step.
- **Out-of-fold prediction:** the meta-model sees predictions from models that never trained on that row. Fitting TF-IDF inside each fold prevents validation vocabulary/statistics leakage.
- **Precision vs recall:** precision = TP/(TP+FP), recall = TP/(TP+FN). F1 combines both; accuracy can hide missed spam in imbalanced data. Confusion matrix shows nine missed spam messages and no false positives in this specific split.
- **Model selection:** the ensemble and character SVM tied; no claim that the more complex system is universally better. Measure latency, memory and held-out modern data before choosing a production model.
