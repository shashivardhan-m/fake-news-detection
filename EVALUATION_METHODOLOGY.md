# Evaluation methodology

The three protocols answer different questions and must not be conflated.

1. **In-domain holdout:** deduplicate input corpus, stratify 80/20, fit TF-IDF and models on training rows. On the bundled fixture this is only 16 training and 4 held-out rows. Cross-validation fits a new TF-IDF/classifier pipeline within each fold. Random splits do not prevent publisher/topic leakage.
2. **Group-held-out CV:** use the 36-row external fixture as the dataset for a separate logistic-regression experiment; hold out one supplied group per fold and train on the remainder. Check text overlap between groups and pool out-of-fold records for metrics. This is not testing an ISOT-trained classifier.
3. **External diagnostic:** score the frozen in-domain artifacts on the 36 supplied records using the training preprocessing policy. Report per-record predictions, group/category metrics, Wilson accuracy and bootstrap macro-F1 intervals. Record hash and similarity overlap against actual training text. This cannot establish real-world independence without source verification and a locked test set.

The four satire examples are out of scope, not included in the main binary metrics.

Model scores are not necessarily calibrated. The linear SVM uses cross-validated calibration on training data, but neither it nor the other models has validated external factual confidence. Select models, hyperparameters and thresholds on training/development data only. Do not tune against the external fixture.
