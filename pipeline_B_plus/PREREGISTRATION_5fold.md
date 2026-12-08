# Pipeline B+ internal confirmation: 5-fold check on DAIC-WOZ (written 2026-12-07 07:48 UTC, before any result)

Question: does B+ = (R + H) / 2 beat its two parts on most folds, or only on the official test split?

Data: 186 DAIC-WOZ sessions = 106 train (319 dropped: missing item label) + 33 dev (451, 458 excluded as in the
base-paper code) + 47 official test. Participant speech only.

Folds: stratified 5-fold split of the 186 sessions on the binary label (PHQ-8 >= 10), random_state = 2026.
For each fold k: test = fold k; training pool = the other four folds.
  R: Ridge(alpha = 10) on all-mpnet-base-v2 session-mean embeddings (scaling + PCA 32 inside the fit), trained on the whole pool.
  H: base-paper hierarchical model, identical settings to the main run (frozen encoder, BiLSTM 300, hierarchical attention,
     8 outputs, Smooth-L1, AdamW 3e-5, 5 warm-up steps, batch 2, 200 epochs). Trained on the pool sessions that have item
     labels (the 47 official-test sessions have totals only, so they can be test sessions but not H training sessions).
     Checkpoint chosen on a stratified 20% validation part of those sessions (random_state = 2026) by micro-F1, ties lower MAE.
     One seed (0) per fold.
  B+: (R + H) / 2, depressed if >= 10. Nothing tuned.
Reported: per fold and mean ± SD over folds of F1, macro-F1, accuracy, AUC, MAE for R, H, B+; the number of folds in which
B+ is at least as good as both parts; pooled out-of-fold metrics over all 186 sessions. All results reported whatever they show.
