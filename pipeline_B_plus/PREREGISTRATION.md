# Pipeline B+ - analysis plan fixed before running (written 2026-12-03 10:35 UTC)

Context: the base paper's model (Milintsevich et al., 2023) and Pipeline B have already been evaluated on the
47-session test set, so this extension is EXPLORATORY (post hoc), not a clean held-out result.

Components (unchanged, no re-tuning):
- R  = Pipeline B Ridge(alpha=10) on sentence embeddings (PCA 32 inside the pipeline), participant-only text.
- H  = base-paper hierarchical turn model, participant-only, frozen encoder, 200 epochs, checkpoint = best dev micro-F1,
       seeds 0-4 (identical settings to the reported re-run).

Combined model B+ (no tuned parameters):
- PHQ-8 estimate = (R + H) / 2
- Binary decision = estimate >= 10 (standard PHQ-8 cutoff); AUC uses the estimate as the score.

Validation before test: R trained on the 107 train sessions -> development predictions; H development predictions from
its saved checkpoint. Development metrics are reported first. Test: R trained on 142 train+dev sessions (as in the
thesis), H as trained above; metrics per seed and mean +- SD over 5 seeds. All results are reported whatever they show.
